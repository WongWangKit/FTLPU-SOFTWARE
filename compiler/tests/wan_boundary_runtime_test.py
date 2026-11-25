"""Official Wan TI2V embedding and head boundaries on the raw-macro CModel path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch
import torch.nn.functional as F

from wan_pre_ffn_test import Graph, ROOT, SafeTensorFile, bf16_bits, compare, execute_graph, recorded_metrics
from wan_pre_ffn_test import hardware_gelu, hardware_linear, normalized, ordered_gemm, quantize_linear
from wan_hardware_reference import lookup


def fourier_reference(time, width):
    exponent=torch.arange(width//2,dtype=torch.float64)/(width//2)
    frequency=torch.pow(10000.,-exponent)[None,:]
    phase=time.double()*frequency
    official=torch.cat([phase.cos(),phase.sin()],dim=1).float()
    a=time*(frequency/2048).float()
    z=a*a
    s=a*(((-z/5040+1/120)*z-1/6)*z+1)
    c=((((z/40320-1/720)*z+1/24)*z-.5)*z+1)
    for _ in range(11):
        s,c=2*(s*c),(c+s)*(c-s)
    return torch.cat([c,s],1),official


def linear_f32_reference(x,parameters,tile,cap):
    q,scale,bias=parameters
    weight=(torch.from_numpy(q).float()*torch.tensor(scale).bfloat16().float()).bfloat16().float().numpy()
    inputs=x.bfloat16().float().numpy()
    parts=[ordered_gemm(inputs[:,i:i+cap],weight[i:i+cap],tile) for i in range(0,len(q),cap)]
    return torch.from_numpy(sum(parts))+torch.from_numpy(bias).bfloat16().float()


def silu_reference(x):
    a=x.numpy()
    tail=lookup(-np.abs(a*.5),"exp")**2
    d=1+tail
    seed=lookup(d,"reciprocal")
    return torch.from_numpy(np.maximum(a,a*tail)*(seed*(2-d*seed))).bfloat16().float()


def replay_timesteps(args):
    """Run an unchanged Fourier executable with a second FP32 input payload."""
    recording=args.replay_fourier.resolve()
    out=args.out.resolve()
    if out==recording:
        raise ValueError("replay output must differ from the original recording")
    out.mkdir(parents=True,exist_ok=True)
    summary=json.loads((recording/"summary.json").read_text())
    if summary["branch"]!="fourier" or summary["status"]!="passed":
        raise ValueError("replay needs a passing Fourier-only recording")
    plan=json.loads((recording/"graph_plan.json").read_text())
    bindings=[row for row in plan["input_sources"] if row["logical_argument"]==0]
    if len(bindings)!=1 or not bindings[0]["source_contiguous"] or bindings[0]["source_offset"]!=0:
        raise ValueError("expected one contiguous timestep binding")
    paths=(recording/"inputs.txt").read_text().splitlines()
    binding=bindings[0]["binding_index"]
    n,width=summary["output_shape"]
    original=np.fromfile(paths[binding],"<f4")
    if original.size not in {1,n}:raise ValueError("unexpected timestep payload")
    values=1000-original*.75
    payload=out/"replay.f32"
    values.tofile(payload)
    paths[binding]=str(payload)
    (out/"inputs.txt").write_text("\n".join(paths)+"\n")
    image=recording/"test.ftlpu"
    digest=hashlib.sha256(image.read_bytes()).hexdigest()
    env={k:v for k,v in os.environ.items() if not k.startswith("FTLPU_")}
    env.update(FTLPU_FILE_RUNNER_MODEL_SESSION="1",FTLPU_FILE_RUNNER_SXM_ARCHITECTURE="fifo")
    exe=args.build.resolve()/"runtime"/("compiled_stage_file_runner"+(".exe" if os.name=="nt" else ""))
    with (out/"compiled_stage_file_runner.log").open("wb") as log:
        subprocess.run([exe,image,"inputs.txt","actual","runtime.pipeline.csv"],cwd=out,env=env,
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    export=exe.with_name("ftlpu_icu_program_export"+exe.suffix)
    with (out/"icu_export.log").open("wb") as log:
        subprocess.run([export,"actual.runtime.ftlpu","runtime_icu_programs","--pre-execution-dir",
                        "actual.pre_execution","--compute-imem-segments"],cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
    metrics=recorded_metrics(args.target,out,"Wan dynamic timestep replay")
    expected,official=fourier_reference(torch.from_numpy(values).reshape(-1,1).expand(n,1),width)
    actual=np.fromfile(out/"actual.0.bin","<f4")
    ref=compare(actual,expected.numpy().ravel(),summary["rtol"],summary["atol"])
    changed=np.count_nonzero(actual!=np.fromfile(recording/"actual.0.bin","<f4"))
    passed=not ref["outside_tolerance"] and ref["relative_l2"]<=summary["limit_relative_l2"] and changed>0
    result=dict(status="passed" if passed else "failed",executable_sha256=digest,changed_binding=binding,
                changed_output_elements=int(changed),runtime=metrics,hardware_order=ref,
                official=compare(actual,official.numpy().ravel(),summary["rtol"],summary["atol"]))
    (out/"summary.json").write_text(json.dumps(result,indent=2))
    if not passed:raise RuntimeError("dynamic Fourier replay failed")


def run(args):
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    prov=json.loads((args.weights/"provenance.json").read_text())
    path=args.weights/"model.safetensors"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=prov["subset_sha256"]:
            raise ValueError("official boundary weight digest mismatch")
    store=SafeTensorFile(path)
    g=Graph(out,verify_existing=args.check_recording)
    target=json.loads(args.target.read_text(encoding="utf-8-sig"))
    tile=target["topology"]["tiles_per_slice"]*target["topology"]["lanes_per_tile"]
    rng=np.random.default_rng(args.seed)
    t,h,w=args.grid
    n=t*h*w
    d=store.read("head.modulation").shape[-1]
    patch_weight=store.read("patch_embedding.weight")
    _,channels,pt,ph,pw=patch_weight.shape
    latent_shape=(channels,t*pt,h*ph,w*pw)
    weights={}
    outputs=[]
    def dense_fp32(name,x):
        return F.linear(x,torch.from_numpy(store.read(name+".weight")),torch.from_numpy(store.read(name+".bias")))
    def rounded(name,x):
        zero=bf16_bits(np.zeros(x["shape"][1],"<f4"))
        return g.op(name,"bias_add",[x,g.constant(name+".zero",zero,"bf16")],"",x["shape"],"bf16")
    def patches(name,x,shape,unpack):
        fmt=lambda a:"array<i64: "+", ".join(map(str,a))+">"
        attr=f"grid={fmt(args.grid)},patch={fmt((pt,ph,pw))},unpack={str(unpack).lower()}"
        return g.op(name,"video_patches",[x],attr,shape,x["dtype"])
    def linear(name,x,fp32=False):
        raw=store.read(name+".weight")
        bias=store.read(name+".bias")
        q,scale=quantize_linear(raw.reshape(raw.shape[0],-1))
        weights[name]=(q,scale,bias)
        if not fp32:return g.linear(name,x,weights[name])
        m,k=x["shape"]; cols=len(bias)
        acc=g.op(name,"matmul",[x,g.constant(name+".weight",q,"i8")],
                 f'm={m}:i64,k={k}:i64,n={cols}:i64,unit="MXM",rhs_scale={scale:.9e}:f32',
                 [m,cols],"f32")
        b=torch.from_numpy(bias).bfloat16().float().numpy().reshape(1,-1)
        return g.binary(name+".bias",acc,g.constant(name+".bias",b,"f32"),"add")
    def text_act(x):
        return g.op("text.gelu","vector_alu",[x,x],
                    'kind="gelu_tanh",use_immediate=true,immediate=0.0:f32,reduce=false',x["shape"],"bf16")
    if args.branch=="patch":
        data=torch.from_numpy(rng.standard_normal(latent_shape,dtype=np.float32))
        x=g.constant("latent",bf16_bits(data.numpy()),"bf16")
        y=linear("patch_embedding",patches("patch.rows",x,[n,channels*pt*ph*pw],False))
        # Independent patch ordering from native PyTorch convolution/unfold.
        fp=F.conv3d(data[None],torch.from_numpy(patch_weight),torch.from_numpy(store.read("patch_embedding.bias")),
                    stride=(pt,ph,pw)).flatten(2).transpose(1,2)
        rows=data.unfold(1,pt,pt).unfold(2,ph,ph).unfold(3,pw,pw).permute(1,2,3,0,4,5,6).reshape(n,-1)
    elif args.branch=="text":
        width=store.read("text_embedding.0.weight").shape[1]
        data=torch.from_numpy(rng.standard_normal((args.text_len,width),dtype=np.float32))
        x=g.constant("encoded_text",bf16_bits(data.numpy()),"bf16")
        y=linear("text_embedding.2",text_act(linear("text_embedding.0",x)))
        def torch_linear(name,x):
            return F.linear(x,torch.from_numpy(store.read(name+".weight")),torch.from_numpy(store.read(name+".bias")))
        fp=torch_linear("text_embedding.2",F.gelu(torch_linear("text_embedding.0",data),approximate="tanh"))
    elif args.branch in ("fourier","time"):
        steps=rng.uniform(0,1000,(n,1)).astype("<f4")
        if args.shared_timestep:
            steps=np.array([[317.25]],dtype="<f4")
        else:
            for i,value in enumerate([0,1000,10.5,10.5]):
                if i<n: steps[i,0]=value
        freq=store.read("time_embedding.0.weight").shape[1]
        x=g.op("time.fourier","time_fourier",[g.constant("timestep",steps,"f32")],"",[n,freq],"f32")
        fourier,fp=fourier_reference(torch.from_numpy(steps).expand(n,1),freq)
        y=x
        if args.branch=="time":
            def silu(name,a):
                return g.op(name,"vector_alu",[a,a],'kind="silu",use_immediate=true,immediate=0.0:f32,reduce=false',
                            a["shape"],"bf16")
            a=linear("time_embedding.0",rounded("time.fourier_bf16",x),True)
            embedding=linear("time_embedding.2",silu("time.silu",a),True)
            y=linear("time_projection.1",silu("modulation.silu",embedding),True)
            outputs=[embedding]
            y=g.reshape("time.modulation",y,[n,6,d])
            fp_embedding=dense_fp32("time_embedding.2",F.silu(dense_fp32("time_embedding.0",fp)))
            fp=dense_fp32("time_projection.1",F.silu(fp_embedding))
    else:
        data=rng.standard_normal((n,d),dtype=np.float32)
        e=rng.standard_normal((n,d),dtype=np.float32)
        mod=store.read("head.modulation")[0]
        x=g.constant("hidden_after_block29",data,"f32");time=g.constant("timestep_embedding",e,"f32")
        one=np.ones(d,"<f4");zero=np.zeros(d,"<f4");eps=1e-6
        norm=g.op("head.norm","layer_norm",[x,g.constant("ones",one,"f32"),g.constant("zeros",zero,"f32")],
                  f"epsilon={eps:.9e}:f32",[n,d],"f32")
        shift=g.binary("head.shift",time,g.constant("shift",mod[0:1],"f32"),"add")
        scale=g.binary("head.scale",time,g.constant("scale",mod[1:2],"f32"),"add")
        gain=g.binary("head.gain",scale,g.reshape("unit",g.constant("unit_row",one,"f32"),[1,d]),"add")
        affine=g.binary("head.modulated",g.binary("head.multiply",norm,gain,"multiply"),shift,"add")
        affine=g.op("head.operand_bf16","bias_add",[affine,g.constant("zero_bias",bf16_bits(zero),"bf16")],
                    "",[n,d],"bf16")
        y=linear("head.head",affine,True)
        if args.branch=="head":
            y=patches("scheduler_latent",y,list(latent_shape),True)
        def unpack(a):
            return torch.einsum('fhwpqrc->cfphqwr',a.reshape(t,h,w,pt,ph,pw,channels)).reshape(latent_shape)
        time_ref,mod_ref=torch.from_numpy(e),torch.from_numpy(mod)
        z=F.layer_norm(torch.from_numpy(data),(d,),eps=eps)*(1+(time_ref+mod_ref[1]))+(time_ref+mod_ref[0])
        fp=dense_fp32("head.head",z)
        if args.branch=="head":fp=unpack(fp)
    g.save([y,*outputs])
    result=dict(status="running",branch=args.branch,revision=prov["revision"],weight_sha256=prov["subset_sha256"],
                seed=args.seed,grid=args.grid,output_shape=y["shape"],output_dtype=y["dtype"],persistent_state=[],
                rtol=.008,atol=.00002,limit_relative_l2=.001)
    def save(): (out/"summary.json").write_text(json.dumps(result,indent=2))
    save()
    try:
        title="Wan TI2V "+args.branch
        result["runtime"]=(recorded_metrics(args.target,out,title) if args.check_recording
                           else execute_graph(args.build,args.target,out,title,progress=True))
        plan=json.loads((out/"graph_plan.json").read_text())
        cap=(plan["weight_slot_rows"]//(tile//len(plan["weight_slot_slices"])))*tile if weights else 0
        if args.branch=="patch":
            expected=hardware_linear(rows,weights["patch_embedding"],tile,cap)
        elif args.branch=="text":
            up=hardware_linear(data,weights["text_embedding.0"],tile,cap)
            expected=hardware_linear(hardware_gelu(up),weights["text_embedding.2"],tile,cap)
        elif args.branch=="fourier":
            expected=fourier
        elif args.branch=="time":
            a=linear_f32_reference(fourier,weights["time_embedding.0"],tile,cap)
            emb=linear_f32_reference(silu_reference(a),weights["time_embedding.2"],tile,cap)
            expected=linear_f32_reference(silu_reference(emb),weights["time_projection.1"],tile,cap)
            actual_emb=np.fromfile(out/"actual.1.bin","<f4")
            result["embedding_w8"]=compare(actual_emb,emb.numpy().ravel(),result["rtol"],result["atol"])
            result["embedding_fp32"]=compare(actual_emb,fp_embedding.numpy().ravel(),result["rtol"],result["atol"])
        else:
            act=normalized(data,one,eps,tile,zero)*(1+(e+mod[1]))+(e+mod[0])
            expected=linear_f32_reference(torch.from_numpy(act),weights["head.head"],tile,cap)
            if args.branch=="head":expected=unpack(expected)
        actual=np.fromfile(out/"actual.0.bin","<f4" if y["dtype"]=="f32" else "<u2")
        if y["dtype"]=="bf16":actual=(actual.astype("<u4")<<16).view("<f4")
        for label,ref in [("hardware_order_w8",expected),("fp32",fp)]:
            result[label]=compare(actual,ref.numpy().ravel(),result["rtol"],result["atol"])
        if args.branch=="time" and (result["embedding_w8"]["outside_tolerance"] or result["embedding_w8"]["relative_l2"]>.001):
            raise RuntimeError("time embedding differs from independent W8 reference")
        if result["hardware_order_w8"]["outside_tolerance"] or result["hardware_order_w8"]["relative_l2"]>.001:
            raise RuntimeError("boundary differs from independent W8 reference")
        result["status"]="passed"
    except Exception as error:
        result.update(status="failed",error=str(error))
        raise
    finally:save()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch",choices=["patch","text","head","head_projection","fourier","time"])
    parser.add_argument("--weights",type=Path,default=ROOT.parent/"outputs/wan2_2_ti2v_5b/boundaries")
    parser.add_argument("--build",type=Path,default=ROOT/"build-max")
    parser.add_argument("--target",type=Path,default=ROOT.parent/"FTLPU-CMODEL/config/ftlpu-max.json")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--grid",type=int,nargs=3,default=[3,5,8])
    parser.add_argument("--text-len",type=int,default=512)
    parser.add_argument("--shared-timestep",action="store_true")
    parser.add_argument("--check-recording",action="store_true",help="Check the matching graph and tensors against an existing CModel recording")
    parser.add_argument("--replay-fourier",type=Path,help="Reuse an existing Fourier executable with different runtime timesteps")
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    if min(*args.grid,args.text_len)<1:parser.error("positive grid and text length required")
    torch.set_num_threads(4)
    with torch.inference_mode():
        if args.replay_fourier:
            if args.branch!="fourier":parser.error("--replay-fourier requires the fourier branch")
            replay_timesteps(args)
        else:
            run(args)

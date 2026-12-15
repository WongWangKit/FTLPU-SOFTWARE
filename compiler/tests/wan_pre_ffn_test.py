"""Execute the official Wan block up to its FFN input or its final residual."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from wan_qkv_runtime_test import ROOT, SafeTensorFile, bf16_bits, execute_graph, quantize_linear, recorded_metrics
from wan_qkv_numeric_report import compare, ordered_gemm, ordered_projection, projection_k_page_width
from wan_hardware_reference import grid_rope, normalized, probabilities, lookup
from wan_weight_quantization import quantize, dequantized_nk, scale_attributes


class Graph:
    def __init__(self,out,verify_existing=False):
        self.out=out
        self.verify_existing=verify_existing
        self.constants=[]
        self.nodes=[]

    def constant(self,name,data,dtype):
        a=np.ascontiguousarray(data)
        p=self.out/(name+"."+dtype)
        if self.verify_existing:
            if p.read_bytes()!=a.tobytes():
                raise ValueError("recorded constant differs from official input: "+name)
        else:
            a.tofile(p)
        desc=dict(shape=list(a.shape),dtype=dtype)
        self.constants.append(dict(**desc,file=str(p)))
        return dict(**desc,constant=len(self.constants)-1)

    def op(self,name,op,args,attrs,shape,dtype):
        def ty(a):
            return "tensor<"+"x".join(map(str,[*a["shape"],a["dtype"]]))+">"
        desc=dict(shape=list(shape),dtype=dtype)
        sig=", ".join(f"%x{i}: {ty(a)}" for i,a in enumerate(args))
        operands=", ".join(f"%x{i}" for i in range(len(args)))
        types=", ".join(map(ty,args))
        kernel=(f'module {{func.func @stage({sig}) -> {ty(desc)} {{ %y = "ftlpu.kernel.{op}"({operands}) '
                f'{{{attrs}}} : ({types}) -> {ty(desc)} return %y : {ty(desc)} }} }}')
        self.nodes.append(dict(name=name,kernel=kernel,inputs=args,outputs=[desc]))
        return dict(**desc,node=len(self.nodes)-1,output=0)

    def reshape(self,name,a,shape):
        return self.op(name,"reshape",[a],"",shape,a["dtype"])

    def binary(self,name,a,b,kind,dtype="f32"):
        return self.op(name,"vector_alu",[a,b],f'kind="{kind}",use_immediate=false,immediate=0.0:f32,reduce=false,ftlpu.vector_require_fp32',
                       a["shape"],dtype)

    def attention(self,name,q,k,v,dtype,*,causal=False,query_position=0):
        shape=q["shape"]
        return self.op(name,"flash_attention",[q,k,v],f'scale={shape[-1]**-.5:.9e}:f32,causal={str(causal).lower()},query_position={query_position}:i64,operand_precision="bf16_qkp"',
                       [*shape[:-1],v["shape"][-1]],dtype)

    def linear(self,name,x,parameters):
        q,scale,bias=parameters
        weight=self.constant(name+".weight",q,"i8")
        offset=self.constant(name+".bias",bf16_bits(bias),"bf16")
        return self.linear_with_bindings(name,x,weight,scale,offset)

    def linear_with_bindings(self,name,x,weight,scale,bias):
        rows,k=x["shape"]
        n=int(np.prod(bias["shape"]))
        if weight["shape"]!=[k,n]:
            raise ValueError("incompatible linear weight for "+name)
        attr = scale_attributes(scale)
        m=self.op(name,"matmul",[x,weight],
                  f'm={rows}:i64,k={k}:i64,n={n}:i64,unit="MXM",{attr}',[rows,n],"f32")
        return self.op(name+".bias","bias_add",[m,bias],"",[rows,n],"bf16")

    def ffn(self,x,linear):
        up=linear("ffn.0",x)
        active=self.op("ffn.gelu","vector_alu",[up,up],
                       'kind="gelu_tanh",use_immediate=true,immediate=0.0:f32,reduce=false',
                       up["shape"],"bf16")
        return linear("ffn.2",active)

    def save(self,outputs,*,projection_consumer_overlap=False):
        graph=dict(format="ftlpu.logical-kernel-graph.v1",nodes=self.nodes,constants=self.constants,outputs=outputs)
        if projection_consumer_overlap:
            graph["projection_consumer_overlap"]=True
        path=self.out/"graph.json"
        if self.verify_existing:
            if json.loads(path.read_text())!=graph:
                raise ValueError("recorded graph differs from official fixture")
        else:
            path.write_text(json.dumps(graph,indent=2))


def hardware_linear(x,parameters,tile,k_capacity,local_units=1,page_width=None):
    q,scale,bias=parameters
    if np.ndim(scale) and q.shape[0]>k_capacity:
        active=min(local_units,(q.shape[1]+2*tile-1)//(2*tile),k_capacity//tile)
        k_capacity=(k_capacity//tile//active)*tile
    weights=dequantized_nk(q,scale,tile).T.numpy()
    inputs=x.bfloat16().float().numpy()
    sums=ordered_projection(inputs,weights,tile,page_width or k_capacity)
    return (torch.from_numpy(sums)+torch.from_numpy(bias).bfloat16().float()).bfloat16().float()


def hardware_gelu(x):
    a=x.numpy()
    u=(a*(1+np.float32(.044715)*(a*a)))*np.float32(.7978845608)
    tail=lookup(-np.abs(u),"exp")**2
    denominator=1+tail
    seed=lookup(denominator,"reciprocal")
    positive=np.maximum(a,0)
    return torch.from_numpy((positive+(a-positive)*tail)*(seed*(2-denominator*seed)))


def run(args):
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((args.reference/"reference.json").read_text())
    endpoint="output" if args.full_block else "ffn_input"
    if endpoint not in meta["outputs"]:
        raise ValueError("missing CPU reference for "+endpoint)
    if meta.get("attention_precision")!="bf16_qkp":
        raise ValueError("regenerate CPU reference with --attention-precision bf16_qkp")
    path=args.weights/"model.safetensors"
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=meta["checkpoint_sha256"]:
            raise ValueError("checkpoint differs from CPU reference")
    cfg=json.loads((args.weights/"config.json").read_text())
    prov=json.loads((args.weights/"provenance.json").read_text())
    if prov["revision"]!=meta["revision"] or prov["layer"]!=meta["layer"]:
        raise ValueError("checkpoint provenance differs")
    store=SafeTensorFile(path)
    def weight(name):
        return store.read(f'blocks.{meta["layer"]}.'+name)
    _,s,d=meta["shape"]
    _,text_len,_=meta["text_shape"]
    h=cfg["num_heads"]
    width=d//h
    eps=cfg["eps"]
    def inp(name,shape):
        return np.fromfile(args.reference/(name+".f32"),"<f4").reshape(shape)
    x=inp("hidden",(s,d))
    text=inp("projected_text",(text_len,d))
    time=inp("projected_timestep",(6,d))
    learned=weight("modulation").reshape(6,d)
    graph=Graph(out,args.verify_existing)
    hidden=graph.constant("hidden",x,"f32")
    text_in=graph.constant("projected_text",bf16_bits(text),"bf16")
    coefficients={}
    for i in range(6 if args.full_block else 5):
        rows=[graph.constant(name+str(i),matrix[i:i+1],"f32") for name,matrix in (("time",time),("modulation",learned))]
        coefficients[i]=graph.binary("time.add"+str(i),*rows,"add")
    ones=graph.constant("ones",np.ones((1,d),dtype="<f4"),"f32")
    for i in (1,4):
        coefficients[i]=graph.binary("time.gain"+str(i),coefficients[i],ones,"add")
    def channel(i):
        return graph.reshape("time.channel"+str(i),coefficients[i],[d])
    def norm(name,x,gain,shift,dtype):
        return graph.op(name,"layer_norm",[x,gain,shift],f"epsilon={eps:.9e}:f32",x["shape"],dtype)
    x_norm=norm("norm1.modulate",hidden,channel(1),channel(0),"bf16")
    linear_weights={}
    def linear(name,x):
        q,scale=quantize(weight(name+".weight"),meta.get("weight_scale_block",0))
        bias=weight(name+".bias")
        linear_weights[name]=(q,scale,bias)
        return graph.linear(name,x,linear_weights[name])
    def attention(prefix,x,ctx,rotate):
        qkv=[]
        for tag,src in (("q",x),("k",ctx),("v",ctx)):
            v=linear(prefix+"."+tag,src)
            if tag!="v":
                gamma=graph.constant(prefix+".norm_"+tag,weight(prefix+".norm_"+tag+".weight"),"f32")
                attrs=f"epsilon={eps:.9e}:f32"
                if rotate:
                    attrs+=f',head_dim={width}:i64,theta=1.0e+04:f32,grid=array<i64: {", ".join(map(str,meta["grid"]))}>'
                else:
                    attrs+=",axis=-1:i64"
                v=graph.op(prefix+".norm_"+tag,"grid_rotary_rms_norm" if rotate else "rms_norm",
                           [v,gamma],attrs,v["shape"],"f32")
            qkv.append(graph.reshape(prefix+"."+tag+".heads",v,[1,src["shape"][0],h,width]))
        # The next W8 linear consumes BF16, so MXM rounds its FP32 PV accumulator once at that boundary.
        ctx=graph.attention(prefix+".sdpa",*qkv,"bf16")
        return linear(prefix+".o",graph.reshape(prefix+".merge",ctx,[s,d]))
    self_o=attention("self_attn",x_norm,x_norm,True)
    skip=graph.binary("self.residual",graph.binary("self.gate",self_o,coefficients[2],"multiply"),hidden,"add")
    gamma,beta=[graph.constant("norm3."+k,weight("norm3."+k),"f32") for k in ("weight","bias")]
    cross_in=norm("norm3",skip,gamma,beta,"bf16")
    cross_o=attention("cross_attn",cross_in,text_in,False)
    residual=graph.binary("cross.residual",cross_o,skip,"add")
    final=norm("norm2.modulate",residual,channel(4),channel(3),"bf16" if args.full_block else "f32")
    if args.full_block:
        down=graph.ffn(final,linear)
        final=graph.binary("ffn.residual",residual,graph.binary("ffn.gate",down,coefficients[5],"multiply"),"add")
    graph.save([final],projection_consumer_overlap=args.projection_consumer_overlap)
    summary=dict(status="running",scope="official DiT block prefix from hidden, projected text and timestep to FFN input",
                 shape=meta["shape"],text_shape=meta["text_shape"],model=meta["repository"],layer=meta["layer"],
                 revision=meta["revision"],checkpoint_sha256=meta["checkpoint_sha256"],persistent_state=[],
                 attention_precision="BF16 Q/K/P/V, FP32 scores, softmax and accumulation",endpoint=endpoint,
                 rtol=.008,atol=2e-5,limit_relative_l2=.001)
    def save(): (out/"summary.json").write_text(json.dumps(summary,indent=2))
    save()
    try:
        title=f"Wan block 0 through {endpoint}, {s} tokens"
        if args.full_block:
            summary["scope"]="complete official DiT block from hidden, projected text and timestep to final residual"
        summary["runtime"]=recorded_metrics(args.target,out,title) if args.verify_existing else execute_graph(args.build,args.target,out,title,progress=True)
        target_config=json.loads(args.target.read_text(encoding="utf-8-sig"))
        target=target_config["topology"]
        tile=target["tiles_per_slice"]*target["lanes_per_tile"]
        plan=json.loads((out/"graph_plan.json").read_text())
        k_capacity=(plan["weight_slot_rows"]//(tile//len(plan["weight_slot_slices"])))*tile
        def cpu_linear(name,x):
            return hardware_linear(x,linear_weights[name],tile,k_capacity,target_config["throughput"]["mxms_per_hemisphere"],
                                   projection_k_page_width(plan,name))
        def cpu_attention(prefix,x,ctx,rotate):
            qkv=[]
            for tag,z in (("q",x),("k",ctx),("v",ctx)):
                z=cpu_linear(prefix+"."+tag,z)
                if tag!="v":
                    z=torch.from_numpy(normalized(z.numpy(),weight(prefix+".norm_"+tag+".weight"),eps,tile))
                z=z.reshape(-1,h,width)
                if rotate and tag!="v": z=torch.from_numpy(grid_rope(z.numpy(),meta["grid"]))
                z=z[None].transpose(1,2)
                qkv.append(z.bfloat16().float())
            q,k,v=qkv
            heads=[]
            for head in range(h):
                score=ordered_gemm(q[0,head].numpy(),k[0,head].T.numpy(),tile)
                p=torch.from_numpy(probabilities(score,width**-.5,tile)).bfloat16().float()
                heads.append(torch.from_numpy(ordered_gemm(p.numpy(),v[0,head].numpy(),tile)))
            return cpu_linear(prefix+".o",torch.stack(heads,1).reshape(s,d))
        e=torch.from_numpy(time+learned)
        base=torch.from_numpy(x)
        z=torch.from_numpy(normalized(x,1+e[1].numpy(),eps,tile,e[0].numpy()))
        base=base+cpu_attention("self_attn",z,z,True)*e[2]
        z=torch.from_numpy(normalized(base.numpy(),weight("norm3.weight"),eps,tile,weight("norm3.bias")))
        base=base+cpu_attention("cross_attn",z,torch.from_numpy(text),False)
        expected=normalized(base.numpy(),1+e[4].numpy(),eps,tile,e[3].numpy())
        if args.full_block:
            active=hardware_gelu(cpu_linear("ffn.0",torch.from_numpy(expected)))
            down=cpu_linear("ffn.2",active)
            expected=(base+down*e[5]).numpy()
        expected=expected.ravel()
        expected.tofile(out/(endpoint+".hardware_order_w8.f32"))
        actual=np.fromfile(out/"actual.0.bin","<f4")
        for key,ref in (("hardware_order_w8",expected),("pytorch_w8",inp(endpoint+".w8",(-1,))),
                        ("fp32",inp(endpoint+".fp32",(-1,)))):
            summary[key]=compare(actual,ref,summary["rtol"],summary["atol"])
        check=summary["hardware_order_w8"]
        if check["outside_tolerance"] or check["relative_l2"]>summary["limit_relative_l2"]:
            raise ValueError(endpoint+" differs from hardware-order W8 reference")
        summary["status"]="passed"
    except Exception as exc:
        summary.update(status="failed",error=str(exc))
        raise
    finally: save()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights",type=Path,default=ROOT.parent/"outputs/wan2_2_ti2v_5b/block0")
    cli.add_argument("--target",type=Path,default=ROOT.parent/"FTLPU-CMODEL/config/ftlpu-max.json")
    cli.add_argument("--build",type=Path,default=ROOT/"build-max")
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--reference",type=Path,required=True)
    cli.add_argument("--full-block",action="store_true",help="Execute through FFN and the final gated residual")
    cli.add_argument("--projection-consumer-overlap",action="store_true")
    cli.add_argument("--verify-existing",action="store_true",help="Verify the graph and constants, then score recorded device outputs")
    args=cli.parse_args()
    torch.set_num_threads(4)
    with torch.inference_mode(): run(args)

"""Run Wan causal Conv3D on MAX and check its two-frame history."""
import argparse
import csv
import math
import re
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from wan_pre_ffn_test import Graph, ROOT, bf16_bits, compare, execute_graph, quantize_linear, hardware_linear, recorded_metrics
from import_hf_decoder_layer import SafeTensorFile


def windows(graph, name, history, frames, gather=False):
    t,h,w,c=frames["shape"]
    hist=history["shape"]
    shapes=[[t*h*w,27*c],hist]
    def ty(shape):
        return "tensor<"+"x".join(map(str,[*shape,"bf16"]))+">"
    a,b=ty(hist),ty(frames["shape"])
    result=", ".join(ty(shape) for shape in shapes)
    strategy=", ftlpu.gather_windows = true" if gather else ""
    kernel=(f'module {{func.func @stage(%h: {a}, %x: {b}) -> ({result}) {{ '
            f'%w, %next = "ftlpu.kernel.causal_video_windows"(%h, %x) {{kernel=array<i64: 3, 3, 3>{strategy}}} '
            f': ({a}, {b}) -> ({result}) return %w, %next : {result} }} }}')
    outputs=[dict(shape=s,dtype="bf16") for s in shapes]
    graph.nodes.append(dict(name=name,kernel=kernel,inputs=[history,frames],outputs=outputs))
    return [dict(**o,node=len(graph.nodes)-1,output=i) for i,o in enumerate(outputs)]


def convolution_reference(history,pixels,native_weight,parameters,tile,k_capacity,*,gather_lanes=0):
    q,scale,bias=parameters
    sequence=torch.cat([history,pixels])
    padded=F.pad(sequence.permute(3,0,1,2)[None],(1,1,1,1))
    patches=padded.unfold(2,3,1).unfold(3,3,1).unfold(4,3,1)
    rows=patches.permute(0,2,3,4,5,6,7,1).reshape(-1,q.shape[0])
    expected=hardware_linear(rows,(q,scale,bias),tile,k_capacity).numpy().ravel()
    fp32=F.conv3d(padded,torch.from_numpy(native_weight),torch.from_numpy(bias))
    fp32=fp32.permute(0,2,3,4,1).numpy().ravel()
    if not gather_lanes:
        return expected,fp32
    # Independent scalar K mapping; the CPU reference never constructs an SRAM address table.
    nt,h,w,c=pixels.shape
    t,y,x=np.indices((nt,h,w))
    sl=tile//gather_lanes
    phase=((c//gather_lanes)*(9*t+3*(y-1)+x-1)).ravel()%sl
    k,n=q.shape
    padded_k=((k+tile-1)//tile)*tile
    result=np.empty((len(rows),n),np.float32)
    for shift in np.unique(phase):
        ix=np.flatnonzero(phase==shift)
        logical=np.arange(k)
        physical=(logical//tile)*tile+((logical%tile+shift*gather_lanes)%tile)
        weights=np.zeros((padded_k,n),np.int8)
        weights[physical]=q
        activations=torch.zeros((len(ix),padded_k))
        activations[:,physical]=rows[ix]
        result[ix]=hardware_linear(activations,(weights,scale,bias),tile,k_capacity).numpy()
    return result.ravel(),fp32,expected


def audit_gather_issues(path, expected, *, runtime=False):
    gather = sxm = 0
    if runtime:
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                resource = row["resource"]
                if resource.endswith(".Gather") or resource.startswith("SXM."):
                    match = re.search(r"\bissues=(\d+)\b", row["detail"])
                    if not match:
                        raise ValueError(f"missing runtime issue count on {resource}")
                    if resource.endswith(".Gather"):
                        gather += int(match[1])
                    else:
                        sxm += int(match[1])
    else:
        with path.open(encoding="utf8") as f:
            for line in f:
                is_gather = 'ftlpu.schedule.mem_transfer' in line and 'opcode = "gather"' in line
                if is_gather or "ftlpu.schedule.sxm " in line:
                    count = math.prod(int(n) for n in re.findall(r"(?:repeat|group|wave)_count = (\d+)", line))
                    if is_gather:
                        gather += count
                    else:
                        sxm += count
    if gather != expected or sxm:
        raise ValueError(f"{path.name}: {gather} Gather issues (expected {expected}), {sxm} SXM")
    return dict(mem_gather=gather, sxm=sxm)


def audit_gather_program(directory, expected):
    commands = issues = 0
    for path in directory.glob("mem_*.icu.csv"):
        with path.open(encoding="utf-8-sig", newline="") as data:
            for row in csv.DictReader(line for line in data if not line.startswith("#")):
                if row["opcode"] == "MEM_GATHER_MACRO" and row["phase"] == "execution":
                    if "map_stream=" not in row["details"]:
                        raise ValueError(f"missing Gather map SR in {path.name}")
                    commands += 1
                    issues += int(row["expanded_fu_issues"])
    if issues != expected:
        raise ValueError(f"runtime ICU program expands to {issues} Gather issues (expected {expected})")
    return dict(macros=commands, expanded_fu_issues=issues)


def run(args):
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    g=Graph(out,verify_existing=args.verify_existing)
    rng=np.random.default_rng(42)
    frames=sum(args.chunks)
    source={}
    if args.official_weights:
        path=args.official_weights/"model.safetensors"
        provenance=json.loads((args.official_weights/"provenance.json").read_text())
        config=(args.official_weights/"config.json").read_bytes()
        with path.open("rb") as stream:
            digest=hashlib.file_digest(stream,"sha256").hexdigest()
        if (digest!=provenance["subset_sha256"] or hashlib.sha256(config).hexdigest()!=provenance["config_sha256"]
                or provenance["repo"]!="Wan-AI/Wan2.2-TI2V-5B-Diffusers"):
            raise ValueError("official VAE checkpoint or config does not match provenance")
        cfg=json.loads(config)
        reader=SafeTensorFile(path)
        native_weight=reader.read("decoder.conv_in.weight")
        bias=reader.read("decoder.conv_in.bias")
        cin=cfg["z_dim"]
        cout=cfg["decoder_base_dim"]*cfg["dim_mult"][-1]
        if native_weight.shape!=(cout,cin,3,3,3) or bias.shape!=(cout,):
            raise ValueError("checkpoint and decoder input convolution dimensions disagree")
        stride=cfg["scale_factor_spatial"]
        vw,vh=args.video_size
        if vw%stride or vh%stride:
            raise ValueError("video dimensions must be divisible by the VAE spatial scale")
        h,w=vh//stride,vw//stride
        source=dict(repository=provenance["repo"],revision=provenance["revision"],
                    subset_sha256=digest,weight="decoder.conv_in.weight",bias="decoder.conv_in.bias",
                    weight_shape=list(native_weight.shape),video_size_wh=[vw,vh],spatial_scale=stride)
    else:
        h,w,cin,cout=args.height,args.width,args.channels,args.output_channels
    prefix=2 if args.warm_history else 0
    sequence=torch.from_numpy(rng.standard_normal((prefix+frames,h,w,cin),dtype=np.float32)).bfloat16().float()
    history=sequence[:2] if args.warm_history else torch.zeros((2,h,w,cin))
    pixels=sequence[prefix:]
    history_source="two seeded nonzero BF16 input planes" if args.warm_history else "two zero input planes"
    if not args.official_weights:
        native_weight=rng.standard_normal((cout,cin,3,3,3),dtype=np.float32)/np.float32((27*cin)**.5)
        bias=rng.standard_normal(cout,dtype=np.float32)*.01
    q,scale=quantize_linear(native_weight.transpose(0,2,3,4,1).reshape(cout,-1))
    cfg=json.loads(args.target.read_text(encoding="utf-8-sig"))["topology"]
    tile=cfg["tiles_per_slice"]*cfg["lanes_per_tile"]
    if args.reference_only:
        references=convolution_reference(history,pixels,native_weight,(q,scale,bias),tile,((len(q)+tile-1)//tile)*tile,
                          gather_lanes=cfg["lanes_per_tile"] if args.gather_windows else 0)
        expected,fp32=references[:2]
        report=dict(stage="independent CPU reference, one K page",seed=42,checkpoint=source,
                    input_thwc=list(pixels.shape),output_thwc=[*pixels.shape[:-1],cout],
                    activation="fixed BF16 boundary",initial_history=history_source,tile=tile,weight_scale=scale,
                    w8_vs_checkpoint_fp32=compare(expected,fp32,.008,2e-5))
        if args.gather_windows:
            report["original_dense_w8_vs_gather_order"]=compare(references[2],expected,.008,2e-5)
        (out/"cpu_reference.json").write_text(json.dumps(report,indent=2))
        return
    initial=g.constant("input_history" if args.warm_history else "zero_history",bf16_bits(history.numpy()),"bf16")
    weight=g.constant("conv.weight",q,"i8")
    offset=g.constant("conv.bias",bf16_bits(bias),"bf16")
    results=[]
    histories=[]
    start=0
    for i,count in enumerate(args.chunks):
        x=g.constant(f"frames{i}",bf16_bits(pixels[start:start+count].numpy()),"bf16")
        patch,initial=windows(g,f"windows{i}",initial,x,args.gather_windows)
        results.append(g.linear_with_bindings(f"conv{i}",patch,weight,scale,offset))
        histories.append(initial)
        start+=count
    g.save([*results,*histories])
    scope="official decoder.conv_in" if source else "synthetic W8A16 stride-one VAE operator probe"
    summary=dict(status="running",scope=scope,seed=42,checkpoint=source,
                 window_lowering="mem_gather" if args.gather_windows else "default",
                 activations="seeded BF16 convolution-boundary input",weight_precision="symmetric per-tensor W8",
                 chunks=args.chunks,initial_history=history_source,input_shape=list(pixels.shape),output_channels=cout,
                 output_shape=[frames,h,w,cout],target=str(args.target.resolve()),
                 target_sha256=hashlib.sha256(args.target.read_bytes()).hexdigest(),
                 kernel=[3,3,3],history_shape=initial["shape"],rtol=.008,atol=2e-5)
    def save(): (out/"summary.json").write_text(json.dumps(summary,indent=2))
    save()
    try:
        title="Wan causal Conv3D with history"
        manifest=out/"run_manifest.json"
        def hashes():
            return dict(raw_macro_sha256=hashlib.sha256((out/"test.ftlpu").read_bytes()).hexdigest(),
                        kernel_sha256=hashlib.sha256((out/"kernel.mlir").read_bytes()).hexdigest(),
                        target_sha256=summary["target_sha256"])
        expected_gathers=2*frames*h*w*((27*cin+tile-1)//tile)
        if args.compile_only:
            execute_graph(args.build,args.target,out,title,progress=True,connected=True,compile_only=True)
            if args.gather_windows:
                summary["static_fu_issues"]=audit_gather_issues(out/"schedule.mlir",expected_gathers)
            summary.update(status="compiled",program=hashes())
            return
        if args.verify_existing:
            image=out/"test.ftlpu"
            artifacts=["actual.runtime.ftlpu","runtime.pipeline.csv","runtime_icu_programs/index.csv",
                       *(f"actual.{i}.bin" for i in range(2*len(results)))]
            if not image.is_file() or any(not (out/a).is_file() or (out/a).stat().st_mtime_ns<image.stat().st_mtime_ns
                                          for a in artifacts):
                raise ValueError("missing or stale device recording")
            if manifest.is_file():
                record=json.loads(manifest.read_text())
                if any(record.get(k)!=v for k,v in hashes().items()):
                    raise ValueError("recorded program or target differs from this run")
                summary["recording"]=record
            summary["runtime"]=recorded_metrics(args.target,out,title)
        else:
            summary["runtime"]=execute_graph(args.build,args.target,out,title,progress=True,connected=True)
            runner=args.build/"runtime"/("compiled_stage_file_runner"+(".exe" if os.name=="nt" else ""))
            summary["recording"]=dict(**hashes(),runner_sha256=hashlib.sha256(runner.read_bytes()).hexdigest())
            manifest.write_text(json.dumps(summary["recording"],indent=2))
        if args.gather_windows:
            summary["static_fu_issues"]=audit_gather_issues(out/"schedule.mlir",expected_gathers)
            summary["runtime_fu_issues"]=audit_gather_issues(out/"runtime.pipeline.csv",expected_gathers,runtime=True)
            summary["runtime_gather_program"]=audit_gather_program(out/"runtime_icu_programs",expected_gathers)
        plan=json.loads((out/"graph_plan.json").read_text())
        cap=(plan["weight_slot_rows"]//(tile//len(plan["weight_slot_slices"])))*tile
        references=convolution_reference(history,pixels,native_weight,(q,scale,bias),tile,cap,
                         gather_lanes=cfg["lanes_per_tile"] if args.gather_windows else 0)
        expected,fp32=references[:2]
        actual=np.concatenate([np.fromfile(out/f"actual.{i}.bin","<u2") for i in range(len(results))])
        actual=(actual.astype("<u4")<<16).view("<f4")
        summary["hardware_order_w8"]=compare(actual,expected,.008,2e-5)
        summary["fp32"]=compare(actual,fp32,.008,2e-5)
        if args.gather_windows:
            summary["original_dense_w8"]=compare(actual,references[2],.008,2e-5)
        history_input=torch.cat([history,pixels])
        summary["chunk_history_bit_exact"]=[]
        for i,end in enumerate(np.cumsum(args.chunks)):
            state=np.fromfile(out/f"actual.{len(results)+i}.bin","<u2")
            reference=bf16_bits(history_input[end:end+2].numpy()).ravel()
            summary["chunk_history_bit_exact"].append(bool(np.array_equal(state,reference)))
        summary["history_bit_exact"]=all(summary["chunk_history_bit_exact"])
        if not summary["history_bit_exact"] or summary["hardware_order_w8"]["outside_tolerance"] or summary["hardware_order_w8"]["relative_l2"]>.001:
            raise ValueError("causal convolution or final two-frame history mismatch")
        summary["status"]="passed"
    except Exception as exc:
        summary.update(status="failed",error=str(exc))
        if isinstance(exc,subprocess.CalledProcessError):
            stage="kernel-to-schedule" if "ftlpu-kernel-to-schedule" in exc.cmd else Path(exc.cmd[0]).stem
            log=out/(stage+".log")
            summary.update(failed_stage=stage,diagnostic_log=log.name)
            if log.is_file():
                with log.open("rb") as f:
                    f.seek(max(0,log.stat().st_size-4096))
                    lines=f.read().decode(errors="replace").splitlines()
                if lines:
                    summary["diagnostic"]=lines[-1]
        raise
    finally:save()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chunks",nargs="+",type=int)
    p.add_argument("--gather-windows",action="store_true",help="use native per-superlane MEM Gather for the convolution window")
    p.add_argument("--warm-history",action="store_true",help="supply two seeded nonzero history planes before the first current frame")
    p.add_argument("--official-weights",type=Path,help="verified decoder.conv_in subset from download_official_dense_layer.py")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--compile-only",action="store_true",help="lower and verify the raw-macro program without running CModel")
    mode.add_argument("--reference-only",action="store_true",help="score W8 against the checkpoint on CPU without running the device")
    mode.add_argument("--verify-existing",action="store_true",help="validate fixture bytes and score the recorded device run")
    p.add_argument("--video-size",nargs=2,type=int,metavar=("WIDTH","HEIGHT"),default=(1280,704))
    p.add_argument("--height",type=int,default=3)
    p.add_argument("--width",type=int,default=4)
    p.add_argument("--channels",type=int,default=8)
    p.add_argument("--output-channels",type=int,default=16)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--target",type=Path,default=ROOT.parent/"FTLPU-CMODEL/config/ftlpu-max.json")
    p.add_argument("--build",type=Path,default=ROOT/"build-max")
    args=p.parse_args()
    if args.chunks is None:
        args.chunks=[1,1,1] if args.official_weights else [2,1]
    if args.official_weights and (any(n!=1 for n in args.chunks) or min(args.video_size)<1):
        p.error("official decoder.conv_in consumes one full latent frame per invocation")
    if min(*args.chunks,args.height,args.width,args.channels,args.output_channels)<1:
        p.error("chunk lengths and dimensions must be positive")
    torch.set_num_threads(4)
    with torch.inference_mode():run(args)

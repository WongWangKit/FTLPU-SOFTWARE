"""H3 Qwen3-VL language layer 0 from embedded text tokens to Q/K/V or RoPE."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from minimax_h3_visual_block_case import DEFAULT_TARGET, REVISION, compiled_report
from minimax_h3_attention_input_test import file_hash, record_h3_utilization
from wan_pre_ffn_test import (Graph, ROOT, SafeTensorFile, bf16_bits, compare, execute_graph,
                              hardware_linear, normalized, projection_k_page_width, quantize)
from wan_weight_quantization import scale_attributes
from wan_qkv_runtime_test import recorded_metrics


def save_summary(out, report):
    pending = out / "summary.tmp"
    pending.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pending.replace(out / "summary.json")


def run(args):
    base, out = args.weights, args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    prov = json.loads((base / "provenance.json").read_bytes())
    prefix = "model.language_model.layers.0."
    if (prov["revision"] != REVISION or prov["repo"] != "MiniMaxAI/MiniMax-H3"
            or prov["layer_prefix"] != prefix[:-1]
            or prov["embedding_token_ids"][:args.tokens] != list(range(args.tokens))):
        raise ValueError("expected the pinned H3 layer 0 subset covering every requested token ID")
    for name, key in (("config.json", "config_sha256"), ("model.safetensors", "subset_sha256")):
        if file_hash(base / name) != prov[key]:
            raise ValueError("checkpoint hash mismatch: " + name)
    cfg = json.loads((base / "config.json").read_bytes())["text_config"]
    target = json.loads(args.target.read_text(encoding="utf-8-sig"))
    tile = target["topology"]["tiles_per_slice"] * target["topology"]["lanes_per_tile"]
    if cfg["model_type"] != "qwen3_vl_text" or cfg["attention_bias"]:
        raise ValueError("expected bias-free Qwen3-VL text projections")
    if args.stage != "input_norm" and tile != 320:
        raise ValueError("the projection reference currently requires the validated 320x320 W8 scale blocks")
    store = SafeTensorFile(base / "model.safetensors")
    x = torch.from_numpy(store.read("model.language_model.embed_tokens.weight")[:args.tokens])
    rows, channels = x.shape
    if channels != cfg["hidden_size"] or rows != args.tokens:
        raise ValueError("unexpected text embedding shape")
    dim, eps = cfg["head_dim"], cfg["rms_norm_eps"]
    graph = Graph(out, verify_existing=args.check_recorded)
    def rms(name, value, gamma):
        gain = graph.constant(name+".weight", gamma, "f32")
        return graph.op(name, "rms_norm", [value, gain], f"axis=-1:i64,epsilon={eps:.9e}:f32", value["shape"], "bf16")
    gamma = store.read(prefix+"input_layernorm.weight")
    norm = rms("input_layernorm", graph.constant("hidden", bf16_bits(x.numpy()), "bf16"), gamma)
    if args.stage == "input_norm":
        graph.save([norm])
        runtime = execute_graph(args.build, args.target, out, "H3 text encoder input RMSNorm", progress=True,
                                connected=args.connected, input_plan=args.input_plan)
        bits = np.fromfile(out / "actual.0.bin", "<u2")
        actual = (bits.astype("<u4") << 16).view("<f4").reshape(rows, channels)
        hw = torch.from_numpy(normalized(x.numpy(), gamma, eps, tile)).bfloat16().float().numpy()
        fp = F.rms_norm(x, (channels,), torch.from_numpy(gamma), eps).numpy()
        def metric(ref):
            return compare(actual.ravel(), ref.ravel(), .008, 2e-5)
        check = metric(hw)
        passed = np.isfinite(actual).all() and not check["outside_tolerance"] and check["relative_l2"] <= .001
        save_summary(out, dict(status="passed" if passed else "failed", scope="input RMSNorm only",
            revision=REVISION, subset_sha256=prov["subset_sha256"], target_sha256=file_hash(args.target),
            input_token_ids=list(range(rows)), input_sha256=file_hash(out / "hidden.bf16"),
            shape=list(actual.shape), persistent_state=[], atol=2e-5, rtol=.008, limit_relative_l2=.001,
            hardware_order=check, checkpoint_fp32=metric(fp), runtime=runtime,
            compute_utilization=record_h3_utilization(out, target, runtime, graph.nodes)))
        if not passed:
            raise ValueError("isolated input RMSNorm exceeds the hardware-order tolerance")
        return
    outputs, fields = [], []
    if args.stage == "rope":
        rope = cfg["rope_scaling"]
        if (not rope["mrope_interleaved"] or rope["rope_type"] != "default"
                or sum(rope["mrope_section"]) != dim//2):
            raise ValueError("unexpected Qwen3-VL rotary configuration")
        # On pure text T, H and W are the same token position. Interleaving
        # the three coordinates therefore selects the same scalar for each frequency.
        positions = graph.constant("text.positions", np.arange(rows, dtype="<f4")[:,None], "f32")
        theta = cfg["rope_theta"]
    for tag in ("q","k","v"):
        name = tag+"_proj"
        w = store.read(prefix+"self_attn."+name+".weight")
        n = dim * cfg["num_attention_heads" if tag=="q" else "num_key_value_heads"]
        if w.shape != (n, channels):
            raise ValueError(f"unexpected {name} weight shape: {w.shape}")
        codes, scales = quantize(w, tile)
        weight = graph.constant(name+".weight", codes, "i8")
        attr = f'm={rows}:i64,k={channels}:i64,n={n}:i64,unit="MXM",'+scale_attributes(scales)
        projection = graph.op(name, "matmul", [norm, weight], attr, [rows,n], "f32")
        y = graph.op(tag+".bf16", "vector_alu", [projection,projection],
                     'kind="cast",use_immediate=true,immediate=0.0:f32,reduce=false', [rows,n], "bf16")
        gain = None
        if tag!="v":
            gain = store.read(prefix+"self_attn."+tag+"_norm.weight")
            if args.graph_form == "reshape":
                y = graph.reshape(tag+".token_heads", y, [rows,n//dim,dim])
            y = rms(tag+"_norm", graph.reshape(tag+".head_rows",y,[rows*n//dim,dim]), gain)
            if args.stage == "rope":
                if args.graph_form == "reshape":
                    y = graph.reshape(tag+".token_channels", y, [rows,n])
                y = graph.reshape(tag+".heads", y, [rows,n//dim,dim])
                y = graph.op(tag+".rope", "multi_axis_rope", [y,positions],
                             f"frequencies_per_axis={dim//2}:i64,theta={theta:.9e}:f32", y["shape"], "bf16")
        outputs.append(y)
        fields.append((name, w, codes, scales, gain))
    graph.save(outputs)
    title = "H3 Qwen3-VL text layer 0 " + args.stage
    if args.check_recorded:
        runtime = recorded_metrics(args.target, out, title)
    else:
        runtime = execute_graph(args.build, args.target, out, title, progress=True, compile_only=args.compile_only,
                                connected=args.connected, input_plan=args.input_plan)
    if args.compile_only:
        save_summary(out, dict(**compiled_report(args.build, out, connected=args.connected, input_plan=bool(args.input_plan)),
                               stage=args.stage, graph_form=args.graph_form, revision=REVISION,
                               input_token_ids=list(range(rows)), target_sha256=file_hash(args.target)))
        return
    plan = json.loads((out/"graph_plan.json").read_bytes())
    norm_hw = torch.from_numpy(normalized(x.numpy(),gamma,eps,tile)).bfloat16().float()
    norm_fp = F.rms_norm(x,(channels,),torch.from_numpy(gamma),eps)
    report = dict(scope="input RMSNorm, full Q/K/V projections, Q/K head RMSNorm" +
                  (", pure-text RoPE" if args.stage == "rope" else ", before RoPE"),
                  revision=REVISION, graph_form=args.graph_form, subset_sha256=prov["subset_sha256"], input_token_ids=list(range(rows)),
                  target_sha256=file_hash(args.target), weight_block=tile, persistent_state=[],
                  atol=2e-5, rtol=.008, limit_relative_l2=.001, runtime=runtime,
                  compute_utilization=record_h3_utilization(out,target,runtime,graph.nodes), outputs={})
    for i,(name,w,codes,scales,gain) in enumerate(fields):
        page = projection_k_page_width(plan,name)
        hw = hardware_linear(norm_hw,(codes,scales,np.zeros(w.shape[0],np.float32)),tile,page or channels,page_width=page)
        fp = F.linear(norm_fp,torch.from_numpy(w)).reshape(-1,dim)
        hw = hw.reshape(-1,dim)
        if gain is not None:
            hw = torch.from_numpy(normalized(hw.numpy(),gain,eps,tile)).bfloat16().float()
            fp = F.rms_norm(fp,(dim,),torch.from_numpy(gain),eps)
            if args.stage == "rope":
                inv = 1 / (theta ** (torch.arange(0,dim,2,dtype=torch.float32)/dim))
                angles = torch.outer(torch.arange(rows,dtype=torch.float32), inv).repeat(1,2)[:,None,:]
                def rotate(value, dtype):
                    z = value.reshape(rows,-1,dim).to(dtype)
                    lo,hi = z.chunk(2,-1)
                    return (z * angles.cos().to(dtype) + torch.cat((-hi,lo),-1) * angles.sin().to(dtype)).float()
                hw,fp = rotate(hw,torch.bfloat16),rotate(fp,torch.float32)
        bits = np.fromfile(out/f"actual.{i}.bin","<u2")
        actual = (bits.astype("<u4")<<16).view("<f4")
        if actual.size!=hw.numel() or not np.isfinite(actual).all():
            raise ValueError("invalid device output "+name)
        stats = lambda ref: compare(actual,ref.contiguous().numpy().ravel(),report["rtol"],report["atol"])
        report["outputs"][name] = dict(shape=[rows,w.shape[0]//dim,dim], binding_shape=outputs[i]["shape"],
                                       sha256=file_hash(out/f"actual.{i}.bin"),
                                       hardware_order_w8=stats(hw),checkpoint_fp32=stats(fp))
    passed = all(o["hardware_order_w8"]["outside_tolerance"]==0 and
                 o["hardware_order_w8"]["relative_l2"]<=report["limit_relative_l2"] for o in report["outputs"].values())
    report["status"] = "passed" if passed else "failed"
    save_summary(out, report)
    if not passed:
        raise ValueError("Qwen3-VL device outputs exceed W8 tolerance")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path)
    p.add_argument("--stage", choices=("qkv", "input_norm", "rope"), default="qkv")
    p.add_argument("--graph-form", choices=("direct", "reshape"), default="direct",
                   help="insert equivalent logical views at the Q/K head boundaries with reshape")
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--connected", action=argparse.BooleanOptionalAction, default=True,
                   help="compile connected Kernel SSA through Plan (use --no-connected for the legacy region importer)")
    p.add_argument("--input-plan", type=Path, help="compile connected Kernel SSA using this saved symbolic Plan")
    p.add_argument("--check-recorded", action="store_true",
                   help="verify the existing graph and constants against the checkpoint, then check recorded device outputs")
    p.add_argument("--tokens",type=int,default=8)
    p.add_argument("--out",type=Path)
    p.add_argument("--build",type=Path,default=ROOT/"build-max")
    p.add_argument("--target",type=Path,default=DEFAULT_TARGET)
    torch.set_num_threads(2)
    with torch.inference_mode():
        args = p.parse_args()
        if args.tokens<=0:
            p.error("tokens must be positive")
        if args.compile_only and args.stage == "input_norm":
            p.error("the isolated normalization test requires numerical execution")
        if args.graph_form == "reshape" and args.stage == "input_norm":
            p.error("the reshape comparison requires the Q/K head boundaries")
        if args.check_recorded and (args.compile_only or args.stage == "input_norm"):
            p.error("recorded Q/K/V acceptance requires the qkv or rope stage and a device run")
        if args.input_plan:
            if args.check_recorded:
                p.error("--input-plan performs compilation; --check-recorded checks a prior device run")
            args.input_plan = args.input_plan.resolve()
            args.connected = True
        if args.weights is None:
            package = "text_encoder_qkv" if args.tokens <= 8 else "text_encoder_qkv_s320"
            args.weights = ROOT.parent / "outputs/minimax_h3_fl2va" / package
        if args.out is None:
            profile = "lpu_max" if args.target.resolve() == DEFAULT_TARGET.resolve() else args.target.stem
            args.out=ROOT/f"results/minimax_h3_fl2va_{profile}/text_encoder/layer0_{args.stage}_s{args.tokens}"
            if args.graph_form != "direct":
                args.out = args.out.with_name(args.out.name + "_" + args.graph_form)
        args.out.mkdir(parents=True, exist_ok=True)
        save_summary(args.out, dict(status="running"))
        try:
            run(args)
        except Exception as exc:
            if json.loads((args.out/"summary.json").read_bytes())["status"] == "running":
                save_summary(args.out, dict(status="failed", error=str(exc)))
            raise

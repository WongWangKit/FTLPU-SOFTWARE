"""Compile a tiny closed W8 attention region through the public row API.

This fixture uses no checkpoint, user input or simulator. It builds one
full word plus a short tail and verifies the exact logical/physical handoff
on a real independently replayed Kernel. No Python schedules.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor(shape):
    return "tensor<" + shape + ">"


def region(rows):
    hidden, heads, dim = 640, 2, 128
    inner = heads * dim
    values = {}
    arguments = [
        "128xf32", "128xf32", f"{rows}x3xf32", f"{rows}x{hidden}xbf16",
        *([f"{hidden}x{inner}xi8"] * 3), f"{inner}x{hidden}xi8",
    ]
    for i, shape in enumerate(arguments):
        values[f"%a{i}"] = tensor(shape)
    lines = []

    def add(name, operands, attrs, shape):
        key = f"%v{len(lines)}"
        values[key] = tensor(shape)
        inputs = ", ".join(operands)
        types = ", ".join(values[x] for x in operands)
        lines.append(f'    {key} = "ftlpu.kernel.{name}"({inputs}) {{{attrs}}} : '
                     f'({types}) -> {values[key]}')
        return key

    def mm(x, w, k, n):
        return add("matmul", [x, w],
                   f'm={rows}:i64,k={k}:i64,n={n}:i64,unit="MXM",rhs_scale=1.0:f32,'
                   'rhs_block_scales=array<f32: 0.01, 0.02>,rhs_block_size=320:i64',
                   f"{rows}x{n}xf32")

    def reshape(x, shape):
        return add("reshape", [x], "", shape)

    head_type = f"1x{rows}x{heads}x{dim}xbf16"
    branches = []
    for i in range(3):
        x = mm("%a3", f"%a{4+i}", hidden, inner)
        x = add("vector_alu", [x, x], 'kind="cast",use_immediate=true,immediate=0.0:f32,reduce=false',
                f"{rows}x{inner}xbf16")
        x = reshape(x, f"{rows*heads}x{dim}xbf16")
        if i < 2:
            x = add("rms_norm", [x, f"%a{i}"], "axis=-1:i64,epsilon=1.0e-5:f32",
                    f"{rows*heads}x{dim}xf32")
            x = reshape(x, f"{rows}x{heads}x{dim}xf32")
            x = add("multi_axis_rope", [x, "%a2"], "frequencies_per_axis=16:i64,theta=1.0e4:f32",
                    f"{rows}x{heads}x{dim}xbf16")
        branches.append(reshape(x, head_type))
    context = add("flash_attention", branches, 'scale=0.08838834765:f32,causal=false,'
                  'query_position=0:i64,operand_precision="bf16_qkp"', head_type)
    y = mm(reshape(context, f"{rows}x{inner}xbf16"), "%a7", inner, hidden)
    args = ", ".join(f"%a{i}: {tensor(t)}" for i, t in enumerate(arguments))
    return (f"module {{\n  func.func @test({args}) -> {values[y]} {{\n" +
            "\n".join(lines) + f"\n    return {y} : {values[y]}\n  }}\n}}\n")


def exercise(cc, config, root, rows):
    full = root / "source.mlir"
    full.write_text(region(rows))
    flags = [cc, "--input-stage", "kernel", "--target-config", config,
             "--mxm-execution", "ws", "--sxm-architecture", "fifo", "--icu-compression", "raw-macro"]
    rejected = []

    def invoke(out, *options, source=full, expect=None):
        p = subprocess.run([*flags, "--input", source, "--output", out, *options], capture_output=True)
        log = (p.stdout + p.stderr).decode("utf-8", "replace")
        if expect is None:
            check(not p.returncode and out.exists(), (out, p.returncode, log[-1200:]))
        else:
            check(p.returncode == 1 and expect in log and not (out / "model.ftlpum").exists()
                  and not (out / "device/model.ftlpum").exists(), (out, p.returncode, log[-1000:]))
            rejected.append(out.name)

    def files(name, sizes):
        target = root / (name + ".txt")
        operands = []
        for i, size in enumerate(sizes):
            p = root / f"{name}-{i}.bin"
            pattern = b"".join(struct.pack("<H", 0x3d00 + i*7 + v) for v in range(257))
            p.write_bytes((pattern * (1 + size//len(pattern)))[:size])
            operands.append(p)
        target.write_text("".join(str(p) + "\n" for p in operands))
        return target, operands

    bound, inputs = files("bound", [512, 512, rows*12, rows*640*2, *([640*256]*4)])
    full_args = ["--logical-inputs", bound]
    manifest = root / "program.json"
    invoke(manifest, "--emit-row-program", *full_args)
    doc = read(manifest)
    archive = root / "program.json.d"
    procedure = archive / "program/program.json"
    pg = read(procedure)
    check(doc["format"] == "projected-row-program-v1" and not doc["direct_ddr"] and
          not doc["device_execution"] and doc["program_sha256"] == sha(procedure), "manifest")
    check(doc["baseline_group"] == 320 and doc["heads"] == 2 and len(doc["candidates"]) == 2,
          "trial set")
    verified = [x for x in doc["candidates"] if x["status"] == "verified"]
    check(doc["estimated_cycles_per_head"] == min(v["estimated_cycles"] for v in verified)
          and all(x["mxm_slots"] == doc["mxm_slots_per_head"] for x in verified), "cost selection")

    # Bound the logical slots independently of the on-chip schedule. A
    # retained transition may only discount its own physical ingress.
    for raw in ("0", "-1", "18446744073709551615"):
        invoke(root/("budget-"+raw), "--emit-row-program", *full_args,
               "--row-storage-bytes",raw, expect="storage")
    invoke(root/"infeasible","--emit-row-program",*full_args,"--row-storage-bytes","1",
           expect="exceeds logical row storage budget")
    capacity=root/"capacity.json"
    invoke(capacity,"--emit-row-program",*full_args,"--row-storage-bytes",str(8<<20))
    budget=read(capacity)
    layout=read(root/"capacity.json.d/program/program.json")
    check(budget["storage_allocated_bytes"]==layout["logical_storage_bytes"]<=8<<20 and
          budget["query_groups_per_session"]==layout.get("query_groups_per_session",1),
          "capacity or ordering")
    for trial in budget["candidates"]:
        if "cold_upload_bytes" not in trial:
            continue
        check(trial["cold_upload_bytes"]-trial["upload_bytes"]==trial["avoided_upload_bytes"]>=0 and
              trial["cold_estimated_startup"]>=trial["estimated_startup"]>0 and
              trial["estimated_cycles"]==trial["estimated_startup"]+trial["estimated_download"]+
                                         trial["static_cycles"], "inconsistent ingress estimate")
        if trial["query_groups_per_session"]==1:
            check(trial["avoided_upload_bytes"]==trial["repeat_handoffs"]==
                  trial["tail_handoffs"]==0,"single call took a warm credit")
    capacity_replay=["--input-row-program",capacity,*full_args,"--row-call","0"]
    invoke(root/"capacity-call",*capacity_replay)
    for filename,delta,msg in [
            ("stale-allocation",{"storage_allocated_bytes":budget["storage_allocated_bytes"]-1},
             "recorded row storage"),
            ("illegal-wave",{"query_groups_per_session":0},"invalid row session policy"),
            ("changed-limit",{"storage_budget_bytes":1},"invalid row session policy")]:
        capacity.write_text(json.dumps({**budget,**delta}))
        invoke(root/filename,*capacity_replay,expect=msg)
        check(not (root/filename/"row_launch.json").exists(),"invalid launch receipt")
    capacity.write_text(json.dumps(budget))
    groups = [(i, c) for i, c in enumerate(pg["calls"]) if c["kind"] == "context"]
    j, g = groups[0]
    check(g["head"] == 0 and len(g["links"]) >= 5, "incomplete K/V")
    template = archive / "program" / g["kernel"]
    n = g["live"]
    logical, qkv = files("head", [n*256, rows*256, rows*256])
    replay = ["--input-row-program", manifest]
    single = replay + ["--logical-inputs",logical]
    fast = root / "fast"
    invoke(fast,*single,source=template)
    check(read(fast/"standalone.json")["logical_sha256"] == list(map(sha,qkv)) and
          not (fast/"binding.json").exists(), "standalone claims a producer")
    normal = root / "normal"
    normal.mkdir()
    base = ["--logical-inputs",logical,"--require-resolved-handoffs"]
    plan = normal/"plan.mlir"
    invoke(plan,*base,"--emit-plan",source=template)
    invoke(normal/"tasks.json",*base,"--input-plan",plan,"--emit-device-tasks",
           "--device-task-inputs",normal/"inputs.txt","--verify-icu-issues",source=template)
    for name in ("model.ftlpum","task0.ftlpu"):
        check(sha(normal/name) == sha(fast/name), name)
    hashes = lambda path: [sha(Path(f)) for f in path.read_text().splitlines()]
    check(hashes(normal/"inputs.txt") == hashes(fast/"inputs.txt"), "mismatched physical inputs")
    # Test receipt-based resolution with nonuniform synthetic data. Only a
    # compiler contract test, not evidence of hardware execution.
    table = root/"sources"
    table.mkdir()
    invoke(root/"missing",*replay,*full_args,"--row-call",str(j),"--row-results",table,
           expect="invalid producer receipt")
    for k in {link[0] for link in g["links"]}:
        call = pg["calls"][k]
        path = table/str(k)
        path.mkdir()
        count = call["live"]*2*128*2
        (path/"binding.json").write_text(json.dumps(dict(format="logical-row-inputs-v1", call=k,
              identity=doc["identity"],output_bytes=count)))
        (path/"output0.bin").write_bytes(bytes((1+k,)) * count)
    complete = root/"context"
    row = [*replay,*full_args,"--row-call",str(j),"--row-results",table]
    invoke(complete,*row)
    check(read(complete/"device/row_replay.json")["reused_context_image"], "lost cache")
    for i in range(3):
        expected = b"".join(bytes((1+k,)) * (pg["calls"][k]["live"]*256)
                            for k,operand,*_ in g["links"] if operand == i)
        check((complete/f"logical{i}.bin").read_bytes()==expected, "row pitch or coverage")
    # Interface-only test. The payloads here are deliberately artificial
    # tags, not device results. The compiler supplies every ABI receipt.
    records = root/"complete-table"
    records.mkdir()
    terminal = bytearray()
    for index, request in enumerate(pg["calls"]):
        dest = records/str(index)
        invoke(dest, *replay, *full_args, "--row-call", str(index), "--row-results", records)
        binding = read(dest/"binding.json")
        check(binding["call"] == index and binding["identity"] == doc["identity"], "call identity")
        dispatch = read(dest/"row_launch.json")
        expected = {"context": [rows,128,2], "out": [256,640,1]}
        check(dispatch["terminal_output"] is (request["kind"]=="out") and
              dispatch["logical_mac_factors"] == [request["live"]]+expected.get(request["kind"],[640,256,1]),
              "logical work must match live rows and full keys")
        ordered_hashes = [sha(Path(x)) for x in Path(dispatch["inputs"]).read_text().splitlines()]
        check(dispatch["format"]=="row-launch-v1" and dispatch["call"]==index and
              dispatch["calls"]==len(pg["calls"]) and dispatch["output_bytes"]==binding["output_bytes"]
              and dispatch["identity"]==binding["identity"] and not dispatch["device_execution"] and
              sha(Path(dispatch["package"]))==dispatch["package_sha256"] and
              ordered_hashes==dispatch["physical_sha256"],"projected launch order or image")
        data = bytes([33+index]) * binding["output_bytes"]
        (dest/"output0.bin").write_bytes(data)
        if request["kind"] == "out":
            terminal.extend(data)
    # Two independent heads share all producers. The common input is
    # snapshotted only once. Every backend byte must equal single-call mode.
    grouped=root/"bound-heads"
    invoke(grouped,*replay,*full_args,"--row-call",str(j),"--row-count","2","--row-results",records)
    if rows == 326:
        # The first context call shares a directory with the six-row tail.
        check(j == rows - doc["baseline_group"] and
              sha(grouped/str(j)/"q.mlir") == sha(archive/"program"/str(j)/"q.mlir"),
              "batch damaged the pre-existing tile template")
    batch=read(grouped/"row_batch.json")
    check(batch["count"]==2 and batch["first"]==j and not batch["device_execution"] and
          batch["identity"]==doc["identity"] and
          2*batch["intermediate_bytes_read"]==batch["referenced_source_bytes"]>0 and
          len(batch["requests"])==2, "invalid batch lease accounting")
    for index,call in enumerate(batch["requests"], j):
        sub=grouped/str(index)
        check(call["call"]==index and sha(grouped/call["file"])==call["sha256"], "bad launch file")
        bound=read(sub/"row_launch.json")
        original=read(records/str(index)/"row_launch.json")
        check(bound["request_sha256"]==original["request_sha256"] and
              bound["physical_sha256"]==original["physical_sha256"] and
              read(sub/"binding.json")==read(records/str(index)/"binding.json") and
              sha(sub/"device/task0.ftlpu")==sha(records/str(index)/"device/task0.ftlpu"),
              "batch changed program, ABI or input bytes")
    for name,first,size,reason in [("dependent",j-1,"2","dependent calls"),
                                   ("large",j,"9223372036854775807","call outside row program"),
                                   ("zero",j,"0","invalid --row-count")]:
        out=root/name
        invoke(out,*replay,*full_args,"--row-call",str(first),"--row-count",size,
               "--row-results",records,expect=reason)
        check(not (out/"row_batch.json").exists() and not list(out.glob("*/row_launch.json")),
              "invalid batch became executable")
    invoke(root/"detached-count",*replay,*full_args,"--row-count","2",
           expect="--row-count needs")
    collect = [*replay, *full_args, "--row-results", records, "--assemble-rows"]
    final = root/"assembled"
    invoke(final, *collect)
    ledger = read(final/"assembly.json")
    check(terminal and (final/"output0.bin").read_bytes() == terminal and
          ledger["peak_live_bytes"] == pg["peak_live_bytes"] and
          ledger["logical_storage_bytes"] == pg["logical_storage_bytes"] and
          ledger["slots"] == len(pg["slots"]) and ledger["device_execution"] is False and
          ledger["referenced_source_bytes"] > ledger["intermediate_bytes_read"],
          "incomplete result or wrong lifetime")
    # A subset keeps the original call IDs, full keys, and every head.
    # It never publishes under the name of the complete graph output.
    last_id=len(pg["calls"])-1
    last=pg["calls"][last_id]
    roots={last_id}
    for idx in reversed(range(last_id+1)):
        if idx in roots:
            roots.update(edge[0] for edge in pg["calls"][idx]["links"])
    check(last["kind"]=="out" and 0 in roots and len(roots)<len(pg["calls"]), "bad slice control")
    view=["--row-output-starts",str(last["row"])]
    planned=root/"selected-plan"
    invoke(planned, *replay, *full_args, *view)
    subset=read(planned/"row_selection.json")
    check(subset["rows"]==last["live"] and subset["source_rows"]==rows and
          [c["call"] for c in subset["calls"]]==sorted(roots) and
          not (planned/"assembly.json").exists() and not subset["device_execution"],
          "incorrect transitive closure")
    skipped=next(i for i in range(last_id) if i not in roots)
    ignored=records/str(skipped)/"output0.bin"
    contents=ignored.read_bytes()
    ignored.write_bytes(b"")
    part=root/"selected-assembly"
    invoke(part,*collect,*view)
    report=read(part/"assembly.json")
    check(report["format"]=="selected-row-results-v1" and report["rows"]==last["live"] and
          report["selection_sha256"]==sha(planned/"row_selection.json")==sha(part/"row_selection.json")
          and (part/"selected.bin").read_bytes()==(records/str(last_id)/"output0.bin").read_bytes()
          and not (part/"output0.bin").exists() and report["peak_live_bytes"]<=ledger["peak_live_bytes"]
          and [(c["call"],c["last"]) for c in report["calls"]]==
              [(c["call"],c["last"]) for c in subset["calls"]],"unverified partial results")
    ignored.write_bytes(contents)
    for num,invalid in enumerate(("1","0,0","0,","-1",str(rows),str(last["row"])+",0")):
        invoke(root/f"bad-stripe-{num}",*replay,*full_args,"--row-output-starts",invalid,
               expect="invalid --row-output-starts" if num not in (0,4) else "exact ordered output")
    invoke(root/"mixed-selection",*replay,*full_args,*view,"--row-call","0",
           expect="requires a row program without --row-call")
    def reject_assembly(tag, why):
        out = root/tag
        invoke(out, *collect, expect=why)
        check(not (out/"output0.bin").exists() and not (out/"assembly.json").exists(),
              "published an incomplete assembly")

    bad_source = records/"0/output0.bin"
    baseline = bad_source.read_bytes()
    bad_source.write_bytes(bytes(len(baseline)))
    reject_assembly("changed-producer", "operand mismatch")
    invoke(root/"changed-required-k",*collect,*view,expect="operand mismatch")
    bad_source.write_bytes(baseline)
    edge = records/str(j)/"binding.json"
    clean = edge.read_bytes()
    changed = read(edge)
    changed["producers"][0]["call"] += 1
    edge.write_text(json.dumps(changed))
    reject_assembly("other-source","source mismatch")
    edge.write_bytes(clean)
    last = records/str(len(pg["calls"])-1)/"output0.bin"
    last.write_bytes(last.read_bytes()[:-4])
    reject_assembly("truncated-end","output size mismatch")
    invoke(root/"mixed-requests",*collect,"--row-call","0",expect="without --row-call")
    qkv[1].write_bytes(qkv[1].read_bytes()[:-2])
    invoke(root/"short",*single,source=template,expect="logical tensor changed")
    qkv[1].write_bytes(qkv[1].read_bytes()+b"\0\0")
    bad = root/"wrong.mlir"
    bad.write_text(template.read_text().replace("module {","module { ",1)+"\n")
    invoke(root/"mismatch",*single,source=bad,expect="context template")
    invoke(root/"wrong-flag",*single,"--row-tile-trials","2",source=template,
           expect="row tile options require")
    descriptor = archive / "contexts" / ("q"+str(n)) / "bindings.json"
    clean = descriptor.read_bytes()
    descriptor.write_bytes(clean + b"\n")
    invoke(root/"stale",*single,source=template,expect="context descriptor changed")

    def malformed(name, mutate):
        image = json.loads(clean)
        mutate(image["input_sources"])
        descriptor.write_text(json.dumps(image))
        saved = json.loads(json.dumps(doc))
        for variant in saved["context_templates"]:
            if variant["rows"] == n:
                variant["bindings_sha256"] = sha(descriptor)
        manifest.write_text(json.dumps(saved))
        invoke(root/name,*single,source=template,expect="incomplete context bindings")

    def corrupt_view(records):
        field = next(x for x in records if x["logical_argument"] == 1)
        field["column_view"] = "/columns@0:128,1,320"
    malformed("column", corrupt_view)
    malformed("constant",lambda v:v[0].update(shape=[-1,32]))
    malformed("missing-row",lambda v:next(x for x in v if x["logical_argument"] == 1).update(
              source_offset=128))
    malformed("duplicate",lambda v:v[0].update(binding_index=1))
    descriptor.write_bytes(clean)
    manifest.write_text(json.dumps(doc))
    old = inputs[3].read_bytes()
    inputs[3].write_bytes(bytes(len(old)))
    invoke(root/"changed-hidden",*replay,*full_args,"--row-call","0",expect="row program inputs changed")
    inputs[3].write_bytes(old)
    kernel = template.read_text()
    for x in doc["variants"]:
        if x.get("kernel_sha256") == sha(template):
            x["task_sha256"]="0"*64
    manifest.write_text(json.dumps(doc))
    invoke(root/"bad-image",*single,source=template,expect="context replay differs")
    check(kernel == template.read_text(),"template was changed")
    print("Projected row program verified, independent image and inputs identical,",len(rejected),"rejections")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile",type=Path,required=True)
    parser.add_argument("--target-config",type=Path,required=True)
    a = parser.parse_args()
    cfg = read(a.target_config)
    topo = cfg["topology"]
    if (topo["tiles_per_slice"] * topo["lanes_per_tile"] != 320 or
            cfg["sxm"]["transpose_architecture"] != "fifo" or cfg["vxm"]["alus"] != 16):
        raise SystemExit(77)
    for rows in (496, 326):
        with tempfile.TemporaryDirectory() as folder:
            exercise(a.compile.resolve(), a.target_config.resolve(), Path(folder), rows)

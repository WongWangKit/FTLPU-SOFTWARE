"""Exercise one public torch.export path for both closed row graph families."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler/tools"))


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_reference_reader(folder):
    """Synthetic bytes only. No simulator, runner records or device claims."""
    import numpy as np
    from frontend_projected_reference import digest as fingerprint, verify_boundaries, compare_pytorch

    folder.mkdir()
    # Three rows and a partial second stripe. Two heads let the test detect
    # selecting the adjacent head even when the byte lengths are identical.
    matrix = np.arange(6, dtype="<f4").reshape(3, 2)
    x = np.arange(6, dtype="<u2").reshape(3, 2)
    def sig(a):
        return [fingerprint(a[:2]), fingerprint(a[2:])]

    gold = dict(format="projected-native-reference-v1", device_execution=False, stripe=2,
                keys=3, shape=[3, 2, 2, 1], context_stripes=[sig(x[:, i:i+1]) for i in range(2)],
                projections={"q": sig(x), "out": sig(matrix)}, output=fingerprint(matrix))
    graph = dict(rows=3, heads=2, width=1, stripe=2, calls=[])
    assembly = dict(format="logical-row-results-v1", calls=[], rows=3, dtype="f32",
                    output_stripes=2, output_sha256=gold["output"])

    def add(name, head, first, data, sources):
        i = len(graph["calls"])
        graph["calls"].append(dict(kind=name, head=head, row=first, live=len(data),
                                   links=[[source] for source in sources]))
        assembly["calls"].append(dict(call=i, output_sha256=fingerprint(data), bytes=data.nbytes))
        dest = folder/str(i)
        dest.mkdir()
        data.tofile(dest/"output0.bin")

    add("q", -1, 0, x, [])
    add("context", 0, 0, x[:, 0:1], [0])
    add("context", 1, 0, x[:, 1:2], [0])
    add("out", -1, 0, matrix[:2], [1, 2])
    add("out", -1, 2, matrix[2:], [1, 2])
    matrix.tofile(folder/"full")
    matrix[2:].tofile(folder/"tail")
    tail = dict(assembly, format="selected-row-results-v1", rows=1, output_stripes=1,
                calls=assembly["calls"][:3]+assembly["calls"][4:], output_sha256=fingerprint(matrix[2:]))

    def verify(data, filename):
        return verify_boundaries(gold, graph, data, folder, folder/filename)

    require(verify(assembly, "full")["checked_output"] == 6, "full check")
    require(verify(tail, "tail")["checked_output"] == 2, "tail check")
    for bad in (dict(tail, calls=tail["calls"][1:]), dict(tail, rows=3),
                dict(tail, format="logical-row-results-v1")):
        try:
            verify(bad, "tail")
        except ValueError:
            pass
        else:
            raise AssertionError("accepted incorrect closure")
    graph["calls"][1]["head"] = 1
    try:
        verify(assembly, "full")
    except ValueError as ex:
        require("native bit mismatch" in str(ex), str(ex))
    else:
        raise AssertionError("accepted a substituted head")
    graph["calls"][1]["head"] = 0
    matrix[2, 1] += 1
    matrix.tofile(folder/"pytorch.f32")
    (folder/"pytorch.json").write_text(json.dumps(
        dict(dtype="f32", heads=2, key_length=3, shape=[3, 2], sha256=fingerprint(matrix))))
    change = compare_pytorch(folder, tail, graph, folder/"tail")
    require(change["outside_tolerance"] == 1 and not change["passed"] and
            change["first_mismatch"]["query"] == 2, "wrong global row or tolerance")


def exercise(opt, config, folder):
    audit_reference_reader(folder/"numbers")
    import torch
    from ftlpu_frontend import export_model
    from ftlpu_frontend.block_linear import BlockLinear, direct_silu
    from ftlpu_frontend.bundle import validate_bundle
    from frontend_projected_attention import ProjectedAttention
    sys.path.insert(0, str(ROOT / "tools"))
    from row_device import bound, groups, replay_args, selected_groups

    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(1228)
    rows, hidden, heads, width = 496, 640, 2, 128
    # The independent-half contract includes a paged K reduction and a
    # complete four-word W1 band. Use the existing gated regression shape.
    # Exercise the padded hidden dimension too (the last physical
    # K-band is wider than its logical tail).
    gate_hidden, inner = 3456, 2560

    def weight(n, k, split=False):
        codes = torch.randint(-127, 128, (n, k), generator=generator, dtype=torch.int8)
        groups = 2 if split else 1
        scales = torch.full((groups*((n//groups+319)//320), (k+319)//320), 0.0078125)
        return BlockLinear(codes, scales, 320, independent_halves=split)

    class Gated(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = weight(inner*2, gate_hidden, True)
            self.down = weight(gate_hidden, inner)

        def forward(self, value):
            up, gate = self.gate(value).chunk(2, dim=-1)
            return self.down(direct_silu(gate) * up)

    x = torch.randn(rows, hidden, generator=generator, dtype=torch.bfloat16)
    pos = torch.randn(rows, 3, generator=generator)
    attn = ProjectedAttention([weight(heads*width, hidden) for _ in range(3)] +
                              [weight(hidden, heads*width)], [torch.ones(width), torch.ones(width)],
                              heads=heads, width=width, epsilon=1e-6, frequencies=16, theta=10000.)
    # CPU-only control. The first input stripe is common to the two cases.
    # Its Q/K/V must agree, but excluding the last 176 keys changes context.
    from frontend_projected_reference import reference
    target = read(config)
    ref = reference(attn, (pos, x), target)
    cut = ref["stripe"]
    require(cut == 320 and cut < rows, "expected the MAX projection fixture")
    short = reference(attn, (pos[:cut], x[:cut]), target)
    require(ref["device_execution"] is False and ref["keys"] == rows and
            all(ref["projections"][name][0] == short["projections"][name][0]
                for name in ("q", "k", "v")) and
            all(ref["context_stripes"][h][0] != short["context_stripes"][h][0]
                for h in range(heads)) and
            ref["projections"]["out"][0] != short["projections"]["out"][0],
            "local and full-key attention were not distinguished")
    settings = dict(target_config=config, sxm_architecture="fifo", icu_compression="raw-macro",
                    mxm_execution="ws", row_tile_trials=1)
    y = torch.randn(rows, gate_hidden, generator=generator, dtype=torch.bfloat16)
    for name, model, inputs in (("attention", attn, (pos, x)), ("gate", Gated(), (y,))):
        dest = folder/name
        attention = name == "attention"
        export_model(model.eval(), dest, example_inputs=inputs,
                     attention_precision="bf16_qkp" if attention else None,
                     backend_tool=opt, backend_pipeline="ftlpu-row-program", backend_options=settings)
        validate_bundle(dest)
        report = read(dest/"report.json")
        stage, = [s for s in report["stages"] if s["stage"] == "backend"]
        require(stage.get("device_execution") is False and stage["row_program"] == "row_program.json"
                and "--emit-row-program" in stage["command"], "wrong backend invocation")
        program = read(dest/"row_program.json")
        archived = dest/"row_program.json.d"
        sampled = [x for x in program["variants"] if "download_bytes" in x]
        require(sampled and all(0 < x["available_tx_lanes"] <= 8 and
                x["minimum_output_batches"] > 0 and x["estimated_download"] > 0
                for x in sampled), "physical TX burst accounting")
        dispatch = list(groups(program, archived))
        launch = folder/(name+"-first")
        compiler = opt.with_name("ftlpu-compile"+opt.suffix)
        results = folder/(name+"-empty")
        results.mkdir()
        require(dispatch[0] == (0,1), "unexpected first call")
        subset = folder/(name+"-picked")
        subprocess.run([compiler, *replay_args(dest, config), "--row-output-starts", "0",
                        "--output", subset], check=True)
        picked = read(subset/"row_selection.json")
        filtered = list(selected_groups(dispatch, picked, program["identity"]))
        require([i for first,n in filtered for i in range(first,first+n)] ==
                [x["call"] for x in picked["calls"]] and picked["stripes"][0]["row"]==0,
                "wrong selected dependency closure")
        spec = dict(picked, calls=[{"call":i} for i in (0,2,3,4)])
        require(list(selected_groups([(0,2),(2,2),(4,2)],spec,program["identity"])) ==
                [(0,1),(2,2),(4,1)],"partial link or duplicate call")
        for bad in ((-1,), (0,0), (1,0), (True,), (2,)):
            try:
                list(selected_groups([(0,2)],dict(picked,calls=[{"call":i} for i in bad]),
                                     program["identity"]))
            except RuntimeError:
                pass
            else:
                raise AssertionError("invalid selected calls accepted")
        subprocess.run([compiler, *replay_args(dest, config, results),
                        "--row-call", "0", "--row-count", "1", "--output", launch], check=True)
        image, _, _, requests = bound(launch, 0, 1, program["identity"])
        require(digest(image) == requests[0]["package_sha256"], "unbound first package")
        try:
            bound(launch, 0, 1, "incorrect")
        except RuntimeError as error:
            require("invalid row receipt" in str(error), str(error))
        else:
            raise AssertionError("wrong input identity was accepted")
        if attention:
            require(program["format"] == "projected-row-program-v1" and
                    program["kernel_sha256"] == digest(dest/"model.kernel.mlir") and
                    program["program_sha256"] == digest(archived/"program/program.json") and
                    "identity" in program, "wrong attention program")
            views = read(archived/"program/tiles.json")["query_groups"]
            require(sum(v["live"] for v in views) == rows and all(v["keys"] == rows for v in views),
                    "missing global keys")
        else:
            require(program["format"] == "ftlpu.row_program.v1" and
                    sum(t["live_rows"] for t in program["requests"]) == rows, "wrong gated program")
            # Row padding and sequence checks only. No device or model
            # arithmetic is used to generate this artificial payload.
            requests = folder/"gate-results"
            wanted = bytearray()
            for item in program["requests"]:
                sub = requests/str(item["index"])
                sub.mkdir(parents=True)
                data = bytes([11+item["index"]]) * item["byte_count"]
                wanted.extend(data)
                extra = (item["physical_rows"]-item["live_rows"])*2*gate_hidden
                (sub/"output0.bin").write_bytes(data+b"X"*extra)
            flags = [opt.with_name("ftlpu-compile"+opt.suffix), "--input-stage", "kernel",
                     "--input", dest/"model.kernel.mlir", "--logical-inputs", dest/"logical_inputs.txt",
                     "--input-row-program", dest/"row_program.json", "--target-config", config,
                     "--row-results", requests, "--assemble-rows"]
            # Replay the same call ABI as a projected region. This must
            # reference the prepacked immutable buffers, not repack weights.
            playback = [*flags[:-1], "--mxm-execution","ws","--sxm-architecture","fifo",
                        "--icu-compression","raw-macro"]
            for i,item in enumerate(program["requests"]):
                dst = folder/f"bound-{i}"
                subprocess.run([*playback,"--row-call",str(i),"--output",dst],check=True)
                launch = read(dst/"row_launch.json")
                listing = archived/item["inputs"]
                paths = [Path(x) for x in listing.read_text().splitlines()]
                require(launch["format"]=="row-launch-v1" and launch["call"]==i and
                        launch["calls"]==len(program["requests"]) and not launch["device_execution"]
                        and launch["identity"]==program["identity"] and Path(launch["inputs"])==listing
                        and Path(launch["package"])==archived/item["package"] and
                        digest(archived/item["package"])==launch["package_sha256"] and
                        [digest(x) for x in paths]==launch["physical_sha256"] and
                        launch["logical_mac_factors"]==[item["live_rows"],gate_hidden,inner,3] and
                        launch["terminal_output"] is True and
                        launch["output_bytes"]==item["physical_rows"]*gate_hidden*2 and
                        item["request_sha256"]==launch["request_sha256"],"stripe launch integrity")

            if len(program["requests"])>1:
                group = folder/"bound-gate-group"
                subprocess.run([*playback,"--row-call","0","--row-count","2","--output",group],check=True)
                batch=read(group/"row_batch.json")
                require(batch["count"]==2 and batch["intermediate_bytes_read"]==0 and
                        batch["referenced_source_bytes"]==0 and not batch["device_execution"] and
                        all(read(group/str(j)/"row_launch.json")==read(folder/f"bound-{j}"/"row_launch.json")
                            for j in range(2)), "inconsistent gated replay")
            def reject(name, index, message):
                dst = folder/name
                result = subprocess.run([*playback,"--row-call",str(index),"--output",dst],capture_output=True)
                require(result.returncode==1 and message in result.stderr and
                        not (dst/"row_launch.json").exists(),result.stderr[-512:])
            reject("past-end",len(program["requests"]),b"out-of-range")
            arg=next(x for x in paths if x.parent==listing.parent)
            before=arg.read_bytes()
            arg.write_bytes(bytes([before[0]^1])+before[1:])
            reject("modified-operand",i,b"physical inputs or package changed")
            arg.write_bytes(before)
            saved=listing.read_bytes()
            listing.write_text("\n".join(map(str,reversed(paths)))+"\n")
            reject("wrong-order",i,b"invalid physical row input")
            listing.write_bytes(saved)
            temp = folder/"gate-assembly"
            subprocess.run([*flags,"--output",temp],check=True)
            require((temp/"output0.bin").read_bytes()==wanted and not read(temp/"assembly.json")["device_execution"],
                    "incorrectly published physical padding or claimed execution")
            selection=["--row-output-starts", str(program["requests"][-1]["row"])]
            plan=folder/"gate-subset-plan"
            partial=folder/"gate-subset"
            subprocess.run([*flags[:-3], *selection, "--output",plan],check=True)
            subprocess.run([*flags,*selection,"--output",partial],check=True)
            required=read(plan/"row_selection.json")
            report=read(partial/"assembly.json")
            require(required["calls"]==[{"call":len(program["requests"])-1, "last":-1}]
                    and report["selection_sha256"]==digest(plan/"row_selection.json")
                    and report["format"]=="selected-row-results-v1"
                    and not (partial/"output0.bin").exists()
                    and (partial/"selected.bin").read_bytes()==data, "gate selection or padding")
            (sub/"output0.bin").write_bytes(data[:-2])
            invalid = folder/"gate-incomplete"
            err = subprocess.run([*flags,"--output",invalid],capture_output=True)
            require(err.returncode==1 and b"wrong physical row output size" in err.stderr and
                    not (invalid/"output0.bin").exists(), "accepted missing stripe bytes")
        print("Verified", name, program["format"], stage["status"], flush=True)

    # Reload a saved, trusted PyTorch archive through the command line. The
    # original example_inputs are part of the archive, not a second fixture.
    dest = folder/"archive"
    subprocess.run([sys.executable, "-B", ROOT/"tools/export_hf.py",
                    "--input-pt2", folder/"attention/capture.pt2", "--output", dest,
                    "--backend-tool", opt, "--backend-pipeline", "ftlpu-row-program",
                    "--target-config", config, "--attention-precision", "bf16_qkp",
                    "--icu-compression", "raw-macro", "--sxm-architecture", "fifo",
                    "--mxm-execution", "ws", "--row-tile-trials", "1"], check=True)
    validate_bundle(dest)
    first = read(folder/"attention/row_program.json")
    replay = read(dest/"row_program.json")
    require(first["identity"] == replay["identity"] and first["context_templates"] == replay["context_templates"],
            "archive changed kernel, logical data, program or selected images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opt", type=Path, required=True)
    parser.add_argument("--target-config", type=Path, required=True)
    args = parser.parse_args()
    cfg = read(args.target_config)
    topo = cfg["topology"]
    if topo["tiles_per_slice"] * topo["lanes_per_tile"] != 320 or cfg["vxm"]["alus"] != 16 or \
            cfg["sxm"]["transpose_architecture"] != "fifo" or importlib.util.find_spec("torch") is None:
        raise SystemExit(77)
    with TemporaryDirectory(prefix="row entry ") as temp:
        exercise(args.opt.resolve(), args.target_config.resolve(), Path(temp))

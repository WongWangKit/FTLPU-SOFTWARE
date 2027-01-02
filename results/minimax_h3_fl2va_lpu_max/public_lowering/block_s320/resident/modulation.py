"""Check the actual program reads for each logical modulation and gain row."""
import argparse
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "compiler/tests"))
from h3_block_bindings import bindings
from h3_block_evidence import command_rows, fields
from h3_block_link import load, sha, require

PORTS = dict(msa=(2, 3), res1=(2,), mlp=(2, 3), res2=(2,))


def split_schedule(folder, graph, writes, sources, rows):
    """Use the program's output port to associate each out-of-order 80-row chain with its input."""
    with (folder / "icu/vxm_columns.csv").open(encoding="utf8") as f:
        columns = {(int(s["accept_cycle"]), int(s["column"])): s for s in csv.DictReader(f)}
    seen, ordered = set(), {}
    for node in graph["nodes"]:
        match = re.fullmatch(r"region0\.affine(\d+)\.r(\d+)", node["name"])
        require(match, "unknown quarter")
        c, r = map(int, match.groups())
        require((c, r) not in seen and r in range(0, 320, 80), "duplicated quarter")
        seen.add((c, r))
        at = node["nominal_start"]
        home, = node["direct_output_layouts"]
        outputs = []
        for side in ("W", "E"):
            for plane, sl in enumerate(home["slices"]):
                beat, sr = writes[side, home["bank"], sl, home["base_row"]]
                require(at <= beat < node["nominal_end"] and sr[0]=="E" and int(sr[1:])%2 == plane,
                        "residual output port")
                outputs.append(int(sr[1:])//2)
        k = outputs[0]
        require(outputs == [k,k,k+4,k+4] and k < 4, "residual output copies")
        mul, add, copy = [columns[at, k*3+i] for i in range(3)]
        require([s["operation"] for s in (mul, add, copy)] == ["Multiply", "Add", "Bypass"]
                and all(s["repeat"] == "80" and s["interval"] == "1" for s in (mul, add, copy))
                and mul["lhs_source"] == mul["rhs_source"] == "Stream"
                and add["emit"] == copy["emit"] == "1" and int(add["output_pair"]) == k and int(copy["output_pair"]) == k+4
                and add["rhs_source"] == copy["lhs_source"] == "Column"
                and int(add["rhs_index"]) == k*3 and int(copy["lhs_index"]) == k*3+1,
                "invalid residual dataflow")
        for plane, sl in enumerate(sources[2,c].slices):
            key = (2,c,plane)
            candidates = []
            # SR arrival is one hop after the last source MEM group.
            for op in ("lhs", "rhs"):
                pair = int(mul[op+"_index"])
                side = "E" if pair < 8 else "W"
                stream = "W" + str(2*pair+plane)
                read = at + int(mul[op+"_source_offset"]) - 1 - sl//4
                group = sorted(t for t in rows[key] if read <= t[0] < read+80 and t[2:] == (side, stream))
                if group:
                    require([t[0] for t in group] == list(range(read,read+80)), "incomplete operand")
                    candidates.append(group)
            require(len(candidates)==1, f"gate source {c} {r} {plane} {at} {k} {sl} {rows[key][:1]}")
            slots = ordered.setdefault(key, [None]*320)
            slots[r:r+80] = candidates[0]
    require(len(seen) == 68 and set(rows) == set(ordered), "missing quarter")
    for key in rows:
        require(Counter(rows[key]) == Counter(ordered[key]), "unaccounted physical reads")
    return ordered


def audit(root, program):
    summary = load(root / "summary.json")
    manifest = load(root / "launch.json")
    check = load(root / "mem.json")
    require(summary["execution"]["manifest"] == sha(root / "launch.json") == sha(program / "launch.json"),
            "wrong launch manifest")
    require(check["measured"] == summary["pipeline_sha256"], "trace not verified")
    out = {}
    for part in manifest["parts"]:
        n = part["name"]
        if n not in PORTS:
            continue
        p = program / n / "device"
        folder = root / "run1" / n / "task0"
        linked = folder / "actual.runtime.ftlpu"
        require(sha(linked) == summary["packages"][n]["runtime_image"], "different linked image")
        require(sha(p / "model.ftlpum") == part["package"], "different package")
        live, _ = bindings(linked)
        declared, _ = bindings(p / "task0.ftlpu")
        graph = load(p / "graph_plan.json")
        inputs = graph["input_sources"]
        narrow = False
        # Identify each logical row by its physical bank, address and plane.
        targets, values = {}, {}
        for src in inputs:
            arg = src["logical_argument"]
            gain = arg == 1 and n in ("msa", "mlp")
            if not gain and arg not in PORTS[n]:
                continue
            i = src["binding_index"]
            b = live[i]
            require(b == declared[i], "placement changed after link")
            origin, c = divmod(src["source_offset"], 5376)
            require(c % 320 == 0 and c < 5376 and origin == 0, "unexpected logical offsets")
            require(b.mask == 3 and b.bank in (0, 1) and b.stride == 1 and not b.pieces, "planar input")
            if gain:
                narrow = b.dtype == 5
                require(b.count == 1 and (b.dtype, len(b.slices)) in ((4,4),(5,2)), "gain shape")
            else:
                require(b.count == 3 and b.dtype == 5 and len(b.slices) == 2, "modulation shape")
            require(b.shape == (b.count, 320) and b.size == b.count * len(b.slices) * 320, "physical bytes")
            require((arg,c) not in values, "duplicate binding")
            values[arg,c] = b
            for plane, sl in enumerate(b.slices):
                for r in range(b.count):
                    key = b.bank, sl, b.base+r
                    require(key not in targets, "overlapping columns")
                    targets[key] = ((arg, c, plane), r)
        mods = len(PORTS[n]) * 17
        gains = 17 if n in ("msa", "mlp") else 0
        require(len(values) == mods + gains, "missing physical inputs")
        rows = defaultdict(list)
        writes = {}
        for file in (folder / "icu").glob("mem_*.icu.csv"):
            name = file.name.split(".")[0]
            side, sl, bank = re.fullmatch(r"mem_([EW])_slice(\d+)_bank(\d+)", name).groups()
            for macro in command_rows(folder / "icu", name, "execution"):
                field = fields(macro["details"])
                a = int(field["address_base"])
                t = int(macro["start_cycle"])
                if n == "res2" and macro["opcode"] == "MEM_WRITE_MACRO":
                    wk = side, int(bank), int(sl), a
                    require(wk not in writes and int(macro["count0"]) == 80, "unexpected quarter overwrite")
                    writes[wk] = t, field["stream"]
                require(int(macro["count2"]) == 1 and field["induction_target"] == "1", "unexpected MEM loop")
                for outer in range(int(macro["count1"])):
                    for inner in range(int(macro["count0"])):
                        addr = a + inner*int(field["induction_stride0"]) + outer*int(field["induction_stride1"])
                        key = int(bank), int(sl), addr
                        if key not in targets:
                            continue
                        require(macro["opcode"] == "MEM_READ_MACRO", "unexpected overwriting of constants")
                        name1, r = targets[key]
                        beat = t + inner*int(macro["cycle_stride0"]) + outer*int(macro["cycle_stride1"])
                        rows[name1].append((beat, r, side, field["stream"]))
        if n == "res2":
            rows = split_schedule(folder, graph, writes, values, rows)
        digest = Counter()
        for (arg, c), b in values.items():
            expected = [0] * 320 if b.count == 1 else [0] * 32 + [1] * 32 + [2] * 256
            first = []
            for plane, sl in enumerate(b.slices):
                times = rows[arg,c,plane] if n == "res2" else sorted(rows[arg,c,plane])
                require([t[1] for t in times] == expected, f"{n} {arg} {c} {plane} address sequence: {len(times)}")
                require(len({(t[0],t[2],t[3]) for t in times}) == 320, "duplicate time")
                first.append(times)
            for i in range(0,len(first),2):
                a, b2 = first[i:i+2]
                require(all(x[2]==y[2] and int(x[3][1:])+1==int(y[3][1:]) and
                            x[0]+b.slices[i]//4 == y[0]+b.slices[i+1]//4 for x,y in zip(a,b2)),
                        f"byte plane skew {n} {arg} {c}")
                digest.update(t[2] for t in a)
        out[n] = dict(modulation_words=mods, gain_words=gains, gain_bf16=narrow,
                      bytes=sum(x.size for x in values.values()), reads=sum(map(len, rows.values())),
                      sides=dict(digest), timing=summary["packages"][n]["timing"],
                      packing=summary["packages"][n]["icu"]["column_packing"])
        print(n, len(values), sum(map(len,rows.values())), dict(digest), flush=True)
    require(set(out)==set(PORTS), "incomplete vector chain")
    return dict(measured=summary["pipeline_sha256"], sequence=[32,32,256], stages=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("program", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.program)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")

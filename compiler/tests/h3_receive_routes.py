"""Bind scheduled NVX2 operand roles to the MEM and column bytes actually issued.

The arithmetic and dataflow checks name logical ports. Only this view translates
ports. It keeps the physical index for repacking the complete instruction image
and does not change addresses, sampling, repetitions, headers or control.
"""
from collections import defaultdict
import re


def operand_rows(icu, graph, read):
    routes = [r for r in graph.get("physical_schedule", {}).get("regions", ())
              if r.get("role") == "page_receiver_route"]
    if not routes:
        return read

    def require(ok, reason):
        if not ok:
            raise ValueError("receiver route: " + reason)

    ops = defaultdict(list)
    for c in read(icu/"vxm_columns.csv"):
        ops[int(c["accept_cycle"])].append(c)
    alias, samples = {}, {}
    for route in routes:
        at, old, new, width = (route[k] for k in ("frame", "from", "to", "width"))
        require(route["start"] <= at < route["end"] and at not in alias
                and 0 <= old < 32 and 0 <= new < 32 and old//16 == new//16 and old != new
                and width in (2, 4) and old % width == new % width == 0
                and 0 <= route["new_rx"] < route["old_rx"] and route["estimated_saved"] > 0,
                "invalid frame or port group")
        alias[at] = (new//2, old//2)
        owners = {}
        for c in ops[at]:
            for arm in ("lhs", "rhs"):
                if c[arm+"_source"] != "Stream":
                    continue
                base = 2*int(c[arm+"_index"])
                size = 2 if c[arm+"_format"] == "BF16" else 4
                sample = at+int(c[arm+"_source_offset"])
                use = base, size, sample, int(c["repeat"])
                for byte in range(base, base+size):
                    require(owners.setdefault(byte, use) == use, "overlapping physical inputs")
        require(new in owners and owners[new][:2] == (new, width)
                and not owners.keys() & set(range(old, old+width)), "missing or aliased input")
        _, _, edge, count = owners[new]
        for byte in range(width):
            key = "EW"[new//16], new+byte, edge
            require(key not in samples, "duplicate sample")
            samples[key] = old+byte, count

    # Match the VXM source edge after the actual slice-to-VXM hop.
    windows = defaultdict(list)
    for (side, wire, edge), (_, count) in samples.items():
        windows[side, wire].append((edge, edge+count))
    mapped, seen = {}, set()
    for path in icu.glob("mem_*.icu.csv"):
        side, sl = re.fullmatch(r"mem_([EW])_slice(\d+)_bank\d+\.icu\.csv", path.name).groups()
        for row in read(path):
            if row["phase"] != "execution" or row["opcode"] != "MEM_READ_MACRO":
                continue
            port = re.search(r"\bstream=W(\d+)\b", row["details"])
            if not port:
                continue
            start = int(row["start_cycle"])
            first = start+int(sl)//4+1
            end = int(row["end_cycle"])+int(sl)//4+2
            key = side, int(port[1]), first
            # Other MEM macros must not enter a renamed interval, even
            # on different queues or after the first beat. For strided
            # trains require the whole envelope to be disjoint.
            hits = [lo for lo, hi in windows[side, key[1]] if lo < end and first < hi]
            if not hits:
                continue
            require(hits == [first], "overlapping reverse MEM streams")
            old, count = samples[key]
            identity = path.name, start
            require(key not in seen and identity not in mapped and int(row["expanded_fu_issues"]) == count
                    and int(row["end_cycle"])-start+1 == count, "incorrect MEM train")
            seen.add(key)
            mapped[identity] = key[1], old
    require(seen == samples.keys(), "missing or duplicate MEM byte")

    def logical(path):
        for row in read(path):
            if path.name == "vxm_columns.csv" and (at := int(row["accept_cycle"])) in alias:
                physical, role = alias[at]
                row = row.copy()
                for arm in ("lhs", "rhs"):
                    if row[arm+"_source"] == "Stream" and int(row[arm+"_index"]) == physical:
                        row[arm, "wire"] = (role, physical)
                        row[arm+"_index"] = str(role)
            elif (path.name.startswith("mem_") and row["phase"] == "execution"
                  and row["opcode"] == "MEM_READ_MACRO"
                  and (port := mapped.get((path.name, int(row["start_cycle"]))))):
                wire, role = port
                row = row.copy()
                row["details"], n = re.subn(rf"\bstream=W{wire}\b", f"stream=W{role}", row["details"])
                require(n == 1, "MEM stream changed")
                row["mem", "wire"] = wire
            yield row
    return logical

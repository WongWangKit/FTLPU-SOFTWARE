#!/usr/bin/env bash
# Execute one batch, one time point, one block. The C++ launcher owns all
# intermediate routing and all computation is from the six raw programs.
set -euo pipefail
ulimit -s 65536
# Numeric checks can omit the large traces. The performance evidence
# script below requires full tracing, including actual linked images.
export FTLPU_SIM_MXM_THREADS=${FTLPU_SIM_MXM_THREADS:-4}
export FTLPU_PACKAGE_TRACE=${FTLPU_PACKAGE_TRACE:-full} FTLPU_PACKAGE_TIMING=1
case "$FTLPU_PACKAGE_TRACE" in full|off) ;; *) echo "Expected full or off" >&2; exit 2;; esac
export FTLPU_SESSION_PROGRESS=1 FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=fifo FTLPU_WEIGHT_DDR_LAYOUT=AUTO
bins=$(cd "$1" && pwd)
result=$2
mkdir "$result"
printf 'trace=%s threads=%s sxm=%s ddr=%s\n' "$FTLPU_PACKAGE_TRACE" "$FTLPU_SIM_MXM_THREADS" \
  "$FTLPU_FILE_RUNNER_SXM_ARCHITECTURE" "$FTLPU_WEIGHT_DDR_LAYOUT" > "$result/settings.txt"
parts=(msa attention res1 mlp ffn res2)
python3 - <<'PY'
import json,hashlib
from pathlib import Path
for file,want in json.loads(Path("launch.json").read_bytes())["sources"].items():
    h=hashlib.sha256()
    with open(file,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    if h.hexdigest()!=want:
        raise ValueError(file)
PY
sha256sum "$bins"/{resident_stage_pair_runner,ftlpu_icu_program_export} launch.json >"$result"/identity.sha256
args=()
for part in "${parts[@]}"; do
    args+=("$part/model.ftlpum" "$part/launch.txt" "$result/$part")
done
printf '%q ' "$bins/resident_stage_pair_runner" --package "${args[@]}" > "$result/launch.cmd"
date -u >"$result/start.utc"
stdbuf -oL -eL "$bins/resident_stage_pair_runner" --package "${args[@]}" >"$result/run.log" 2>&1 || { tail -25 "$result/run.log";exit 1; }
date -u >"$result/finish.utc"
for part in "${parts[@]}"; do
    folder="$result/$part"
    if test "$FTLPU_PACKAGE_TRACE" = off; then
        test ! -e "$folder/runtime.pipeline.csv"
        if test -f "$folder/output0.bin"; then sha256sum "$folder"/output*.bin; fi
        continue
    fi
    for d in "$folder"/task*; do
        "$bins/ftlpu_icu_program_export" "$d/actual.runtime.ftlpu" "$d/icu" \
           --pre-execution-dir "$d/actual.pre_execution" --compute-imem-segments > "$d/export.log" 2>&1
    done
    if test -f "$folder/output0.bin"; then sha256sum "$folder"/output*.bin; fi
    sha256sum "$folder"/runtime.pipeline.csv
done
# A missing directory entry on a shared filesystem could otherwise silently
# drop an input image during export. Verify every host upload by its address
# in the load sequence. No intermediate activation is downloaded here.
if [[ $FTLPU_PACKAGE_TRACE == full ]]; then
    python3 - "$result" <<'PY'
import csv, json, sys
from pathlib import Path

plan = json.loads(Path("launch.json").read_bytes())
if plan.get("transport") == "sram":
    for p in plan["parts"]:
        folder = Path(sys.argv[1]) / p["name"]
        with (folder / "runtime.pipeline.csv").open(newline="") as f:
            count = sum(row["resource"] == "C2C.HostInput" for row in csv.DictReader(f))
        task = folder / "task0"
        for i in range(count):
            name = f"pre_execution_{i}"
            image = task / "actual.pre_execution" / (name + ".ftlpu")
            if not image.is_file() or not any(
                    (task / "icu" / f"c2c_dma_{side}.icu.csv.{name}.imem.bin").is_file()
                    for side in ("E", "W")):
                raise RuntimeError(f"missing upload image {image}")
        if (task / "actual.pre_execution" / f"pre_execution_{count}.ftlpu").exists():
            raise RuntimeError(f"unexpected extra uploads in {folder}")
PY
fi
grep -E 'completed task|epochs=' "$result"/run.log

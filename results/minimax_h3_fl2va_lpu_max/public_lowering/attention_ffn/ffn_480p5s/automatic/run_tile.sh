#!/usr/bin/env bash
# Execute an already compiled tile. Only relocate paths in its input list.
set -euo pipefail
build=$(realpath "$1")
model_dir=$(realpath "$2")
inputs=$(realpath "$3")
dest=$4
test -f "$model_dir/model.ftlpum"
test -f "$inputs"
mkdir "$dest"
cd "$dest"
while IFS= read -r line || [[ -n "$line" ]]; do
    line=$(printf '%s' "$line" | tr -d '\r' | tr '\\' '/')
    name=$(basename "$line")
    [[ "$name" =~ ^input[0-9]+\.bin$ ]] || exit 2
    from=$(basename "$(dirname "$line")")
    if [[ "$from" == "$(basename "$(dirname "$inputs")")" ]]; then
        path="$(dirname "$inputs")/$name"
    elif [[ "$from" == "$(basename "$model_dir")" ]]; then
        path="$model_dir/$name"
    else
        echo "unexpected binding $line" >&2
        exit 2
    fi
    test -f "$path"
    echo "$path"
done < "$inputs" > inputs.txt
export FTLPU_SESSION_PROGRESS=1 FTLPU_FILE_RUNNER_SXM_ARCHITECTURE=fifo FTLPU_WEIGHT_DDR_LAYOUT=AUTO
runner="$build/runtime/resident_stage_pair_runner"
exporter="$build/runtime/ftlpu_icu_program_export"
sha256sum "$runner" "$exporter" "$model_dir/model.ftlpum" "$model_dir/task0.ftlpu" > program.sha256
while read -r p; do sha256sum "$p"; done < inputs.txt > inputs.sha256
"$runner" --package "$model_dir/model.ftlpum" "$PWD/inputs.txt" "$PWD" > run.log 2>&1
"$exporter" "$PWD/task0/actual.runtime.ftlpu" "$PWD/icu" --pre-execution-dir "$PWD/task0/actual.pre_execution" --compute-imem-segments > export.log 2>&1
sha256sum output0.bin > output.sha256

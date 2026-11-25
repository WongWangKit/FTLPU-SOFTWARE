"""Run the encoder DS-127X Global KV prefill and three real state handoffs."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build-dir", "target-config", "weights", "output-dir"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--verify-existing",action="store_true",help="Recheck all four saved device runs and their actual file handoffs")
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    output=args.output_dir.resolve()
    output.mkdir(parents=True,exist_ok=True)
    previous=None
    target_hash=hashlib.sha256(args.target_config.read_bytes()).hexdigest()
    weights_hash=hashlib.sha256((args.weights/"provenance.json").read_bytes()).hexdigest()
    stages=[]
    record={"scope":"L2 compressor and BF16 global KV across the 127-token boundary",
            "status":"running","stages":stages}
    for position in (0,127,128,129):
        folder=output/f"pos{position}"
        command=[sys.executable,str(root/"compiler/tests/deepseek_v41_global_kv_test.py"),
                 "--build-dir",args.build_dir,"--target-config",args.target_config,
                 "--weights",args.weights,"--output-dir",folder,"--capacity","65",
                 "--tokens","1" if position else "127","--start-pos",str(position)]
        if previous is not None:
            command+=["--previous",previous]
        try:
            if not args.verify_existing:
                subprocess.run(command,check=True)
            summary=json.loads((folder/"summary.json").read_text())
            assert summary["status"]=="passed" and summary["real_full_shape"]
            assert summary["layer"]==2 and summary["capacity"]==65 and summary["start_pos"]==position
            assert summary["signatures"]["target"]==target_hash and summary["weights_sha256"]==weights_hash
            assert summary["valid_cache_rows"] == ((position+1)//2 if position else 63)
            assert summary["cache_preservation"]["bit_mismatches"]==0
            if previous is not None:
                assert Path(summary["previous"]).resolve()==previous
                cache=np.load(previous/"actual.cache.npy",allow_pickle=False)
                np.testing.assert_array_equal(np.fromfile(folder/"prior_cache.bin","<u2"),
                                              (cache.ravel().view("<u4")>>16).astype("<u2"))
                if position%2:
                    for role in ("kv","score"):
                        source=np.load(previous/f"actual.next_{role}.npy",allow_pickle=False)
                        np.testing.assert_array_equal(np.fromfile(folder/f"pending_{role}.bin","<u4"),
                                                      source.ravel().view("<u4"))
            subprocess.run([sys.executable,root/"tools/lpu32_trace_utilization.py",folder],check=True)
            stages.append({"position":position,"valid_rows":summary["valid_cache_rows"],
                           "updated_rows":summary["update_rows"],"pending":summary["pending_valid"],
                           "cache_bits_preserved":True,"utilization":json.loads((folder/"fu_utilization.json").read_text()),
                           "pipeline":str(folder/"runtime.pipeline.csv"),"icu":str(folder/"runtime_icu_programs")})
            previous=folder
        except Exception:
            record.update(status="failed",failed_position=position)
            raise
        finally:
            if not args.verify_existing or record["status"]=="failed":
                (output/"handoff.json").write_text(json.dumps(record,indent=2))
    record["status"]="passed"
    total=sum(s["utilization"]["period_cycles"] for s in stages)
    record["period_cycles"]=total
    for unit in ("mxm","vxm"):
        record[unit]=sum(s["utilization"][unit]*s["utilization"]["period_cycles"] for s in stages)/total
    compute=[s["utilization"]["compute_window"] for s in stages]
    cycles=sum(c["cycles"] for c in compute)
    record["compute_window"]={"cycles":cycles, **{unit:sum(c[unit]*c["cycles"] for c in compute)/cycles
                                                  for unit in ("mxm","vxm")}}
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=output,delete=False) as stream:
        json.dump(record,stream,indent=2)
    Path(stream.name).replace(output/"handoff.json")


if __name__=="__main__":
    main()

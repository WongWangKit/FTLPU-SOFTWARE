"""Native arithmetic oracle for Q stripes. All K panels feed one normalization."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
import ml_dtypes

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from native_attention_reference import native_context
from frontend_stage_replay_test import digest


def verify(root, config):
    lanes=config["topology"]["lanes_per_tile"]
    word=lanes*config["topology"]["tiles_per_slice"]*config["mem"]["bytes_per_lane"]
    val=root/"bundle"/"validation"
    q,k,v=[np.load(val/f"input_{i}.npy").view("<u2") for i in range(3)]
    def widen(a):
        return (a[0].astype(np.uint32)<<16).view(np.float32)
    result=native_context(widen(q),widen(k),widen(v),word,lanes)
    data=torch.from_numpy(result).bfloat16().view(torch.uint16).numpy()
    ref=np.load(val/"reference_0.npy").view("<u2").reshape(data.shape)
    path=root/"native.bf16"
    data.tofile(path)
    evidence=dict(queries=q.shape[1],keys=k.shape[1],elements=data.size,sha256=digest(path),
                  word=word,lanes=lanes,framework_differences=int(np.count_nonzero(data!=ref)))
    print(root,evidence)
    (root/"reference.json").write_text(json.dumps(evidence,indent=2))


if __name__=="__main__":
    for root in sys.argv[2:]:
        verify(Path(root),json.loads(Path(sys.argv[1]).read_bytes()))

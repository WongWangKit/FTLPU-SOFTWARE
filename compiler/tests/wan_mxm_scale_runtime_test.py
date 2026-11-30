"""MAX W8 ingress regression: two K tiles and two output groups per side."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from wan_pre_ffn_test import Graph, hardware_linear
from wan_qkv_runtime_test import ROOT, bf16_bits, execute_graph
from wan_weight_quantization import quantize


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--build",type=Path,default=ROOT/"build-max")
    args = parser.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(37)
    tile=320
    x=torch.from_numpy(rng.standard_normal((4,2*tile),dtype=np.float32))
    w=rng.standard_normal((4*tile,2*tile),dtype=np.float32)
    for n in range(4):
        for k in range(2):
            w[n*tile:(n+1)*tile,k*tile:(k+1)*tile] *= 2.**(2*n+k-4)
    params=(*quantize(w,tile),np.zeros(w.shape[0],dtype=np.float32))
    g=Graph(out)
    g.save([g.linear("test",g.constant("x",bf16_bits(x.numpy()),"bf16"),params)])
    execute_graph(args.build,ROOT.parent/"FTLPU-CMODEL/config/ftlpu-max.json",out,"MAX four MXM scale ingress")
    expected=bf16_bits(hardware_linear(x,params,tile,x.shape[-1]).numpy())
    np.testing.assert_array_equal(np.fromfile(out/"actual.0.bin","<u2").reshape(expected.shape),expected)
    with (out/"runtime.pipeline.csv").open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    def issue_cycles(resource):
        cycles=set()
        for r in rows:
            if r["resource"]!=resource:
                continue
            duration=int(r["end"])-int(r["start"])
            for j in range(int(r["outer_count"])):
                for i in range(int(r["inner_count"])):
                    if i==j==0 and int(r["skip_first"]):
                        continue
                    start=int(r["start"])+i*int(r["inner_interval"])+j*int(r["outer_interval"])
                    cycles.update(range(start,start+duration))
        return cycles

    loads,computes=[],[]
    for unit in ("E0","E1","W0","W1"):
        assert any(r["resource"]==f"MXM.{unit}.Dequant" and "load_scale" in r["detail"] for r in rows)
        loads.append(issue_cycles(f"MXM.{unit}.Load"))
        computes.append(issue_cycles(f"MXM.{unit}.Compute"))
    assert len(set.intersection(*loads))>=tile, "weight columns serialized between local MXMs"
    assert set.intersection(*computes), "missing concurrent four-MXM launch"

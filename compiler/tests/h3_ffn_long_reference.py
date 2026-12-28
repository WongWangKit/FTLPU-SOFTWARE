"""Independent H3 native-order CPU reference for a supplied BF16 token matrix."""
import argparse
import ctypes
import json
from pathlib import Path
import numpy as np
import torch
from frontend_h3_ffn_test import checkpoint, digest
from safetensors import safe_open
from block_weight_quantization import quantize, dequantized_nk
from native_vector_reference import native_exp, native_reciprocal
from wan_qkv_numeric_report import ordered_projection
from h3_ffn_reference_dot_test import project as integer_project, samples, units


def require(test, msg):
    if not test:
        raise ValueError(msg)


def bf16(x):
    return torch.from_numpy(x).bfloat16().view(torch.int16).numpy().view("<u2")


def widen(x):
    return (x.astype("<u4") << 16).view("<f4")


class Dot:
    def __init__(self, library):
        self.dll = ctypes.CDLL(str(library.resolve()))
        self.dot = self.dll.native_reference
        self.dot.argtypes = [np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS")]*3 + [ctypes.c_int]*4
        self.dot.restype = ctypes.c_int
        _, x, w, page, expected = next(samples())
        probe = np.empty((len(x), w.shape[1]), np.float32)
        rc = self.dot(widen(x), widen(w), probe, *x.shape, w.shape[1], page)
        require(rc == 0 and all(probe.view("u4")[idx] == bits for idx, bits in expected.items()),
                "reference library fails common-exponent dot rounding")

    def project(self, x, weights, page):
        m, k = x.shape
        n = weights.shape[1]
        require(weights.shape[0] == k, "dot shape")
        y = np.empty((m,n), np.float32)
        rc = self.dot(x, weights, y, m,k,n,page or ((k+319)//320)*320)
        require(rc == 0 and np.isfinite(y).all(), "CPU reference geometry or overflow")
        # Check the first and last four rows and both edge columns of every stripe.
        sel = [0,1,2,3,m-4,m-3,m-2,m-1]
        ref = ordered_projection(x[sel], weights[:,[0,-1]],320,page,native_lanes=16)
        actual = y[sel][:,[0,-1]].view("u4")
        # The FP64 spot check can lose tiny terms at a rounding midpoint.
        # Resolve every such disagreement independently in integer units.
        for r, c in zip(*np.where(actual != ref.view("u4"))):
            def decode(v):
                return [units(int(bits) >> 16, 7) for bits in v.view("u4")]
            expect = integer_project(decode(x[sel[r]]), decode(weights[:,[0,-1][c]]),
                                     page or ((k+319)//320)*320)
            require(int(actual[r,c]) == expect, "native dot order")
        return bf16(y)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("weights","input","library","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    a=cli.parse_args()
    torch.set_num_threads(1)
    dot=Dot(a.library)
    cfg,src,ck=checkpoint(a.weights)
    n=cfg["hidden_size"]
    h=cfg["ffn_dim"]
    x=np.fromfile(a.input,"<u2").reshape(-1,n)
    live=len(x)
    x=widen(np.pad(x,((0,-live%4),(0,0))))
    require(live and np.isfinite(x).all(), "non-finite or empty input")
    report=dict(revision=src["revision"], checkpoint=src["subset_sha256"],
                input=digest(a.input), rows=live, columns=n, real_device=False)
    prefix="transformer_blocks.0.ff."
    with safe_open(str(ck), framework="pt") as archive:
        first=archive.get_tensor(prefix+"net.0.proj.weight")
        down=archive.get_tensor(prefix+"net.2.weight")
        def block(t):
            codes,scales=quantize(t.float().numpy(),320)
            return dequantized_nk(codes,scales,320).T.contiguous().numpy()
        def progress(phase,i):
            print(phase, i, flush=True)
        y=np.empty((len(x),h),"<u2")
        for c in range(0,h,320):
            end=min(c+320,h)
            up=dot.project(x, block(first[c:end]), None)
            gate=dot.project(x, block(first[h+c:h+end]), None)
            for r in range(0,len(x),320):
                g=widen(gate[r:r+320])
                s=bf16(g*native_reciprocal(np.float32(1)+native_exp(-g))+np.float32(0))
                y[r:r+320,c:end]=bf16(widen(up[r:r+320])*widen(s))
            progress("W1", c)
        del x
        z=np.empty((len(y),n),"<u2")
        for c in range(0,n,320):
            weight=block(down[c:c+320])
            for r in range(0,len(y),2048):
                z[r:r+2048,c:c+320]=dot.project(widen(y[r:r+2048]), weight, 3840)
            progress("W2", c)
    z[:live].tofile(a.output)
    report.update(output=digest(a.output), compared_edge_fp32=True,
                  dot="bf16_common_exponent_bit58_rne")
    a.output.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(report,flush=True)


if __name__ == "__main__":
    main()

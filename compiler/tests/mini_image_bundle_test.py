"""Regression for tiled MINI convolution, mirrored FP32 ports and VXM latency."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

try:
    import numpy as np
except ImportError:
    sys.exit(77)

compiler, target, runner, dispatcher = sys.argv[1:]
source = """module {
  func.func @main(%x: tensor<1x1x3x5xf32>) -> tensor<1x1x3x5xf32> {
    %w = stablehlo.constant dense<2.500000e-01> : tensor<1x1x3x3xf32>
    %c = stablehlo.convolution(%x, %w) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {pad = [[1, 1], [1, 1]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x1x3x5xf32>, tensor<1x1x3x3xf32>) -> tensor<1x1x3x5xf32>
    %s = stablehlo.constant dense<5.000000e-01> : tensor<1x1x3x5xf32>
    %m = stablehlo.multiply %c, %s : tensor<1x1x3x5xf32>
    %a = stablehlo.maximum %c, %m : tensor<1x1x3x5xf32>
    %o = stablehlo.add %a, %x : tensor<1x1x3x5xf32>
    return %o : tensor<1x1x3x5xf32>
  }
}"""

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    module, bundle = root / "test.mlir", root / "bundle"
    module.write_text(source)
    subprocess.run(
        [
            compiler,
            "--input-stage",
            "stablehlo",
            "--mini-image-bundle",
            "--input",
            module,
            "--target-config",
            target,
            "--output",
            bundle,
        ],
        check=True,
    )
    x = np.arange(-7, 8, dtype="f4").reshape(1, 1, 3, 5)
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    conv = (
        np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(2, 3)).sum(
            axis=(-1, -2)
        )
        * 0.25
    )
    inp, out = root / "x.npy", root / "out.npy"
    np.save(inp, x)
    subprocess.run(
        [
            sys.executable,
            dispatcher,
            "--bundle",
            bundle,
            "--inputs",
            inp,
            "--runner",
            runner,
            "--output",
            out,
        ],
        check=True,
    )
    np.testing.assert_array_equal(np.load(out), np.maximum(conv, conv * 0.5) + x)

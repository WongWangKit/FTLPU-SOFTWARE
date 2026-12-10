# SelfSVD stride-4 on LPU-MINI

Run these commands from FTLPU-SOFTWARE with FTLPU-CMODEL checked out beside it.
The compiler uses the LLVM/MLIR and StableHLO revisions pinned by the submodules.

```sh
git submodule update --init --depth 1 third_party/llvm-project third_party/stablehlo
cmake -S third_party/llvm-project/llvm -B build-mlir -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_PROJECTS=mlir -DLLVM_TARGETS_TO_BUILD=Native \
  -DLLVM_ENABLE_RTTI=ON -DLLVM_ENABLE_EH=ON -DLLVM_INCLUDE_TESTS=OFF
cmake --build build-mlir --target mlir-tblgen MLIRParser MLIRPass MLIRTransforms \
  MLIRQuantDialect MLIRShapeDialect MLIRFuncDialect MLIRSparseTensorDialect MLIRTensorDialect
cmake -S . -B build-mini -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFTLPU_HARDWARE_CONFIG="$PWD/../FTLPU-CMODEL/config/ftlpu-lpu-mini.json"
cmake --build build-mini --target ftlpu_compile ftlpu_image_tile_runner compiled_stage_file_runner
```

Extract weights with a PyTorch version supporting `weights_only=True`. Run
inference using the SelfSVD training environment with MMCV and the upstream
package's `pretrained_dirs/pwcnet-network-default.pth` import dependency.

```sh
example=compiler/examples/selfsvd_mini
model=../SelfSVD_train_stride4
trial=build-selfsvd-trial
frames=../datasets/megaclear_endoscopic_720p/test/0006
python "$example/prepare_weights.py" \
  "$model/work_dirs/megaclear_endoscopic_720p/iter_20000.pth" "$trial/iter_20000.npz"
conda run -n selfsvd-train python "$example/run.py" \
  --selfsvd "$model" --weights "$trial/iter_20000.npz" \
  --frame "$frames/0181.png" "$frames/0182.png" --reference "$frames/0180.png" \
  --height 32 --width 48 --compiler build-mini/compiler/ftlpu-compile \
  --runner build-mini/runtime/compiled_stage_file_runner \
  --target ../FTLPU-CMODEL/config/ftlpu-lpu-mini.json --output "$trial/mini-2frames-32x48"
```

The generator receives centered RGB crops and a common reference frame.
The MXM multiplies BF16 activations and weights with FP32 accumulation. PyTorch
handles im2col, bias, activations, concatenation, temporal state, residuals and
pixel shuffle. Each CModel convolution is checked against the same BF16-rounded
operands on the host. The output directory contains the generated Command MLIR,
executables, raw tensors, PNGs and a numerical comparison against an independent
PyTorch FP32 forward pass. PSNR uses a unit image range. Reported cycles sum
the per-tile runner windows and exclude host work.

## Complete 1280×720 restoration graph from StableHLO

Use the same weights and shell variables as above. The exporter checks native
resolution, saves both inputs and the PyTorch FP32 reference, and traces the
restored RGB output for one time step. ONNX is the interchange format between
the pinned training environment and the static StableHLO importer.

```sh
out="$trial/full-720p"
conda run -n selfsvd-train python "$example/export_720p.py" \
  --selfsvd "$model" --weights "$trial/iter_20000.npz" --frame "$frames/0181.png" \
  --reference "$frames/0180.png" --out "$out"
conda run -n selfsvd-train python "$example/onnx_to_stablehlo.py" "$out/model.onnx" "$out/model.mlir"
build-mini/compiler/ftlpu-compile --input-stage stablehlo --mini-image-bundle \
  --target-config ../FTLPU-CMODEL/config/ftlpu-lpu-mini.json \
  --input "$out/model.mlir" --output "$out/bundle"
python runtime/tools/run_image_bundle.py --bundle "$out/bundle" \
  --inputs "$out/frame.npy" "$out/reference.npy" --runner build-mini/runtime/ftlpu_image_tile_runner \
  --jobs 8 --output "$out/mini.npy" --compare "$out/pytorch.npy"
```

Use a fresh bundle output directory per compile. It contains the trained
constants, the static dispatch schedule and the reusable ICU binaries. The
compiler tiles convolution over output positions and 8×8 MXM blocks, splits
elementwise work into VXM tiles, and lowers layout operators to external-memory
views or copies. The dispatcher stages byte planes, gathers convolution halos,
rounds MXM operands to BF16, and rearranges data for PixelShuffle. Both MXM and
VXM arithmetic run in the CModel. Parallel workers simulate independent tiles
of the same MINI configuration. Host transfers and DDR timing are outside this
execution model.

# Current ICU Macro ISA

See [the detailed Chinese specification](icu_macro_isa.zh-CN.md).

## Execution formats

LPU32 uses 32-bit [NMX2 storage words](../../docs/lpu32_mxm_2d.zh-CN.md)
for five MXM streams with 40 contexts per stream. One-dimensional runs take
2–5 words. Two-dimensional runs take 4–8 words and can reset or advance
the accumulator base or alternate the Load and Compute buffers across tiles.
MEM uses packed Macro streams. The SXM transpose path depends on the target.
All VXM images use NVX3. Recompile NVX1 and NVX2 packages. Synchronization and C2C transport controls retain their semantics.

Repeat2D, FU-specific 2-D/3-D packets (including short forms), WRITE_READ_2D,
STREAM_ND, MEM slice programs, SXM tile programs and SXM/VXM RUN_2D/RUN_3D are
removed. Recompile old artifacts. There is no legacy-packet conversion executor.
Scalar/Repeat1D helpers used by low-level tests are not a compiler deployment mode.

## Direct lowering

Compiler affine domains are mathematical schedule representations, not hardware
instructions. MacroCommandMaterializer directly lowers them to command.macro,
flattening compatible axes and splitting remaining dimensions chronologically.
Blocked addresses, alternating buffers and terminal accumulator behavior are
resolved before packing; FU streams are not expanded and reverse-compressed.

Macro has its own inner/outer timing and operand induction fields, compact and
extended descriptors, delta dictionaries and runs. Those compression fields are
not separate hardware RUN_2D/READ_3D instructions. Address relocation precedes
physical packing. Count semantic templates, physical iMEM words and emitted FU
issues separately. The default is raw-macro; macro is an alias. none, control and
the old mem-slice-program option are rejected.

## SXM and scheduling limits

After relocation, MEM folds adjacent affine records when the resulting
image is smaller. Runtime expert bindings retain their record indices.
Diagonal operations and delay3 have a compact 16-bit template header.

On the MEM-buffered target, a native 96-bit SXM word can encode an entire
timed loop over LocalTranspose or VectorRotate. A rotation can advance by
a constant step modulo the encoded width and resets on each outer iteration.
The FIFO transpose Macro path retains its bounded decoder.

NVX3 local streams can store repeated 12-word configurations once per image. A call
specifies its start, template index and repetition count, plus a period
for repeated acceptances. Each acceptance keeps the original resident
boundaries. These formats require the matching CModel decoder.
See [LPU32 image measurements](../../docs/lpu32_icu_compression.zh-CN.md).

Only one Macro executes per ICU queue. A later Macro's first issue must follow
the previous Macro's final issue. Buffered lookahead contexts cannot interleave
execution. Compilation, packing and CModel validate this rule. Common barriers
coordinate packed compute queues with MEM synchronized DDR/C2C transfers.

## Verification

Tests cover packed replay, exact FU issue timing/payloads, SXM geometry, forbidden
interleaving, relocation, synchronization, capacity and numerical transpose/RoPE.
direct_raw_macro_cli_test exercises default/explicit CLI paths and a numerical FFN.
Export actual runtime pipeline and relocated per-ICU programs for model checks.
The DeepSeek seq32 SWA regression covers the attention frontend and SWA core only,
not mHC, output projection, FFN or a complete decoder/model.

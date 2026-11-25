# Layer 2 Global KV generation

## Scope and precision

This independent test connects the existing layer-2 ratio-two Compressor
to compressed-position RoPE and an explicit Global KV cache update. Full
geometry is batch 1, X[32,5120], checkpoint BF16 Wkv/Wgate[512,5120],
RMSNorm gamma[512], latent[16,512], and BF16 cache[32,512]. The checkpoint
revision is `1bae0e1088993b9b82de08f59de5be5a34e42170`.

On 2026-11-17 the user approved **BF16 Global KV without official FP4 QDQ**,
with the difference measured separately. Compressor projection operands
are BF16, accumulation/pooling/pending state are FP32; the existing official
pre-RMSNorm boundary, latent and RoPE outputs use BF16 RNE. The 448-channel
non-RoPE prefix must be bitwise unchanged by RoPE. No CModel hardware
contract or model-level operator is added.

The official reference quantizes post-RoPE Global KV with group16 E2M1
values and E4M3FN scales, then dequantizes back into its BF16 tensor. Our
comparison applies that QDQ to the same device-produced Global KV. It
isolates this precision decision; it is not an end-to-end attention or
model-quality measurement. The reference includes the nonzero minimum
scale, nearest-even E4M3/E2M1 conversion and clipping at FP4 magnitude six.

## Dataflow and compiler reuse

1. Common native BF16 MXM projection computes the Compressor value and
   gate branches, preserving FP32 accumulated values.
2. Common VXM operations implement stable two-token softmax pooling,
   followed by shared planar RMSNorm, producing the pre-RoPE latent.
3. Common adjacent-pair RoPE rotates the last 64 of 512 channels, using
   theta=160000 and YaRN (factor16, original length65536, beta_fast32,
   beta_slow1). Compressed row j takes absolute position 2*j. If the
   producer owns a complete mirrored planar tile, its unused physical
   rows are reused directly for native RoPE and discarded afterwards;
   live rows do not require an extra padded-tile copy. This optimization
   checks producer identity, capacity and layout, not model names or data.
4. Generic `ftlpu.kernel.update_rows` replaces the corresponding static row
   interval of the explicit cache tensor. Its verifier checks shapes,
   BF16/FP32 dtypes, channel widths divisible by 32, and bounds. C++
   composes producer views; storage, SXM/MEM
   transports and output bindings remain compiler-owned.

`update_rows` is a functional tensor update, not a claim of physical
in-place aliasing. The cache output can use direct C2C pieces from the
producer locations, so an on-chip archive copy is not required just to
validate the cache. The Indexer still consumes the original pre-RoPE
latent; this graph does not overwrite that value.

## State and cache validation

The current ABI is explicit inputs/outputs. Each invocation runs its real
raw-macro program through ModelSession and C2C. A continuation consumes the
previous invocation's actual cache and pending-state output bytes, never
host-recomputed state. This is **not yet ModelSession internal persistent
state paging**, cross-layer reuse, or dynamic indexed sparse-attention
gather. Cache I/O is visible as HostInput/HostOutput in the trace.

The cache has a separate logical valid-row count. Fresh prefill starts at
zero valid rows. Unused capacity is initialized with nonzero guards to
detect unintended writes; those rows must not be consumed by attention.
The cache update preserves every row outside the update interval exactly.

The main sequence is:

- Fresh seq32: generate 16 Global KV rows at positions 0,2,...,30.
- Token at absolute position32: keep all cache rows unchanged and retain
  the new FP32 pending value/gate; no compression group is complete.
- Token at absolute position33: combine that actual pending state with
  the new token, append cache row16 using RoPE position32, and preserve
  rows0..15 and unused rows17..31 bitwise.

The complete live cache is also compared with an independent unsplit CPU
reference over the same entire input history. Smaller D=64 tests retain
the full 512-channel Global KV width and use slices of the real weights.

## Reproduction

Build `ftlpu_compile`, `compiled_stage_file_runner` and
`ftlpu_icu_program_export`, then run from `FTLPU-SOFTWARE`:

```powershell
$env:PYTHONPATH='compiler/tools'
$common=@('--build-dir','build-ftlpu-vs2026-direct',
  '--target-config','results/deepseek_v41_flash_layer2_compressor_prefill/target_config.json',
  '--weights','results/deepseek_v41_flash_layer2_compressor_prefill/weights')
$case='results/deepseek_v41_flash_layer2_global_kv_prefill'
python compiler/tests/deepseek_v41_global_kv_test.py @common --output-dir $case
python compiler/tests/deepseek_v41_global_kv_test.py @common `
  --output-dir "$case/token32" --tokens 1 --start-pos 32 --previous $case
python compiler/tests/deepseek_v41_global_kv_test.py @common `
  --output-dir "$case/token33" --tokens 1 --start-pos 33 --previous "$case/token32"
```

Fixed acceptance limits: FP32 projection relative L2 <1e-5, pooling <0.3%,
latent/Global KV/live cache <1% and cosine >0.9999, local RoPE <0.1%,
bit-exact untouched prefix/cache rows, bit-exact cache-to-producer values,
and zero host model operations. No tolerance is relaxed after execution.

Per-case `summary.json` records actual status and metrics, executable and
configuration hashes, timing, and the command used. `runtime.pipeline.csv`
and `runtime_icu_programs/` contain actual execution, including ingress.
Cold computation completion, scheduled execution and external waits are
reported separately. This generic runner combines cache/pending-state
output and diagnostic downloads in one trace interval; the report labels
that interval as combined readback rather than assigning invented
per-output times. These are instrumented functional-cache tests.
This first connected test establishes a baseline rather than a speedup
comparison with a previous equivalent Global KV implementation.

## Verified results (2026-11-17)

All six cases passed: full seq32, full-width token32 pending-only,
full-width token33 append, D64 seq3, its one-token continuation, and a
full-replacement cache case. Negative/out-of-bounds row offsets and
unaligned channel widths are rejected. The acceptance audit also compares
raw float bit patterns, including signed zero, for preserved data and
cross-invocation handoffs.

| Check | Result |
| --- | ---: |
| Fresh seq32 Global KV relative L2 | 0.190870% |
| Fresh seq32 Global KV cosine | 0.999998183 |
| Local RoPE vs reference on actual latent | Bitwise equal |
| Non-RoPE 448-channel prefix | Bitwise unchanged |
| Token32 cache (no completed group) | All 32 rows bitwise unchanged |
| Token33 append | New row16 equals producer; other 31 rows bitwise unchanged |
| Complete 17-row cache vs unsplit 34-token reference | L2 0.190247%, cosine 0.999998193 |
| Seq32 BF16 vs official FP4 QDQ on identical Global KV | L2 9.502695%, cosine 0.995490742 |

The last row isolates a cache precision difference, not model quality.
Compressor and cache updates perform zero host model operations. Every
case has zero native output archive copies.

At 500 MHz and 51.2 GB/s peak DDR (90% scheduling efficiency), the full
seq32 test has:

| Actual interval | Cycles | Time |
| --- | ---: | ---: |
| Initial C2C input/constant ingress | 997,821 | 1.995642 ms |
| Device invocation | 109,036 | 0.218072 ms |
| Runtime weight-page waits | 0 | 0 ms |
| Cold computation completion | 1,106,857 | 2.213714 ms |
| Cache/pending-state and diagnostic readback, combined | 38,939 | 0.077878 ms |
| Complete instrumented run | 1,145,796 | 2.291592 ms |

Initial operand replication/preload dominates this baseline; zero runtime
page waits does not mean external memory is hidden. Initial instruction
image DMA is not timed by this configuration.

The same-input comparison for producer-tile reuse is recorded in
`comparison.json` and `before_padding_reuse.summary.json`. All output
arrays have identical SHA256 hashes before and after the change:

| Measure | Before | After |
| --- | ---: | ---: |
| Linker MEM transport vectors | 5,120 | 4,096 |
| Graph nodes | 160 | 159 |
| Device invocation cycles | 110,236 | 109,036 |
| Cold computation completion cycles | 1,108,057 | 1,106,857 |
| Combined output readback cycles | 33,367 | 38,939 |
| Complete instrumented run cycles | 1,141,424 | 1,145,796 |

Removing the padded copy saves 1,200 device cycles and 1,024 transport
vectors, but the combined output readback grows by 5,572 cycles. The
instrumented total therefore grows by 4,372 cycles (0.008744 ms); **this
is not an end-to-end speedup claim**. The current trace does not split
cache-only from diagnostic downloads, so optimizing production cache
persistence and measuring it separately remain necessary.

The actual Pipeline Viewer parser passed on all three full-width traces:

- [Seq32 Global KV](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer2_global_kv_prefill/runtime.pipeline.csv&v=global_kv_bf16_20261117)
- [Token32 pending-only](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer2_global_kv_prefill/token32/runtime.pipeline.csv&v=global_kv_pending_20261117)
- [Token33 append](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer2_global_kv_prefill/token33/runtime.pipeline.csv&v=global_kv_append_20261117)

Each directory contains `runtime_icu_programs/index.csv` and the actual
per-ICU instruction CSVs/binaries, including pre-execution C2C programs.
To reproduce the artifact/bitwise audit after the runs and Viewer parser
checks:

```powershell
$env:PYTHONPATH='compiler/tools;compiler/tests'
python compiler/tests/deepseek_v41_global_kv_acceptance.py `
  results/deepseek_v41_flash_layer2_global_kv_prefill
```

`acceptance.json` contains the combined result. The baseline comparison
requires retaining the included pre-optimization hashes; new fresh
checkouts can reproduce functional/numerical tests independently of that
historical comparison. Connecting this BF16 cache to Indexer-selected
dynamic gather and sparse attention is the next integration step.

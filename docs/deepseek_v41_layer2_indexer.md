# Layer 2 Indexer and position TopK

## Scope and inputs

The independent Indexer test uses the pinned
`deepseek-ai/DeepSeek-V4.1-Flash-1017` revision
`1bae0e1088993b9b82de08f59de5be5a34e42170` and real layer-2 weights.
Its inputs are the BF16 X[32,5120] fixture from the Compressor test and
that test's actual device-produced pre-RoPE latent[16,512]. The shared
query-input projection and RMSNorm are included so QR[32,1280] is also
produced on the device, rather than supplied by a host model computation.

This is not compressed attention or a complete layer. It does not yet
exercise persistent index-cache append, cross-layer reuse, integer dynamic
gather, or long-prompt end-to-end accuracy. Compressor and Indexer are
separate invocations in these tests, joined by a checked output fixture.

## Computation and common lowering

1. Shared Q input: `QR = RMSNorm(X Wqa)`, shape [32,1280].
2. Indexer query: `Q = reshape(QR Wqb)`, shape [32,32,128], then RoPE on
   the last 64 channels. Query positions are 0..31.
3. Index key: `K = RMSNorm(latent Wk)`, shape [16,128], then RoPE on the
   last 64 channels. Key positions are 0,2,..,30, the first token of each
   completed compression group.
4. Head coefficients: `weights = BF16((X Wweights) / sqrt(32*128))`.
5. `dot[t,h,c] = BF16(sum_d Q[t,h,d]*K[c,d])`.
6. `scores[t,c] = BF16(sum_h BF16(relu(dot[t,h,c])*weights[t,h]))`.
7. Query t sees compressed positions `c < floor((t+1)/2)`. Select up to
   512 positions, sort them by position, add the window-KV offset, and
   output -1 for unreachable entries. For fresh seq32 prefill the offset
   is 32 (the length of the current window-KV tensor), not the decode ring
   capacity 128.

Both Q and K use the compressed-attention rotary configuration:
theta=160000, YaRN factor=16, original length=65536, beta_fast=32,
beta_slow=1. It applies even in a short test; using the layer-0 pure-SWA
theta=10000 would test a different model.

FP8 projections reuse `lowerProjection`. BF16 projections enter that same
dispatcher with `mxm_precision="bf16"` and reuse the existing native BF16
batch-matmul implementation. RMSNorm and adjacent-pair RoPE reuse the
existing implementations. The shared RoPE path now accepts a position
stride, partial token tiles and YaRN frequency parameters. The original
unscaled aligned RoPE arithmetic is preserved.

`indexer_scores` introduces only side-attention semantics. QK products use
MXM, and generic VXM arithmetic implements ReLU, head weighting and head
reduction. Planar memory, addressing, padding and schedules are planned
in C++. Python only imports weights, defines the logical graph and computes
independent reference outputs. CModel has no Indexer/TopK model operation.

## Precision policy

The user confirmed on 2026-11-17 that Indexer Q/K remain BF16, with the
effect of official FP4 Q/K reported separately. Wqa and Wqb retain official
E4M3FN bytes plus E8M0 K32/N32 scales, dequantized to BF16 in MXM; inputs
are BF16. Wk, Wweights and normalization weights are checkpoint BF16.
Dot products accumulate in FP32. The dot, weighted product and final
score boundaries round to BF16 as in the source equations; head sums
accumulate in FP32.

The comparison oracle applies official E2M1 group32 QDQ with E8M0 scales
to the **same device-produced pre-quantization Q/K**, then recomputes
scores. It isolates this FP4 choice, not all differences from official
FP8-activation inference. It reports score error and ranking changes among
visible candidates. At C=16,K=512 the selected set is necessarily unchanged;
that alone says nothing about long-context TopK recall.

## TopK mapping and current limits

`position_topk` uses a static bitonic compare/exchange network over position
rows; 32 lanes hold independent queries. VXM max/negate supplies min/max.
An exact positive predicate is synthesized from subtract, max and two
clamped multiplications by 2^126. The smallest positive FP32 difference
2^-149 becomes 2^-23 after the first stage, then saturates to one after
the second. No approximate reciprocal, threshold epsilon, new opcode or
host sorting is used for device results. Index exchange uses exact integer
values represented as FP32. A second network sorts the selected positions.

The domain is T=1..32, C/K=1..1024. Inputs must be finite and greater than
-FLT_MAX, which is reserved for unreachable entries. Indices and offsets
must remain in the exact FP32 integer range. These are **numeric FP32
indices**, not yet an INT32 MEM-gather address ABI. Connecting them to
dynamic sparse attention is separate work.

Tied cutoff scores may choose either tied position, as the model's topk
does not specify stable tie ordering. Acceptance checks every strict
winner, cutoff score, uniqueness, causal validity, output position order
and -1 padding. It does not require matching one arbitrary CPU tie choice.

When C<=K, selection depends only on geometry and causality and is emitted
as a compiler constant. This specialization is not counted as a meaningful
TopK pruning test. The separate C=513,K=512 run executes the sorting network
using runtime score inputs. A generic sorting-network baseline has a
substantial cycle cost; correctness here is not a performance-complete
long-context implementation.

## Reproduction

From `FTLPU-SOFTWARE`, build `ftlpu_compile`,
`compiled_stage_file_runner`, and `ftlpu_icu_program_export`.

```powershell
$env:PYTHONPATH='compiler/tools'
python compiler/tools/import_deepseek_v41_indexer.py `
  --output results/deepseek_v41_flash_layer2_indexer_prefill/weights `
  --cached-index tmp/deepseek41_official_index.json `
  --cached-header results/deepseek_v41_flash_layer2_compressor_prefill/weights/shard_header.json
python compiler/tests/deepseek_v41_indexer_test.py --stage full `
  --build-dir build-ftlpu-vs2026-direct `
  --target-config results/deepseek_v41_flash_layer2_compressor_prefill/target_config.json `
  --weights results/deepseek_v41_flash_layer2_indexer_prefill/weights `
  --compressor results/deepseek_v41_flash_layer2_compressor_prefill `
  --output-dir results/deepseek_v41_flash_layer2_indexer_prefill
python compiler/tests/deepseek_v41_indexer_test.py --stage topk `
  --build-dir build-ftlpu-vs2026-direct `
  --target-config results/deepseek_v41_flash_layer2_compressor_prefill/target_config.json `
  --output-dir results/deepseek_v41_flash_layer2_indexer_prefill/topk_513 `
  --candidates 513 --topk 512 --position 1024
```

Per-run `summary.json` is authoritative for status, numerical metrics,
program/compiler/config hashes and timings. Limits were fixed before
running: full-chain relative L2 <2%, cosine >0.9998; score-core error using
device Q/K/coefficients <0.5%; exact TopK semantics with tie equivalence.
Every run uses raw-macro and exports `runtime.pipeline.csv` and
`runtime_icu_programs/`, including pre-execution C2C programs. Cold timing
includes initial ingress and runtime page waits; diagnostic readback is
reported separately. Initial instruction DMA is not timed by this configuration.

## Verified results (2026-11-17)

The real-weight seq32 Indexer run passed. Relative L2 errors against the
independent BF16-policy reference are:

| Output | Relative L2 | Cosine |
| --- | ---: | ---: |
| Query after RoPE | 0.22665% | 0.99999743 |
| Key after RoPE | 0.10726% | 0.99999943 |
| Head coefficient projection | 0 | 1 |
| Index scores | 0.38984% | 0.99999259 |
| Selected indices | exact | 1 |

Recomputing the scoring reference from actual device Q/K/coefficients gives
bitwise-equal scores. There are no host model operations and no output
archive copies. The graph currently contains 17,248 linker transport
vectors; this is a correctness baseline, not a claim that all intermediate
transfers have been eliminated.

At 500 MHz, DDR peak 51.2 GB/s with 90% scheduling efficiency:

| Component | Cycles | Time |
| --- | ---: | ---: |
| Initial data/constant ingress | 95,643 | 0.191286 ms |
| Scheduled device execution, including internal gaps and drain | 313,812 | 0.627624 ms |
| Runtime weight-page waits | 27,741 | 0.055482 ms |
| iMEM segment reload | 1,226 | 0.002452 ms |
| Cold total through computation | **438,422** | **0.876844 ms** |
| Diagnostic output readback, separate | 33,904 | 0.067808 ms |

The actual invocation spans 342,779 cycles: scheduled execution + page
waits + iMEM reload. Seven runtime weight-page transfers move 11,796,480
physical bytes. The timing excludes the separate Compressor invocation
and untimed initial instruction loading; it is not a whole-layer latency.

The isolated official FP4 Q/K oracle changes the visible score ordering
for **21 of 29** queries having at least two visible candidates. All-score
relative L2 difference is **14.9431%**, cosine **0.988818**. All visible
positions still fit inside K=512, so the selected set does not change in
this short prompt. Long-context selection quality remains unverified.

Additional actual-device validation:

| Case | Result | Invocation cycles |
| --- | --- | ---: |
| Synthetic scoring, Q[32,32,128], K[16,128] | Bitwise-equal scores | 62,619 |
| C=17, K=8, position=0 | Causal selection and ties passed | 52,349 |
| C=17, K=6, position=8 | Non-power-of-two K passed | 53,162 |
| C=513, K=512, position=1024 | Real score-dependent selection, exact indices | 1,754,104 |
| Existing native RoPE forward/inverse regression | Passed | See `rope_regression/` |

The C=513 case takes 1,763,853 cold cycles (3.527706 ms), plus 4,138
diagnostic cycles. Its 717,314 linker transport vectors and sorting-network
passes make it an expensive baseline. It is a separate runtime-score
fixture, not a 1026-token real-weight Indexer run.

Pipeline Viewer parser checks passed for both the full Indexer and the
513-candidate test, and both CSV URLs were checked through the local server:

- [Real-weight Indexer runtime pipeline](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer2_indexer_prefill/runtime.pipeline.csv&v=indexer_20261117)
- [513-to-512 TopK runtime pipeline](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer2_indexer_prefill/topk_513/runtime.pipeline.csv&v=topk_20261117)

The main artifacts are under
`results/deepseek_v41_flash_layer2_indexer_prefill/`: `summary.json`,
`program.ftlpu`, `actual.runtime.ftlpu`, `runtime.pipeline.csv`, and
`runtime_icu_programs/`. The last directory contains each ICU's actual
instruction CSV and binary, including pre-execution and reloaded iMEM.

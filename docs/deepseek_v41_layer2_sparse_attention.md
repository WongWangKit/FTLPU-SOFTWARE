# Layer2 compressed sparse attention — integration boundary

Status (2026-11-17): staged device core tests **passed**. The user selected
option A below: LPU TopK, C++ runtime address metadata, C2C KV reads, and shared
LPU attention lowering. This is not autonomous device gather. Compressor,
Indexer and Global KV already have separate device tests.

## Scope and precision

Pinned `deepseek-ai/DeepSeek-V4.1-Flash-1017`, revision
`1bae0e1088993b9b82de08f59de5be5a34e42170`, layer 2, batch 1, fresh seq32.

- Attention input X `[32,5120]` is the same BF16 fixture used by Compressor and
  Indexer. mHC and input normalization are outside this subgraph.
- Q_A `[5120,1280]` → RMSNorm → main Q_B `[1280,32768]` → Q `[32,64,512]`.
  Main Q_B is **not** the Indexer Q_B `[1280,4096]`.
- Window KV `[32,512]`: projection → RMSNorm → RoPE. The same vector is K and V.
- Global KV `[16,512]`: actual output of the previous Compressor/RoPE test.
- Indexer results `[32,16]` are exact numeric FP32 indices, with `-1` padding.
  They already contain the current Window KV length offset (32 here).
- Attention output context `[32,64,512]`, before inverse output RoPE, O_A/O_B,
  residual/mHC and FFN. Those are not covered by this preparation.
- Projection weights retain official E4M3FN bytes and block32×32 E8M0 scales,
  dequantized to BF16 at MXM. Activations and both KV branches stay BF16 under
  the user's existing precision decision. Accumulation is FP32.
- Layer2 Q/Window/Global RoPE uses compressed-layer theta160000 and YaRN16,
  original length65536, beta_fast32/beta_slow1. Global row c uses position 2c;
  row c becomes visible when query position t satisfies 2c+1 <= t.

Persistent cache generation/append was tested in
`deepseek_v41_layer2_global_kv.md`; the present reference reads that result and
does not implement a new persistent-state transport.

## Shared attention implementation

The mathematical core remains the existing dense attention lowering: selected
Window/Global KV rows → QK → online softmax with one per-head denominator-only
sink → PV. The selected rows are already causal; the inner core therefore uses
`causal=false`. Do not apply the ordinary dense triangular mask a second time
to the reordered selected list.

Use `lowerDenseAttention` and its planar `lowerFlashAttention` / native tile
paths according to shape. A new model-specific QK or softmax implementation is
unnecessary. Invalid `-1` slots must either be removed before ingress or masked
as -infinity scores; reading a zero KV vector without masking is incorrect.

Seq32 has C16 <= K512, so all visible global rows are selected. A compiler
specialization based on this shape is valid, but it cannot establish that
score-dependent dynamic gather works. A separate C>K test is required.

## Existing hardware evidence

- `FTLPU-CMODEL/include/ftlpu/mem/slice.hpp` encodes Gather/Scatter.
- `mem/mem_array.hpp`, `execute_current_instructions`, throws
  `Gather/Scatter require a separate address-stream datapath model` when either
  is actually issued. Encoding availability is not an implemented datapath.
- `c2c/dma_instruction.hpp`, `vector_address`, accepts only base plus a fixed
  stride; `indexed_rx` is transfer association, not a dynamic DDR index lookup.
- Runtime `common_transport_validation.hpp` rejects indirect Gather/Scatter
  in the current affine storage proof.
- `PositionTopKOp` exports numeric FP32 positions, not an INT32 address stream.

No hardware restriction has been relaxed in this work.

## Reviewable implementation options

### A. Runtime address metadata, existing hardware (user approved)

1. Execute Indexer/TopK as raw macros on LPU.
2. Read back only TopK index metadata through C2C. C++ runtime validates exact
   finite integer values, range, causal visibility and `-1` padding; it does
   not calculate scores or select winners.
3. Construct `RowTableInput` requests using the existing address planner.
   Window rows use their known contiguous interval; selected Global rows use
   returned indices. No host gathers or computes KV payload values.
4. C2C reads the requested BF16 rows directly from the DDR cache into the
   compiler-selected planar input home. The same sink-inclusive attention core
   performs QK, softmax and PV on LPU.

This adds an explicit runtime synchronization boundary. Index readback latency,
CPU address-planning wall time and C2C KV ingress must be reported separately;
they cannot be shown as a continuously autonomous ICU program. The existing
row-table API is connected to device TopK output by the C++ staged runner and
the runtime index validator described below. This is an explicit host-control
boundary, not an autonomous on-chip gather datapath.

BF16 DDR row size is 1024 bytes for D512, with low-byte/high-byte planes as
required by the existing row-table ABI. This is ordinary planar storage, not
distributed16. Any conversion from a compiler output cache binding to this
DDR ABI must itself be emitted/executed and timed, never hidden in Python.

### B. Autonomous device gather, new hardware contract

Implement an address-consuming MEM or C2C datapath before claiming autonomous
sparse attention. Its contract must fix index type/conversion (current TopK is
FP32), cache location, base/stride/bounds, invalid-index behavior, address-port
bandwidth, queue ownership, latency/backpressure, completion synchronization,
storage proof and raw-macro encoding. A MEM-only gather does not solve reading
a long-context cache resident in DDR. These capabilities are absent today and
require user confirmation under workspace AGENTS.md section 2.

## Acceptance after choosing the boundary

1. Fixed known BF16 local-core tolerances: relative L2 <1%, cosine >0.9999
   versus the independent dense selected-subset oracle. Also report the
   official block64 BF16 probability rounding reference separately.
2. Seq32 real-weight main Q/Window KV plus actual Global KV/Indexer outputs;
   verify non-RoPE channels and local projections/norm/RoPE as usual.
3. A C>K fixture where changing device scores changes TopK, requested DDR
   rows and the final context. Check every selected address against the actual
   device index output. Include no-global-visible, partial tile and invalid
   index cases; ensure no future compressed group is read.
4. Quantify Global FP4 reference differences separately, preserving the
   approved BF16 policy. A reference difference is not a model-quality result.
5. Actual raw-macro program, runtime pipeline, per-ICU executed program, fixed
   result folder, full latency and explicit address-control boundary costs.

## Reproduction of current preparation

From `FTLPU-SOFTWARE` in PowerShell:

```powershell
python compiler/tools/import_deepseek_v41_sparse_attention.py --output results/deepseek_v41_flash_layer2_sparse_attention_prefill/weights --cached-index tmp/deepseek41_official_index.json --cached-header results/deepseek_v41_flash_layer2_compressor_prefill/weights/shard_header.json
$env:PYTHONPATH='compiler/tools;compiler/tests'
python compiler/tests/deepseek_v41_sparse_attention_reference.py --weights results/deepseek_v41_flash_layer2_sparse_attention_prefill/weights --indexer results/deepseek_v41_flash_layer2_indexer_prefill --global-kv results/deepseek_v41_flash_layer2_global_kv_prefill --output-dir results/deepseek_v41_flash_layer2_sparse_attention_prefill/reference
```

`reference_summary.json` explicitly records `device_executed=false`. CPU
reference files are not CModel execution evidence and do not supply an ICU
pipeline. The prior Global KV runtime pipeline remains a separate earlier test.

## Device integration added after approval

`row_table_input.hpp/.cpp` now provides `resolve_fp32_table_indices`. It accepts
device-readback metadata, validates finite exact integers in the supported
FP32 range, unique ascending positions, causal bounds, expected count, and
trailing `-1` padding. No KV payload or score arithmetic enters this function.

`indexed_attention_file_runner` runs the compiled TopK and consumer programs
inside one ModelSession. Its address loop uses the validated device indices
and the existing `set_table_input` / C2C pager. Every invocation's actual linked
program is saved in `invocation_programs`; all executed C2C preload programs
are saved in `actual.pre_execution`. `runtime_icu_programs` contains their CSV
exports. `selected_addresses.csv` records the row and DDR base for each request.

The shared `lowerFlashAttention` retains complete external Q/KV ingress before
creating native operand views. This removes the requirement for the host to
provide many pre-transposed MXM operand fragments. The existing C++ graph
planner owns the subsequent physical transports. The same KV home serves K
and V; there is no new attention arithmetic implementation.

Current explicit boundaries:

- Q/KV projection is its own real-weight device test. Its outputs feed the
  sparse-core test as fixtures, together with the previous actual Compressor
  Global KV and actual Indexer scores. Therefore producer export/import costs
  are separate from the core timeline; this is not a continuous whole layer.
- The harness initializes the **full** DDR cache from logical BF16 device
  fixtures. This is test setup, not host selection of KV rows. It does not yet
  prove direct producer-to-persistent-DDR cache export in the row-table ABI.
- When C<=K, the compiler eliminates score-dependent ranking. A logical
  identity output operation publishes its causal index constant because the
  current standalone command encoder rejects queue-free programs. This does
  not validate pruning; the C17/K6 test does.
- The current address planner constructs symbolic binding maps at runtime.
  Its measured CPU wall time is reported separately and can dominate the
  simulated LPU time. These first functional results are not optimized
  end-to-end latency claims. Compiling/caching that map is a follow-up.

Device reproduction (same fixed result directories):

Use the existing Visual Studio x64 developer environment for the build command.

```powershell
cmake --build build-ftlpu-vs2026-direct --target ftlpu_compile compiled_stage_file_runner indexed_attention_file_runner indexed_row_addresses_test ftlpu_icu_program_export --parallel 2
build-ftlpu-vs2026-direct/runtime/indexed_row_addresses_test.exe
$env:PYTHONPATH='compiler/tools;compiler/tests'
$sparseRoot='results/deepseek_v41_flash_layer2_sparse_attention_prefill'
$sparseTarget='results/deepseek_v41_flash_layer2_compressor_prefill/target_config.json'
python compiler/tests/deepseek_v41_layer2_qkv_test.py --build-dir build-ftlpu-vs2026-direct --target-config $sparseTarget --weights "$sparseRoot/weights" --reference "$sparseRoot/reference" --input-run results/deepseek_v41_flash_layer2_global_kv_prefill --output-dir "$sparseRoot/qkv"
python compiler/tests/deepseek_v41_sparse_attention_test.py --build-dir build-ftlpu-vs2026-direct --target-config $sparseTarget --output-dir "$sparseRoot/core" --fixture real --qkv-run "$sparseRoot/qkv" --global-kv results/deepseek_v41_flash_layer2_global_kv_prefill --indexer results/deepseek_v41_flash_layer2_indexer_prefill --reference "$sparseRoot/reference"
python compiler/tests/deepseek_v41_sparse_attention_test.py --build-dir build-ftlpu-vs2026-direct --target-config $sparseTarget --output-dir "$sparseRoot/pruning" --fixture pruning
python compiler/tests/deepseek_v41_sparse_attention_test.py --build-dir build-ftlpu-vs2026-direct --target-config $sparseTarget --output-dir "$sparseRoot/pruning_changed_scores" --fixture pruning --variant 1
foreach ($sparseCase in 'qkv','core','pruning','pruning_changed_scores') { node tools/pipeline_viewer/validate_runtime_csv.cjs "$sparseRoot/$sparseCase" }
python compiler/tests/deepseek_v41_sparse_attention_acceptance.py $sparseRoot
```

The two pruning runs use different scores but must produce byte-identical
instruction binaries; repacking the logical fixture is performed by the C++
compiler. Acceptance checks that the changed device indices change both DDR
requests and context outputs without recompiling a different instruction
schedule. The synthetic pruning fixture uses seq32, two D512 heads, C17/K6,
window4, query position40; it does not claim official K512 long-context coverage.

## Verified results

All four cases passed; `acceptance.json` audits actual output files, input and
instruction hashes, selected DDR addresses, executed program exports and the
actual Pipeline Viewer worker. All 38 compiled graphs use planar layouts.
No host model operations were executed. Fixed tolerances stayed at relative
L2 <1% and cosine >0.9999, including each individual query of the core tests.

| Check | Relative L2 | Cosine |
| --- | ---: | ---: |
| Main Q projection/norm/YaRN RoPE | 0.205971% | 0.999997879 |
| Window KV projection/norm/YaRN RoPE | 0.116890% | 0.999999327 |
| Real seq32 sparse core, using actual device Q/KV | 0.257013% | 0.999996699 |
| Q/KV and core accumulated, Global KV/Indexer fixture held fixed | 0.277729% | 0.999996144 |
| Dynamic pruning C17/K6, original scores | 0.226200% | 0.999997442 |
| Dynamic pruning C17/K6, changed scores | 0.229023% | 0.999997377 |

The worst real query's local-core relative L2 was 0.376597%. Both pruning runs
used byte-identical ICU instruction binaries. Changing only scores changed
TopK selections and context outputs for 32/32 queries. Real seq32 requested
784 KV rows (802,816 physical C2C bytes), all matching device-returned indices.

The isolated Global-KV FP4 comparison changed the ideal context by 7.055882%
relative L2, cosine 0.997529401, holding device Q/Window KV and selected indices
fixed. This measures only the omitted Global KV QDQ, not full official-model
accuracy, Indexer FP4 effects, or model quality.

Core timing at 500 MHz / 51.2 GB/s, configured DDR scheduling efficiency 90%:

| Core execution component | Cycles | Time |
| --- | ---: | ---: |
| TopK publication and attention invocations | 1,791,224 | 3.582448 ms |
| All C2C ingress, including Q/constants/KV | 165,434 | 0.330868 ms |
| Of ingress: dynamically selected KV rows | 50,764 | 0.101528 ms |
| Required index readback | 106 | 0.000212 ms |
| Context diagnostic readback | 337,936 | 0.675872 ms |
| Full device trace | 2,294,700 | 4.589400 ms |

**CPU address work is additional:** index decoding/validation 2.019 ms plus
symbolic binding/address planning 456.044 ms, measured wall time in this CModel
test environment. It is not converted to fabricated LPU cycles or hidden in
the timeline. Thus 4.5894 ms is a device-only core time, **not end-to-end TTFT**.
This first implementation needs precomputed/cached binding address maps before
it can serve as an efficient runtime baseline.

The separate real-weight Q/KV device run took 1,134,129 cycles (2.268258 ms),
including 251,336 cycles of diagnostic output. Its compute invocation included
27,878 cycles of runtime weight waits and 8,286 cycles of iMEM reloads. Do not
sum these two runs and label that complete attention/layer latency: Compressor,
Indexer score generation, continuous cache handoff and output projections are
not included in that sum.

Viewer links:

- [Real-weight Q/KV](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer2_sparse_attention_prefill/qkv/runtime.pipeline.csv&v=layer2_qkv_20261117)
- [Real seq32 TopK/C2C/attention core](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer2_sparse_attention_prefill/core/runtime.pipeline.csv&v=runtime_indexed_real_20261117)
- [Nontrivial dynamic pruning](http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/deepseek_v41_flash_layer2_sparse_attention_prefill/pruning/runtime.pipeline.csv&v=runtime_indexed_20261117)

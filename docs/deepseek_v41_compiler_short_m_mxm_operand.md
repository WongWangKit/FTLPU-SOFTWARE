# Compiler: device-produced short-M activations as MXM operands

Status: fixed and verified. 2026-11-18.

## Symptom

A layer-2 style graph in which the Compressor produces `latent[16,512]` and the
Indexer consumes it as an MXM activation operand failed to compile:

```
error: packed MEM copy requires lane-preserving words;
       materialize the logical matrix before transpose: k_raw.batch0.row0.k0
```

The same graph compiled when `latent` was a graph input. The only difference was
who produced the value.

## Root cause

`lowerNativeBf16Projection` lowers a projection to `W @ X^T`, so the activation
is the MXM right operand and the weight is the left operand. It builds the
activation view with

```cpp
xi.push_back(std::min(t, m - 1) * k + d);   // t = 0..31, m = live token rows
```

MXM always consumes 32 activation rows, so a short `m` repeats the last live row
into the tail lanes. When the activation is an **external** tensor the host lays
that padded image out during upload, so no device copy is needed. When the
activation is **produced**, the padded view has to be materialized on the device,
and the resulting index pattern is not a 32x32 block transpose:

* the wide-SXM recognizer (`moveWideTranspose`) needs, per tile,
  `index == (sr + col) * sourceColumns + sc + row`, which the repeated row breaks;
* the passive SR transfer copies whole 32-lane words verbatim and cannot move a
  source lane into a different destination lane.

Diagnostic with `FTLPU_DEBUG_PACKED_COPY=1`:

```
mapping tile [0,0] rc=(0,16) index=7680 expected=8192 sr=0 sc=0 srcCols=512
```

Lane 16 must read source row 16 but reads row 15 — the `min(t, m-1)` repeat.

## Fix

`compiler/src/Dialect/Kernel/Transforms/ProjectionGraphLowering.inc`, in
`lowerNativeBf16Projection`: when `m < 32` and the activation is produced,
materialize the full 32 token rows as a real matrix **before** the transposing
view, and then index that matrix directly.

Repeating whole rows moves every word verbatim, which the passive transport does
support, so the pad itself is legal. The transposing view then sees a genuine
32-row source and the wide-SXM path accepts it. The existing `m < 32` output
side (`name + ".partial_token_rows"`) already used the same reasoning.

External activations keep the old path: their padded image is a host upload
concern, not a device copy.

## Verification

| Check | Result |
|---|---|
| `compiler/tests/deepseek_v41_produced_mxm_test.py` (produced latent) | `status=passed`, 125,483 cycles, `host_operations=0`, 164 nodes |
| Numeric vs independent reference | `relative_l2 = 0.283685%`, `cosine = 0.999995981`, `max_abs = 0.0078125` |
| Same graph with `latent` as a graph input | still compiles |
| layer0 pre-MoE program rebuilt from `kernel.mlir` | byte-identical to the accepted artifact (`sha256 6a4b560d…`) |

The layer0 identity is the regression argument: for `m = 32` the pad is never
created, so every already-accepted program lowers to exactly the same bytes.

Reproduce:

```bash
PYTHONPATH=compiler/tools:compiler/tests \
python compiler/tests/deepseek_v41_produced_mxm_test.py \
  --build-dir build-ftlpu-vs2026-direct \
  --target-config ../FTLPU-CMODEL/config/ftlpu-lpu32.json \
  --output-dir results/deepseek_v41_flash_produced_mxm
```

## Diagnostics added

Both are env-gated and cost nothing when unset:

* `FTLPU_DEBUG_PACKED_COPY=1` prints the rejected wide-transpose reason
  (`header`, `tile population`, `tile origin`, `tile mapping`), the failing tile
  and the lane/word geometry of a rejected packed copy.
* An oversized allocation now names the limit instead of only the row count, e.g.
  `rows=32768 (exceeds one bank of 8192 rows; 2 byte planes hold at most 16384
  rows) for shape 32x32768: tile the producer`.

## Not fixed here: per-region capacity

A single `MemoryResourceRegion` is one bank of one slice, and
`memoryResourceLimits().rows` is `min(words_per_bank, sram_depth_rows)` = 8192.
A bf16 value therefore tops out at `8192 x 2 byte planes = 16384` rows per
region.

Layer-2's `context_flat[32,32768]` needs 32768 rows and cannot be placed. That is
a graph tiling problem, not a placement-search problem: the inverse output RoPE
produces a single 2 MB tensor, while layer0 never exceeded 8192 rows. Either tile
the RoPE by head groups, or teach the allocator to stripe one value across both
banks of each slice — the latter touches address generation in every MEM/SXM
path and needs its own verification cycle.

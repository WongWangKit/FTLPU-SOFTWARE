# FTLPU Pipeline Viewer

The pipeline viewer is a dependency-free Canvas waveform workspace for two
kinds of CSV trace:

- `ModelSession::write_execution_trace_csv()` and `RuntimeExecutionTrace`
  sample instructions actually issued by the ICUs while CModel advances cycle
  by cycle. They include physical cycles, DDR jitter, and synchronization stalls.
- `write_schedule_trace_csv()` produces an offline plan from a binary without
  running CModel. It is useful for compiler inspection, but it is not evidence
  of actual execution timing.

Open `index.html` and load either format. Performance and pipeline validation
should use the runtime execution trace.

When the viewer is served over HTTP, `?csv=/path/to/trace.csv` loads a trace
automatically. For example:

```text
http://127.0.0.1:8765/tools/pipeline_viewer/index.html?csv=/results/run/pipeline.csv
```

## Instruction details on LPU32

Open `moe-2token.instructions.csv` in `index.html` and right-click an L2 bar.
The same commands are available from the event inspector. To explore the
teaching trace, open `moe-2token.instructions.csv`, then import
`moe-2token.v2.operators.json` and `moe-2token.instances.json` in that order.
The original `moe-2token.operators.json` remains a v1 compatibility example.
See [the walkthrough](TUTORIAL.zh-CN.md) for the MEM and VXM examples.

```text
ftlpu-moe-run moe.ftlpu operands.bf16 out --session hidden.bf16 --trace-mode full --trace-detail instructions
ftlpu-moe-run moe.ftlpu operands.bf16 out --session hidden.bf16 --trace-mode window --trace-cycle-begin 30430 --trace-cycle-end 30442 --trace-detail instructions
```

Summary remains the default. The instructions option enables tracing if no
mode is specified. Explicit off plus instructions is rejected. In C++ call
`enable_instruction_details()` and `enable_execution_trace()` on the runtime or
session before program loading. For large programs prefer a bounded window.
Detail mode stores one parameter record per sampled launch and can split
long patterns at an issue boundary to bound field size.

The optional `issue_data` column contains whitespace-separated key=value
fields per issue. The separator between issues is `|`. Order is outer repeat,
inner repeat, then contiguous beat. The original `issues` is the total across
the compressed row. A multi-cycle SXM span has one launch with an explicit
issue_cycle even if clipped. The viewer declines to expand ambiguous spans.
ICU synchronization waits are state intervals. A visible PC is queue-local.
Native Backend and VXM parameters are derived from the active program or
the Combine controller when identifiable. Encodings are reconstructed FU
words. Dynamic branch outcomes are unavailable in the 274d4c4 trace API.
The other two viewers require their own data files with a matching cycle
origin. The links pass only the physical cycle number.

Run `node tools/pipeline_viewer/instructions_test.cjs` for the expansion tests.

## Native MoE traces on LPU32

With cmodel 42fac5e, use the direct runner for a full trace or request a
trace explicitly for a ModelSession. Open the resulting `pipeline.csv` in
`index.html`. The positional output directory still receives numerical
results and task reports. An optional `--trace-output` directory receives
the pipeline CSV and, in instruction detail mode, the instance file.

```text
ftlpu-moe-run moe.ftlpu operands.bf16 out --session hidden.bf16 --trace-mode full
ftlpu-moe-run moe.ftlpu operands.bf16 out --session hidden.bf16 --trace-mode window --trace-cycle-begin 12000 --trace-cycle-end 25000 --trace-output out/window
```

Modes are `off`, `full` and `window`. Direct runs default to `full` and
sessions default to `off`. Use a fresh directory for each run. Full traces
retain compressed events in memory. A window clips intervals to global
physical cycles `[begin,end)`, keeping original timestamps across loads.
The device still runs to completion. The equivalent C++ calls are
`set_execution_trace_window(begin, end)` (optional), `enable_execution_trace()`
before execution and `write_execution_trace_csv(path)` after execution.

- `Session.Invocation` spans the device program, including load and drain.
  Host input and output transfers appear separately. The MoE runner reports
  device program cycles in `cycles.json`.
- `MoE.Router`, `MoE.Page` and `MoE.Task` align with that clock. Task details
  include the group, page, local and global expert IDs, valid rows and
  pipe-separated token IDs. Join by interval. Task IDs can repeat on another
  page. The validation file `tasks.csv` still counts the final page once per group.
- All five NMX2 launch lanes use the post-edge queue pop signals on cmodel
  42fac5e. Static programs and routed expert tasks share a single sampler.
  The Backend launch is observed. Its instruction parameters still come
  from the matched program. BF16 direct weights can omit Parameter.
  The bundled CSV was recorded on 274d4c4 and labels Backend launches as
  derived because that revision exposed readiness only.
- NVX1 Configure, Execute and Done are observed in the native SL0 log.
  Command acceptance is derived one edge before configuration. RCU-owned
  commands also pass through this port. Resident executions can repeat,
  and intermediate accumulation phases may produce no Done pulse.
  For resident VXM programs, VXM.C0 and the other numbered lanes report
  SL0 arithmetic activity. VXM.CommandBusy reports port availability.
  Neither Command nor Configure is an arithmetic slot.
- The existing 14-column format stores `evidence=observed` or
  `evidence=derived` in the native event detail. Expand both repeat dimensions
  before counting pulses. These events measure instruction activity.
  Lane utilization and causes of idle time require additional observations.

## Native activity and gaps

Run `python tools/pipeline_viewer/analyze_pipeline.py out/pipeline.csv`.
The analyzer uses the Python standard library. It writes to `out/analysis`
by default and accepts `--output DIRECTORY`. It requires the runtime
`Trace.Sampled` track and rejects older traces that lack occupancy data.

- `stats.csv` has rows for the trace, each invocation, router block, page and
  expert task. These scopes nest. Each denominator counts only sampled
  cycles in the scope. For MoE device cycles use the `Session.Invocation`
  row. The overall trace can also include sampled ingress. An unsampled
  output transfer appears on the timeline and contributes no idle cycles.
- `stalls.csv` lists half-open intervals per unit. Each MXM cycle without
  MAC activity is classified as idle or busy with other work. VXM rows
  show no busy native tile or pending input on some or all tiles. Context
  gives coincident activity, in priority order from host input, program load,
  dispatch hold, expert weights and gather to routing and task state.
  Queue-local MEM event waits can overlap compute.
- `handoffs.csv` pairs the latest result with the next opposite-unit input
  or compute launch within the same task. It omits overlaps. Without tensor
  IDs, these gaps alone cannot establish a dependency or cycles saved.
- `summary.json` contains hardware dimensions, trace totals and per-unit
  gap histograms. Missing overlap ratios mean the denominator was zero.

Counts are cycles unless named `macs` (multiply-accumulates), `*_tiles`
(tile-cycles) or `*_pct` (percent). After a row pulse, the first supercell
consumes the activation on the next cycle. One more column receives it
on each subsequent cycle. The analyzer sums overlapping MAC waves and
multiplies active supercells by terms and outputs, including padded work.
MAC utilization divides by peak capacity of all enabled arrays in scope.
Weight ingress measures observed parameter or weight stream consumption.
Ingress overlap counts same-array MAC cycles during ingress.

VXM tile occupancy includes in-flight and waiting work. Execute counts
SL0 resident launches. An input wait means a tile requested at least one
stream it could not consume on that edge. Other streams can still advance.
Neither occupancy nor issue rate gives per-ALU utilization. Expert weight
pending measures the active task awaiting readiness, including transfer
and setup. The loader's own wait counter measures a different condition.

## Cycle-accurate MEM viewer

`mem.html` is a dedicated dynamic view of every physical MEM port. Each
`hemisphere / slice / bank / read-write port` row has separate bands for ICU
issue or wait state, tile 0..3 pipeline execution, and the actual SRAM
`read_to_sr` or `write_commit`. SRAM events retain the row address, SR column,
stream, vector tag, and eight transferred bytes.

Enable and write the sparse trace around a run:

```cpp
CModelRuntime runtime(system);
runtime.enable_mem_execution_trace();
runtime.load(program);
runtime.run_cycles(cycles);
runtime.write_mem_execution_trace_csv("run.mem.csv");
```

`ModelSession` exposes the same two methods. The Qwen2.5 and Qwen3 decoder
runtime tests also recognize `FTLPU_QWEN_MEM_CSV`. Missing port/cycle rows are
idle by definition; the viewer synthesizes them and can expand the complete
2 hemisphere × 32 slice × 2 bank × 2 port grid. Its playback controls list
every active MEM behavior at the selected cycle.

For a multi-invocation `ModelSession`, runtime segments are appended on one
session-wide physical-cycle axis. `Session.Invocation` marks each executable;
`C2C.ModelWeightPage`, `C2C.HostInput`, and `C2C.HostOutput` retain transfer
time outside an executable's local ICU cycle counter. Cold-start model pages,
state pages, host inputs, and executable prefetches are sampled cycle by cycle
as real C2C DMA/RX and MEM `WRITE_SYNC` activity. The dynamic CSV therefore
starts with the first data read at cycle 0, and `Session.Invocation` begins only
after all required startup data is resident.

The original four-column CSV remains supported:

```csv
start,end,resource,detail
0,32,"MEM.E.Read","slice=0 addr=0 stream=E0"
32,64,"MXM.E0.Compute","Compute buffer=0 act=E0 out=W0"
```

New traces add compact pattern columns:

```csv
start,end,resource,detail,pattern,inner_count,inner_interval,inner_stride,outer_count,outer_interval,outer_stride,skip_first,induction,base_delta
0,1,"MEM.E.Read","slice=0 addr=0 stream=E0","repeat",128,1,1,1,0,0,0,"mem_address",0
```

`repeat` and `repeat2d` rows describe iteration spaces rather than expanded
events. The viewer expands only the instances intersecting the visible cycle
window. `induction` identifies the numeric field changed by the strides.

For raw FU 3-D packets, the offline writer emits one row per third-counter
coordinate and preserves the first two counters as a `repeat` or `repeat2d`
pattern. This keeps the CSV practical while representing every hardware launch
without reconstructing a fine-command stream.

In an execution trace, `C2C.E.Prefetch`, `C2C.W.Prefetch`, shared-SR, and
`MEM.*.C2CWrite` intervals come from completed CModel DMA/RX/MEM-write work.
Their details carry `source=runtime`, `consumer_cycle`, and `actual_ready`.
When an execution epoch's resource set finishes late, `ICU.PageReadyWait`
shows the physical-cycle interval for which that individual ICU queue waited
at its tagged boundary. It does not represent a chip-wide issue gate.
Offline-plan rows retain `planned=true` and are bandwidth-model predictions.

`C2C.E/W.DMA` are the DDR-to-C2C DMA command-issue rows for the east and west
hemispheres. `C2C.E/W.RX` are the matching receive command-issue rows that bind
each lane to a destination MEM slice/bank. The four rows are therefore two
hemispheres times two command stages. Use `C2C.E/W.Prefetch` for the completed
transfer interval and `MEM.E/W.C2CWrite` for the final SRAM-write interval.

Controls:

- Mouse wheel: zoom around the pointer.
- Drag: pan the visible cycle window.
- Shift + wheel: horizontal pan.
- Ctrl/Alt + wheel: vertical resource scrolling.
- A/B buttons followed by a click: place measurement cursors.
- Overview click: recenter the visible window.
- Overview drag or wheel: pan horizontally; hold Shift for fine control.
- Focus the overview and use Left/Right; hold Shift for smaller steps.
- Search and unit selector: filter C2C/MEM/MXM/VXM/SXM resources and details.

CSV files are decoded incrementally in a Web Worker, so the browser never
creates one string containing the entire trace. The viewer automatically
enables level-of-detail sampling in wide views and returns to exact per-event
drawing as you zoom in. The status strip reports the LOD draw count; hit testing
and event inspection expand compact patterns on demand.

Runtime tests already generate traces such as:

```text
build-ftlpu-vs2026/compiler/ftlpu_lower/
  smollm2_135m_ffn_seq128_pipeline/ffn.runtime.csv
  smollm2_attention_pipeline/attention.runtime.csv
  smollm2_decoder_layer_binary_runtime/decoder_layer.runtime.csv
  qwen2_5_1_5b_decoder_layer/decoder_layer.actual.runtime.csv
```

The viewer renders only visible rows and cycle intervals, so long schedules do
not require an ultra-wide SVG. Per-resource time indexes and a cached, bounded
overview keep full-layer traces with hundreds of thousands of events
interactive. Existing SVG/PNG renderers remain useful for documentation
snapshots.

## Task and operator navigation

Compile a native projection, FFN or MoE with `--emit-operator-map`. The compiler
writes `<program>.operators.json` next to the unchanged executable. For an
MoE example run the binary with `ftlpu-moe-run` and the full instruction trace
options above. The trace directory will contain `pipeline.csv` and
`instances.json`. The latter is optional for static launches. Supply it for
merged expert groups that rebuild the resident program. Open the CSV first,
then use **导入算子映射** and **导入实例**. Changing the CSV or unloading the
map clears the selection. Importing a new map drops the previous instances.

* `ftlpu.operator-map.v3` adds map-local `operator_id` and `instruction_id`
  to runs and bindings. `operators` names input and output tensors.
  `dependencies` links producer and consumer IDs with a type and role.
  RAW edges reference an output tensor declared by both endpoints.
  CONTROL edges describe scheduling. The viewer scopes IDs by invocation,
  group, page, task and launch origin. Per-issue IDs add the issue cycle.
  Cross-page restores require matching expert, tokens, assignment and
  output base. The v1 and v2 paths retain ownership navigation.
* The viewer groups matching SRAM issues by hemisphere, slice, bank and row.
  The version index tracks issue order, including intermediate writes.
  Weight buffer and accumulator matches use the MXM unit and slot. Endpoints
  can be observed even when the relationship is inferred. No SRAM commit,
  stall attribution or critical path can be inferred from elapsed time alone.
  The dynamic index covers up to 500,000 MEM and MXM Load, Compute and Backend
  issues. Larger inputs retain compiler edges and show a warning.
* `ftlpu.operator-map.v2` stores native runs and queue bindings keyed by scope
  and block. The block is a router program, a page, a page's task template or
  a standalone native block. The run number indexes one compute program. A
  MEM/SXM record is a queue PC. An RCU record is a descriptor index.
  `shape`, `begin` and `extent` describe M, N and K in the current matrix
  window, with zero K for elementwise work. Projection dtype describes the
  weight format. A run can cover multiple tiles. For expert stripes the
  inspector resolves repeated K or N tiles from the matched launch.
  `weight_pages` lists binding, page and bank for standalone blocks.
* `ftlpu.instances.v1` supplies the actual rebuilt map for each merged group
  and tasks keyed by group, page and task. Task data includes global and
  local expert ID, token list, valid rows, assignment base, buffer and SRAM
  base rows. `program_id` is a decimal FNV-1a 64-bit checksum of the executable.
  It detects mixed companion files. The CSV is checked using task metadata
  and exact launch sequences. The checksum does not authenticate a trace.
* The task tree uses the same mapping as the event inspector. Selection
  changes the viewport and highlighting. Level filters and A/B cursors stay
  intact. Only-related mode also filters hit testing. Counters still use the
  original trace. Operator spans for projections describe compute launches.
  Related MEM traffic can begin earlier and end later.
* RCU instances and matching queue records support reverse lookup. Host
  transfer attribution for C2C commands uses the runtime transfer window.
  MAC attribution uses the configured row hop, a one-cycle first-column
  offset and the observed wave width. SL0 configuration follows VXM command
  acceptance by one cycle. These are labeled inferences. Ambiguous waves,
  unrelated activity and incomplete launches can remain unassigned. No
  critical path or stall cause is implied.

Run `node instructions_test.cjs`, `node native_test.cjs` and
`node viewport_test.cjs` in this directory to check all three map versions,
compressed event navigation, mixed-file rejection and rendering boundaries.

For the dependency walkthrough, load `moe-2token.instructions.csv`,
`moe-2token.v3.operators.json` and `moe-2token.v3.instances.json` in that order.
See [the tutorial](TUTORIAL.zh-CN.md). To check a real one-token H64/F288
two-page MoE run, use `node instructions_test.cjs <trace-directory> <program.operators.json>`.
The trace directory must contain the full instruction CSV and instances.

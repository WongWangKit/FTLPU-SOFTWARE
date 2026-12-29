"use strict";

// Level describes what an event represents. Its evidence (e.g. observed MAC,
// derived VXM acceptance or compiler ownership) is a separate dimension.
const PipelineLevels = (() => {
  const names = ["模型任务", "算子", "指令", "硬件/微架构", "性能分析"];
  function level(r) {
    if (r === "Trace.Sampled") return -1;
    if (/^(Session\.|MoE\.(Router|Page|Task)$|C2C\.(HostInput|HostOutput|Output)$)/.test(r)) return 0;
    if (r.startsWith("Operator.") || r === "分析.阶段") return 1;
    if (r.startsWith("分析.")) return 4;
    if (/^(MXM\.[EW]\d+\.(Busy|WeightIngress|MAC|Result)|VXM\.(CommandBusy|Configure|Execute|Done|TileBusy|Input|InputWait|Result|TopKActive)|RCU\.Execute|Paging\.Activity|MoE\.(Dispatch|CombineActive|WeightPending)|ICU\.(PageReadyWait|ImemLoadWait|ComputeHold|ControlWait))$/.test(r)) return 3;
    // Legacy schedule CSVs contain issue lanes, including per-slice queues.
    return 2;
  }

  function layout(events, enabled, folded, compare) {
    const buckets = names.map(() => new Set());
    for (const e of events) buckets[level(e.resource)]?.add(e.resource);
    const resources = [], headers = new Map();
    buckets.forEach((bucket, i) => {
      if (!enabled.has(i) || !bucket.size) return;
      const key = "@level/" + i;
      headers.set(key, {i, count:bucket.size});
      resources.push(key);
      if (!folded.has(i)) resources.push(...[...bucket].sort(compare));
    });
    return {resources, headers};
  }

  const units = ["MXM.E0.Load", "MXM.E0.Parameter", "MXM.E0.Dequant", "MXM.E0.Compute",
    "MXM.E0.Backend", "MXM.W0.Load", "MXM.W0.Parameter", "MXM.W0.Dequant",
    "MXM.W0.Compute", "MXM.W0.Backend", "VXM.Command"];
  const positive = x => Number.isSafeInteger(x) && x > 0;
  const natural = x => Number.isSafeInteger(x) && x >= 0;
  const scopeKey = r => r.scope + "/" + r.block;
  const taskKey = f => [f.group, f.page, f.task].join("/");
  function validateTile(r) {
    if (!r.shape && !r.begin && !r.extent) return;
    if (![r.shape, r.begin, r.extent].every(a => Array.isArray(a) && a.length === 3 && a.every(natural)) ||
        !["BF16","INT8","FP32"].includes(r.dtype) ||
        r.shape.some((x,i) => r.begin[i] + r.extent[i] > x)) throw Error("矩阵分块范围无效");
  }
  function parse(map, instances) {
    if (!["ftlpu.operator-map.v1","ftlpu.operator-map.v2","ftlpu.operator-map.v3"].includes(map?.schema) || !Array.isArray(map.runs) || !map.runs.length)
      throw Error("文件缺少 v1/v2/v3 原生算子映射");
    const scopes = new Map(), keys = new Set(), descriptors = new Map();
    for (const r of map.runs) {
      if (!r || !["task","page","router","block"].includes(r.scope) ||
          !["Router","Matmul","Restore","Gate","Up","SwiGLU","Down"].includes(r.op) ||
          !units.includes(r.resource) || typeof r.per_token !== "boolean" ||
          ![r.start,r.panel,r.block,r.run].every(x => Number.isSafeInteger(x) && x >= 0) ||
          !positive(r.count) || !positive(r.interval)) throw Error("映射字段无效");
      const scope = r.scope + "/" + r.block;
      const key = scope + "/" + r.resource.split(".").slice(0,-1).join(".") + "/" + r.run;
      if (!descriptors.has(key)) descriptors.set(key, []);
      descriptors.get(key).push(r);
      keys.add(key);
      if (!scopes.has(scope)) scopes.set(scope, []);
      scopes.get(scope).push(r);
    }
    // A compressed MXM descriptor can have several static tile owners.
    // Only disjoint subranges on the same physical stream may share an ID.
    for (const tiles of descriptors.values()) {
      if (tiles.length === 1) continue;
      tiles.sort((a,b) => a.start-b.start);
      let last = -1;
      for (const r of tiles) {
        if (!r.resource.startsWith("MXM.") || r.resource !== tiles[0].resource ||
            r.per_token || r.start <= last) throw Error("指令编号对应的分块重叠或队列不一致");
        last = r.start+(r.count-1)*r.interval;
      }
    }
    scopes.bindings = new Map();
    scopes.templates = new Map();
    scopes.tasks = new Map();
    scopes.pages = new Map();
    if (map.compute_hop !== undefined && !positive(map.compute_hop)) throw Error("无效的 MXM 行间延时");
    scopes.computeHop = map.compute_hop;
    for (const p of map.weight_pages || []) {
      if (![p.block,p.binding,p.page,p.bank].every(natural)) throw Error("无效的权重页");
      const k = "block/"+p.block;
      if (!scopes.pages.has(k)) scopes.pages.set(k, []);
      scopes.pages.get(k).push(p);
    }
    if (map.schema !== "ftlpu.operator-map.v1") {
      if (!Array.isArray(map.bindings)) throw Error("缺少队列映射");
      map.runs.forEach(validateTile);
      for (const b of map.bindings) {
        if (!b || !["task","page","router","block"].includes(b.scope) ||
            !["MEM","Transpose","Permute","RCU"].includes(b.resource) ||
            !["Router","Matmul","Restore","Gate","Up","SwiGLU","Down","ScorePack","TopK","Plan","Dispatch","Combine"].includes(b.op) ||
            ![b.block,b.panel,b.queue,b.record,b.start].every(natural) ||
            typeof b.role !== "string" || typeof b.weight_bank !== "boolean") throw Error("队列映射无效");
        validateTile(b);
        const scope = scopeKey(b);
        const key = [scope,b.resource,b.queue,b.record].join("/");
        if (keys.has(key)) throw Error("重复的队列记录");
        keys.add(key);
        if (!scopes.bindings.has(scope)) scopes.bindings.set(scope, []);
        scopes.bindings.get(scope).push(b);
      }
    }
    if (map.schema === "ftlpu.operator-map.v3") {
      if (!Array.isArray(map.operators) || !Array.isArray(map.dependencies)) throw Error("缺少算子依赖表");
      const incoming = new Map(), ops = new Map(), instructions = new Set(), used = new Set();
      for (const op of map.operators) {
        if (!op || typeof op.operator_id !== "string" || ops.has(op.operator_id) ||
            ![op.input_tensors,op.output_tensors].every(a => Array.isArray(a) &&
              a.every(x=>typeof x === "string" && x.length))) throw Error("算子或张量标识无效");
        ops.set(op.operator_id,op);
        incoming.set(op.operator_id,[]);
      }
      for (const r of [...map.runs,...map.bindings]) {
        if (r.operator_id !== [scopeKey(r),r.op,r.panel].join("/") || !ops.has(r.operator_id) ||
            typeof r.instruction_id !== "string" || !r.instruction_id || instructions.has(r.instruction_id))
          throw Error("指令或算子标识无效");
        instructions.add(r.instruction_id);
        used.add(r.operator_id);
      }
      const seen = new Set();
      for (const e of map.dependencies) {
        const a = ops.get(e?.producer_id), b = ops.get(e?.consumer_id);
        const key = JSON.stringify([e?.producer_id,e?.consumer_id,e?.type,e?.role]);
        if (!a || !b || a === b || !used.has(a.operator_id) || !used.has(b.operator_id) ||
            seen.has(key) || !["RAW","CONTROL"].includes(e.type) || typeof e.role !== "string" ||
            (e.type === "RAW" && !(a.output_tensors.includes(e.tensor_id) && b.input_tensors.includes(e.tensor_id))))
          throw Error("依赖端点或张量不匹配");
        seen.add(key);
        incoming.get(e.consumer_id).push(e);
      }
      scopes.incoming = incoming;
    }
    if (instances != null) {
      if (!map.program_id || instances.program_id !== map.program_id)
        throw Error("算子映射与实例的程序标识不一致，请选择同一程序的 v2/v3 映射");
      if (instances.schema !== "ftlpu.instances.v1" ||
          !Array.isArray(instances.templates) || !Array.isArray(instances.tasks)) throw Error("实例文件无效");
      for (const t of instances.templates) {
        if (!natural(t.group) || scopes.templates.has(t.group)) throw Error("实例模板组无效");
        scopes.templates.set(t.group, parse(t.map));
      }
      for (const t of instances.tasks) {
        if (![t.group,t.page,t.task,t.expert,t.local_expert,t.buffer,t.assignment_base,
              t.input_base,t.output_base,t.weight_base].every(natural) || !positive(t.valid_rows) ||
            typeof t.tokens !== "string" || !/^\d+(\|\d+)*$/.test(t.tokens) ||
            t.tokens.split("|").length !== t.valid_rows || scopes.tasks.has(taskKey(t))) throw Error("任务实例无效");
        scopes.tasks.set(taskKey(t), t);
      }
    }
    return scopes;
  }

  // Match a complete window, including repeated runs and the trace's
  // coalesced consecutive issues. Never equate template indices with PCs.
  function match(scopes, data, fields) {
    const events = [], matchedTasks = new Set(), owners = new Map();
    let matched = 0;
    const skipped = [], frames = [];
    if (scopes.tasks.size) for (const task of data.tasks) {
      const f = fields(task.detail), t = scopes.tasks.get(taskKey(f));
      if (!t || ["expert","local_expert","valid_rows","buffer","tokens"].some(k => String(t[k]) !== f[k]))
        throw Error("任务实例与流水不一致 · " + taskKey(f));
    }
    function bind(scope, window, rows, fixed) {
      const f = fields(window.detail);
      const templates = scope.startsWith("router/") ? scopes : scopes.templates.get(+f.group) || scopes;
      const runs = templates.get(scope);
      skipped.push(scope);
      if (!runs || !positive(rows)) return;
      const signals = new Map();
      let first = Infinity, planned = Infinity, actual = 0, expected = 0;
      for (const name of units) {
        const spans = data.runs(name, window.start, window.end);
        signals.set(name, spans);
        for (const s of spans) {
          actual += s.end - s.start;
          first = Math.min(first, s.start);
        }
      }
      for (const r of runs) {
        planned = Math.min(planned, r.start);
        expected += r.count * (r.per_token ? rows : 1);
      }
      if (!actual || actual !== expected) return;
      // Task launches have a known zero. Router and invocation spans include
      // program loading, so align once to the earliest native issue.
      const origin = fixed ? window.start : first - planned;
      const groups = new Map(), pending = [];
      for (const r of runs) {
        const start = origin + r.start, n = r.count * (r.per_token ? rows : 1);
        const end = start + (n - 1) * r.interval + 1;
        if (start < window.start || end > window.end) return;
        const key = r.op + "/" + r.panel;
        if (!groups.has(key)) groups.set(key, {op:r.op, panel:r.panel, start, end, ids:[], count:0});
        const g = groups.get(key);
        g.start = Math.min(g.start, start);
        g.end = Math.max(g.end, end);
        g.ids.push(r.resource + "#" + r.run);
        g.count += n;
        pending.push({r,start,end,n,g});
      }
      // Compare actual edges in time order per stream. Reject overlapping,
      // missing and shifted issues, including a runtime re-tiled task.
      const byLane = new Map();
      for (const p of pending) {
        const name = p.r.resource;
        if (!byLane.has(name)) byLane.set(name, []);
        const edges = byLane.get(name);
        for (let i = 0; i < p.n; ++i) edges.push(p.start + i * p.r.interval);
      }
      for (const [name, edges] of byLane) {
        edges.sort((a,b) => a-b);
        let i = 0;
        for (const s of signals.get(name))
          for (let t = s.start; t < s.end; ++t) if (edges[i++] !== t) return;
        if (i !== edges.length) return;
      }
      skipped.pop();
      frames.push({scope, window, origin, groups, pending, incoming:templates.incoming,
        globalIncoming:scopes.incoming, pages:templates.pages.get(scope),
        computeHop:templates.computeHop, bindings:templates.bindings.get(scope) || [],
        rebuilt:templates !== scopes, task:fixed ? scopes.tasks.get(taskKey(f)) : null});
      ++matched;
      if (fixed) matchedTasks.add(window);
      for (const p of pending) {
        if (!owners.has(p.r.resource)) owners.set(p.r.resource, []);
        owners.get(p.r.resource).push(p);
      }
      for (const g of groups.values()) {
        g.event = {id:"map-" + events.length, resource:"Operator." + g.op,
          start:g.start, end:g.end, patternEnd:g.end, logicalCount:1, pattern:"single",
          innerCount:1, outerCount:1, innerInterval:0, outerInterval:0,
          baseDelta:0, innerStride:0, outerStride:0, induction:"none",
          detail:g.op + " · 编译映射 · 发射窗口含间隔 · " + scope + " panel=" + g.panel +
            " issues=" + g.count + " · " + g.ids.join(", ") + " · " + window.detail};
        events.push(g.event);
      }
    }
    for (const task of data.tasks) {
      const f = fields(task.detail);
      bind("task/" + (f.template_block ?? f.page), task, +f.valid_rows, true);
    }
    for (const r of data.runs("MoE.Router", -Infinity, Infinity))
      bind("router/" + fields(r.detail).block, r, 1, false);
    let t = 0;
    for (const page of data.runs("MoE.Page", -Infinity, Infinity)) {
      while (t < data.tasks.length && data.tasks[t].start < page.start) ++t;
      bind("page/" + (fields(page.detail).template_block ?? fields(page.detail).page),
        {...page, pageEnd:page.end, end:Math.min(page.end, data.tasks[t]?.start ?? Infinity)}, 1, false);
    }
    // Standalone FFN launches are sequential. The invocation can include
    // arbitrary loading gaps. Require the whole ordered sequence to match
    // before committing any operator attribution from that invocation.
    if (scopes.has("block/0")) for (const inv of data.invocations) {
      const firstEvent = events.length, before = matched, misses = skipped.length;
      let cursor = inv.start;
      const signals = units.map(name => ({spans:data.runs(name, inv.start, inv.end), i:0}));
      for (let b = 0; b < scopes.size; ++b) {
        const key = "block/" + b, runs = scopes.get(key);
        if (!runs) break;
        let start = Infinity, end = 0, earliest = Infinity;
        for (const r of runs) {
          start = Math.min(start, r.start);
          end = Math.max(end, r.start + (r.count - 1) * r.interval + 1);
        }
        for (const lane of signals) {
          while (lane.spans[lane.i]?.end <= cursor) ++lane.i;
          earliest = Math.min(earliest, lane.spans[lane.i]?.start ?? Infinity);
        }
        if (earliest < cursor || earliest + end - start > inv.end) break;
        cursor = earliest + end - start;
        bind(key, {...inv, invocation:inv, start:earliest, end:cursor}, 1, false);
        if (matched !== before + b + 1) break;
      }
      if (matched !== before + scopes.size || signals.some(l => l.spans.at(-1)?.end > cursor)) {
        frames.length = before;
        matched = before;
        events.length = firstEvent;
        skipped.length = misses;
        skipped.push("block sequence");
        for (const lane of owners.values())
          while (lane.length && lane.at(-1).start >= inv.start) lane.pop();
      }
    }
    function owner(event) {
      const p = owners.get(event.resource)?.find(x => event.start >= x.start &&
        event.start < x.end && (event.start - x.start) % x.r.interval === 0);
      return p ? p.r.op + " · " + p.r.scope + "/" + p.r.block +
        " panel=" + p.r.panel + " run=" + p.r.run : "";
    }
    return {events, matchedTasks, owner, matched, skipped, frames};
  }
  return {names, level, layout, parse, match, units};
})();

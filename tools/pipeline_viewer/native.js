"use strict";

// Exact physical coverage uses the original compressed patterns, never the
// canvas' subsampled events. All ranges are [start,end).
const NativePipeline = (() => {
  const fields = text => Object.fromEntries([...text.matchAll(/(\w+)=([^\s]+)/g)].map(m => [m[1], m[2]]));
  const colors = {
    "ICU.ImemLoadWait": "#7792ae", "MoE.WeightPending": "#e5a342",
    "VXM.InputWait": "#e66b54", "分析.收尾": "#a68cd4",
    "Operator.Gate": "#367da8", "Operator.Up": "#675da9", "Operator.Down": "#387885",
    "Operator.Router": "#586db0", "Operator.SwiGLU": "#af6e28", "Operator.Restore": "#68797e",
    "Operator.Matmul": "#367da8", "分析.交接": "#30a5aa", "MoE.Task": "#279786", "MoE.Page": "#94a9be",
    "Session.Invocation": "#b4c9d0", "C2C.HostInput": "#428b94", "C2C.HostOutput": "#8668ab",
    "C2C.StatePageIn": "#29869d", "ICU.PageReadyWait": "#dd9328", "MoE.Router": "#8c9fd3"
  };
  const focus = ["Session.Invocation", "C2C.HostInput", "C2C.StatePageIn", "C2C.HostOutput",
    "C2C.E.Prefetch", "C2C.W.Prefetch", "ICU.PageReadyWait", "SXM.E.Transpose", "SXM.W.Transpose", "MoE.Router", "MoE.Page", "MoE.Task",
    "分析.阶段", "分析.交接", "分析.收尾", "ICU.ImemLoadWait", "MoE.WeightPending",
    "VXM.InputWait", "VXM.Command", "VXM.Execute", "VXM.Input", "VXM.TileBusy", "VXM.Result"];
  const isCore = r => focus.includes(r) || /^MXM\.[EW]\d+\.(MAC|WeightIngress|Result|Compute)$/.test(r);
  const rank = r => focus.includes(r) ? focus.indexOf(r) : focus.length;
  const label = e => {
    const f = fields(e.detail);
    switch (e.resource) {
      case "MoE.Task": return "任务 " + f.task + " · 专家 " + f.expert + " · token " + f.tokens;
      case "MoE.Page": return "组 " + f.group + " · 页 " + f.page;
      case "MoE.Router": return "路由 " + f.block;
      case "Session.Invocation": return f.package || f.name || e.detail;
      case "ICU.PageReadyWait": return f.binding ? "等页 " + f.binding : "等页";
      case "C2C.HostInput": return "输入装载";
      case "C2C.StatePageIn": return "从 DDR 接入";
      case "C2C.HostOutput": return "写回 DDR";
      case "MoE.WeightPending": return "权重未就绪 · 任务 " + f.task;
      case "ICU.ImemLoadWait": return "程序装载";
      case "VXM.InputWait": return f.tiles + " 等输入";
      case "VXM.TileBusy": return f.tiles + " Tile 在途";
      case "VXM.Input": return f.tiles + " Tile 接收";
      case "VXM.Result": return f.tiles + " Tile 输出";
      default:
        if (e.resource.endsWith(".WeightIngress")) return "权重输入";
        if (e.resource.endsWith(".MAC")) return "乘加";
        if (e.resource.endsWith(".Result")) return "输出";
        return e.resource.startsWith("分析.") || e.resource.startsWith("Operator.") ? e.detail.split(" · ")[0] : e.detail;
    }
  };

  function build(patterns) {
    const config = patterns.find(p => p.resource === "Trace.Sampled");
    if (!config) return null;
    const g = fields(config.detail);
    const cells = Number(g.rows) * Number(g.columns);
    const units = Number(g.mxms_per_side) * 2;
    const tiles = Number(g.vxm_tiles);
    if (![cells, units, tiles].every(n => Number.isSafeInteger(n) && n > 0)) return null;
    const lanes = new Map();
    for (const p of patterns) {
      if (!isCore(p.resource) && p.resource !== "Trace.Sampled" &&
          !/^(MXM\.|VXM\.Command$|RCU\.(Command|Execute)$|SXM\.)/.test(p.resource)) continue;
      if (!lanes.has(p.resource)) lanes.set(p.resource, []);
      lanes.get(p.resource).push(p);
    }
    // Skip patterns that ended before the task without expanding repeats.
    const ends = new Map();
    for (const [name, lane] of lanes) {
      lane.sort((x,y) => x.start - y.start);
      let last = -Infinity;
      ends.set(name, lane.map(p => last = Math.max(last, p.patternEnd)));
    }
    function visit(name, a, b, accept) {
      const lane = lanes.get(name);
      if (!lane) return;
      const prefix = ends.get(name);
      let lo = 0, hi = lane.length;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (prefix[mid] <= a) lo = mid + 1;
        else hi = mid;
      }
      for (let i = lo; i < lane.length && lane[i].start < b; ++i) {
        const p = lane[i];
        if (p.start >= b || p.patternEnd <= a) continue;
        const duration = p.end - p.start;
        for (const seg of patternVisibleSegments(p, a, b).segments) {
          const x = p.start + seg.outer * p.outerInterval + seg.first * p.innerInterval;
          let first = x, n = seg.count;
          if (first + duration <= a) { first += p.innerInterval; --n; }
          if (first + (n - 1) * p.innerInterval >= b) --n;
          if (n > 0) accept(p, first, duration, n);
        }
      }
    }
    function runs(name, a, b) {
      const result = [];
      visit(name, a, b, (p, start, length, n) => {
        for (let i = 0; i < n; ++i) {
          const t = start + p.innerInterval * i;
          result.push({start: Math.max(t, a), end: Math.min(t + length, b), detail: p.detail});
        }
      });
      return result.sort((x, y) => x.start - y.start || x.end - y.end);
    }
    function sum(name, a, b, weight = () => 1) {
      let total = 0;
      visit(name, a, b, (p, first, length, n) => {
        // Clip both sides of every wave, including overlapping MAC waves.
        let cycles = n * length;
        const trim = excess => {
          if (excess <= 0) return 0;
          const k = n === 1 ? 1 : Math.min(n, Math.ceil(excess / p.innerInterval));
          return k * excess - p.innerInterval * k * (k - 1) / 2;
        };
        cycles -= trim(a - first) + trim(first + (n - 1) * p.innerInterval + length - b);
        total += cycles * weight(p);
      });
      return total;
    }
    const tasks = runs("MoE.Task", -Infinity, Infinity);
    const invocations = runs("Session.Invocation", -Infinity, Infinity);
    const macs = [...lanes.keys()].filter(r => r.endsWith(".MAC"));
    function stats(a, b) {
      const sampled = sum("Trace.Sampled", a, b);
      if (!sampled || b <= a) return null;
      const work = macs.reduce((v, r) => v + sum(r, a, b, p => +fields(p.detail).active_rows), 0);
      const occupancy = sum("VXM.TileBusy", a, b, p => +fields(p.detail).tiles);
      return {sampled, mac: 100 * work / (cells * units * sampled),
        vxm: 100 * occupancy / (tiles * sampled), execute: sum("VXM.Execute", a, b),
        load: sum("ICU.ImemLoadWait", a, b), weight: sum("MoE.WeightPending", a, b),
        wait: sum("VXM.InputWait", a, b),
        allWait: sum("VXM.InputWait", a, b, p => Number(+fields(p.detail).tiles === tiles))};
    }

    function expand(task) {
      const {start: a, end: b} = task;
      const f = fields(task.detail);
      const extra = [];
      const mark = (name, start, end, text, detail) => {
        if (end <= start) return;
        extra.push({id: "native-" + extra.length, resource: "分析." + name, start, end,
          detail: text + " · " + detail, patternEnd: end, logicalCount: 1, pattern: "single",
          innerCount: 1, outerCount: 1, innerInterval: 0, outerInterval: 0,
          baseDelta: 0, innerStride: 0, outerStride: 0, induction: "none"});
      };
      const east = runs("MXM.E0.Compute", a, b);
      const west = runs("MXM.W0.Compute", a, b);
      const rows = +f.valid_rows;
      const panels = +f.columns / (g.columns * g.outputs);
      const blocks = east.length / (2 * panels * rows);
      const carry = +f.column_begin > 0 ? 1 : 0;
      const vx = runs("VXM.Execute", a, b);
      const groupSize = vx.length / panels;
      // NMX2 MoE templates issue two East projections per panel, then
      // NVX1 SwiGLU + narrowing, followed by West Down. Reject partial
      // signatures instead of assigning arbitrary launches to a stage.
      const signature = [rows, panels, blocks, groupSize].every(n => Number.isSafeInteger(n) && n > 0)
        && groupSize % 2 === 0 && west.length === (panels + carry) * blocks * rows;
      const results = [], commands = [];
      for (const r of macs) {
        const unit = r.slice(0, -4);
        const waves = runs(r, a, b);
        const output = runs(unit + ".Result", a, b);
        results.push(...output);
        commands.push(...runs(unit + ".Compute", a, b));
        let i = 0;
        for (const busy of runs(unit + ".Busy", a, b)) {
          let last = null;
          while (i < waves.length && waves[i].start < busy.end) last = waves[i++];
          if (last && last.end > busy.start && last.end < busy.end)
            mark("收尾", last.end, busy.end, unit + " · " + (busy.end - last.end) + " cy",
              "末次 MAC 至 Busy 结束，可能含后端及其他在途工作");
        }
      }
      if (signature) {
        const size = blocks * rows;
        const phases = [];
        for (let i = 0; i < panels; ++i) {
          const gate = east[2 * i * size].start, up = east[(2 * i + 1) * size].start;
          const act = vx[i * groupSize].start, down = west[(i + carry) * size].start;
          if (!(gate < up && up < act && act < down)) { phases.length = 0; break; }
          phases.push(["Gate", gate], ["Up", up], ["SwiGLU", act], ["Down", down]);
        }
        phases.forEach(([name, start], i) => {
          const end = phases[i + 1]?.[1] ?? b;
          if (end > start) mark("阶段", start, end, name, "模板推断 · 从首条发射到下阶段或任务末尾，含等待");
        });
      }
      function pair(from, to, title) {
        from.sort((x,y) => x.start - y.start);
        to.sort((x,y) => x.start - y.start);
        let index = 0;
        for (const input of to) {
          let prev = null;
          while (index < from.length && from[index].start <= input.start) prev = from[index++];
          if (prev && prev.end < input.start)
            mark("交接", prev.end, input.start, title + "  " + (input.start - prev.end) + " cy",
              "相邻信号的时间差，未验证张量依赖");
        }
      }
      pair(results, runs("VXM.Input", a, b), "MXM → VXM");
      pair(runs("VXM.Result", a, b), commands, "VXM → MXM");
      return extra;
    }
    return {tasks, invocations, stats, expand, tiles, runs};
  }
  return {build, colors, rank, isCore, fields, label};
})();

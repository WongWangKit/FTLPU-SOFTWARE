"use strict";

const SAMPLE_CSV = `start,end,resource,detail
-16,0,"C2C.E.Prefetch","page=0 bank=0 bindings=gate+up bytes=4096 lanes=8 bandwidth=256B/cycle planned=true"
-16,0,"C2C.W.Prefetch","page=0 bank=0 bindings=gate+up bytes=4096 lanes=8 bandwidth=256B/cycle planned=true"
0,24,"MEM.E.Read","slice=0 addr=0 stream=E0 count=24 interval=1 stride=1"
8,12,"VXM.ALU0","multiply"
12,16,"VXM.ALU8","cast -> E8"
20,52,"MXM.E0.Load","IW buffer=0 column=0"
52,84,"MXM.E0.Compute","Compute buffer=0 act=E0 out=W0 acc=0 stride=1 dst=sram"
52,84,"MXM.W0.Compute","Compute buffer=0 act=W0 out=E0 acc=0 stride=1 dst=sram"
80,112,"MEM.W.Read","slice=8 addr=320 stream=W8 count=32 interval=1 stride=1"
96,128,"MXM.E1.Load","IW buffer=1 column=1"
128,160,"MXM.E1.Compute","Compute buffer=1 act=E4 out=W4 acc=32 stride=1 dst=stream"
136,168,"SXM.E.Transpose","transpose matrix_columns"
172,204,"SXM.E.Permute","permute matrix_columns"
186,218,"VXM.ALU1","square"
187,219,"VXM.ALU2","add"
220,224,"VXM.ALU5","sqrt"
224,256,"VXM.ALU7","multiply -> E0"
230,262,"MEM.E.Write","slice=40 addr=0 stream=E0 count=32 interval=1 stride=1"
248,280,"ACC.E.MXM0","partial sum -> SRAM"
264,296,"ACC.E.MXM0","final sum -> stream + clear"
276,308,"MXM.W1.Compute","AccumulatorRead acc=64 out=E12 clear"
296,320,"MEM.W.Write","slice=41 addr=96 stream=W1 count=24 interval=1 stride=1"`;

const palette = {
  "C2C.Prefetch": "#d58a35",
  "MEM.Read": "#62a982",
  "MEM.Write": "#e0ae4f",
  "MEM.WriteSync": "#9b71c9",
  "MEM.Sync": "#6f65b5",
  "MEM.ReadWrite": "#b78c48",
  "MEM.Gather": "#559b83",
  "MEM.Scatter": "#d0914c",
  SXM: "#2e9e96",
  VXM: "#dc7855",
  "MXM.Load": "#78a7d7",
  "MXM.Compute": "#4f85c5",
  "MXM.Partial": "#9270b6",
  "MXM.Final": "#c45055",
  other: "#85949b",
};

const OVERVIEW_HANDLE_MIN_WIDTH = 24;
const OVERVIEW_FINE_PAN_FACTOR = 0.1;

const state = {
  allEvents: [],
  events: [],
  resources: [],
  rows: new Map(),
  groups: new Map(),
  overviewDirty: true,
  overviewCache: null,
  fullStart: 0,
  fullEnd: 320,
  viewStart: 0,
  viewEnd: 320,
  scrollY: 0,
  cursorA: 80,
  cursorB: 240,
  activeCursor: "A",
  selected: null,
  hover: null,
  drag: null,
  overviewDrag: null,
  family: "ALL",
  query: "",
  fileName: "sample_trace.csv",
  drawPending: false,
  drawFullPending: false,
  filterTimer: null,
  loadWorker: null,
};

const dom = {
  fileInput: document.querySelector("#fileInput"),
  fitButton: document.querySelector("#fitButton"),
  zoomInButton: document.querySelector("#zoomInButton"),
  zoomOutButton: document.querySelector("#zoomOutButton"),
  searchInput: document.querySelector("#searchInput"),
  familyFilter: document.querySelector("#familyFilter"),
  cursorAButton: document.querySelector("#cursorAButton"),
  cursorBButton: document.querySelector("#cursorBButton"),
  cursorLockButton: document.querySelector("#cursorLockButton"),
  resourceLabels: document.querySelector("#resourceLabels"),
  canvasViewport: document.querySelector("#canvasViewport"),
  waveCanvas: document.querySelector("#waveCanvas"),
  rulerCanvas: document.querySelector("#rulerCanvas"),
  overviewCanvas: document.querySelector("#overviewCanvas"),
  emptyState: document.querySelector("#emptyState"),
  traceSummary: document.querySelector("#traceSummary"),
  viewportReadout: document.querySelector("#viewportReadout"),
  spanReadout: document.querySelector("#spanReadout"),
  cursorAReadout: document.querySelector("#cursorAReadout"),
  cursorBReadout: document.querySelector("#cursorBReadout"),
  cursorDeltaReadout: document.querySelector("#cursorDeltaReadout"),
  visibleReadout: document.querySelector("#visibleReadout"),
  fileName: document.querySelector("#fileName"),
  interactionState: document.querySelector("#interactionState"),
  detailResource: document.querySelector("#detailResource"),
  detailCycles: document.querySelector("#detailCycles"),
  detailDuration: document.querySelector("#detailDuration"),
  detailText: document.querySelector("#detailText"),
  eventColor: document.querySelector("#eventColor"),
};

function parseCsv(text) {
  const events = [];
  let headers = null;
  let positions = null;
  let row = [];
  let field = "";
  let quoted = false;

  function consumeRow() {
    if (!row.some(Boolean)) {
      row = [];
      return;
    }
    if (!headers) {
      headers = row.map((value) => value.trim().toLowerCase());
      const required = ["start", "end", "resource", "detail"];
      if (required.some((key) => !headers.includes(key))) {
        throw new Error("CSV 必须包含 start,end,resource,detail");
      }
      positions = Object.fromEntries(
        required.map((key) => [key, headers.indexOf(key)]));
      row = [];
      return;
    }
    const start = Number(row[positions.start]);
    const end = Number(row[positions.end]);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) {
      throw new Error(`第 ${events.length + 2} 行 cycle 范围无效`);
    }
    events.push({
      id: events.length,
      start,
      end,
      resource: row[positions.resource] || "Unknown",
      detail: row[positions.detail] || "",
    });
    row = [];
  }

  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (quoted) {
      if (char === '"' && text[index + 1] === '"') {
        field += '"';
        index += 1;
      } else if (char === '"') {
        quoted = false;
      } else {
        field += char;
      }
    } else if (char === '"') {
      quoted = true;
    } else if (char === ",") {
      row.push(field);
      field = "";
    } else if (char === "\n") {
      row.push(field.replace(/\r$/, ""));
      field = "";
      consumeRow();
    } else {
      field += char;
    }
  }
  if (field || row.length) {
    row.push(field.replace(/\r$/, ""));
    consumeRow();
  }
  return events.map((event) => ({
    ...event,
    pattern: "single",
    patternEnd: event.end,
    innerCount: 1,
    innerInterval: 0,
    innerStride: 0,
    outerCount: 1,
    outerInterval: 0,
    outerStride: 0,
    skipFirst: false,
    induction: "none",
    baseDelta: 0,
    logicalCount: 1,
  }));
}

function csvWorkerMain() {
  const optionalColumns = [
    "pattern", "inner_count", "inner_interval", "inner_stride",
    "outer_count", "outer_interval", "outer_stride", "skip_first",
    "induction", "base_delta", "issue_data",
  ];
  let headers = null;
  let positions = null;
  let row = [];
  let field = "";
  let quoted = false;
  let pendingQuote = false;
  let lineNumber = 0;
  let nextId = 0;
  let batch = [];

  function emitBatch() {
    if (!batch.length) return;
    self.postMessage({type: "batch", patterns: batch});
    batch = [];
  }

  function consumeRow() {
    lineNumber += 1;
    if (!row.some(Boolean)) {
      row = [];
      return;
    }
    if (!headers) {
      headers = row.map((item) => item.trim().toLowerCase());
      const required = ["start", "end", "resource", "detail"];
      if (required.some((key) => !headers.includes(key)))
        throw new Error("CSV must contain start,end,resource,detail");
      positions = Object.fromEntries([...required, ...optionalColumns]
        .map((key) => [key, headers.indexOf(key)]));
      row = [];
      return;
    }
    const value = (key, fallback = "") => positions[key] >= 0
      ? (row[positions[key]] ?? fallback) : fallback;
    const number = (key, fallback) => {
      const result = Number(value(key, String(fallback)));
      if (!Number.isFinite(result))
        throw new Error(`line ${lineNumber}: invalid ${key}`);
      return result;
    };
    const start = number("start", 0);
    const end = number("end", 0);
    if (end <= start)
      throw new Error(`line ${lineNumber}: invalid cycle range`);
    const pattern = value("pattern", "single").trim().toLowerCase() || "single";
    if (!["single", "repeat", "repeat2d"].includes(pattern))
      throw new Error(`line ${lineNumber}: invalid pattern ${pattern}`);
    const innerCount = number("inner_count", 1);
    const innerInterval = number("inner_interval", 0);
    const innerStride = number("inner_stride", 0);
    const outerCount = number("outer_count", 1);
    const outerInterval = number("outer_interval", 0);
    const outerStride = number("outer_stride", 0);
    const baseDelta = number("base_delta", 0);
    const skipFirst = number("skip_first", 0) !== 0;
    if (!Number.isInteger(innerCount) || innerCount < 1
        || !Number.isInteger(outerCount) || outerCount < 1
        || innerInterval < 0 || outerInterval < 0
        || (innerCount > 1 && innerInterval <= 0)
        || (outerCount > 1 && outerInterval <= 0))
      throw new Error(`line ${lineNumber}: invalid repeat parameters`);
    const logicalCount = innerCount * outerCount - (skipFirst ? 1 : 0);
    if (logicalCount > 0) {
      batch.push({
        id: nextId,
        start,
        end,
        patternEnd: start + (end - start)
          + (innerCount - 1) * innerInterval
          + (outerCount - 1) * outerInterval,
        resource: value("resource") || "Unknown",
        detail: value("detail"),
        issueData: value("issue_data"),
        pattern,
        innerCount,
        innerInterval,
        innerStride,
        outerCount,
        outerInterval,
        outerStride,
        skipFirst,
        induction: value("induction", "none") || "none",
        baseDelta,
        logicalCount,
      });
      nextId += 1;
    }
    row = [];
    if (batch.length >= 50_000) emitBatch();
  }

  function parseChunk(text) {
    let index = 0;
    if (pendingQuote) {
      pendingQuote = false;
      if (text[0] === '"') {
        field += '"';
        index = 1;
      } else {
        quoted = false;
      }
    }
    for (; index < text.length; index += 1) {
      const char = text[index];
      if (quoted) {
        if (char === '"' && text[index + 1] === '"') {
          field += '"';
          index += 1;
        } else if (char === '"' && index + 1 === text.length) {
          pendingQuote = true;
        } else if (char === '"') {
          quoted = false;
        } else {
          field += char;
        }
      } else if (char === '"') {
        quoted = true;
      } else if (char === ",") {
        row.push(field);
        field = "";
      } else if (char === "\n") {
        row.push(field.replace(/\r$/, ""));
        field = "";
        consumeRow();
      } else {
        field += char;
      }
    }
  }

  self.onmessage = async ({data}) => {
    try {
      // The offline viewer sends the compressed bytes directly. Decoding here
      // keeps large traces off the main thread and avoids a second, decoded
      // browser file (which can fail when temporary storage is limited).
      const stream = data.gzip
        ? new Response(data.gzip).body.pipeThrough(new DecompressionStream("gzip"))
        : data.file.stream();
      const reader = stream.getReader();
      const decoder = new TextDecoder();
      let loaded = 0;
      let reported = 0;
      while (true) {
        const {done, value: bytes} = await reader.read();
        if (done) break;
        loaded += bytes.byteLength;
        parseChunk(decoder.decode(bytes, {stream: true}));
        if (loaded - reported >= 4 * 1024 * 1024) {
          self.postMessage({type: "progress", loaded, size: data.file.size});
          reported = loaded;
        }
      }
      parseChunk(decoder.decode());
      if (pendingQuote) {
        pendingQuote = false;
        quoted = false;
      }
      if (quoted) throw new Error("unterminated quoted CSV field");
      if (field || row.length) {
        row.push(field.replace(/\r$/, ""));
        consumeRow();
      }
      emitBatch();
      self.postMessage({type: "done", patternCount: nextId});
    } catch (error) {
      self.postMessage({type: "error", message: error.message});
    }
  };
}

function createCsvWorker() {
  const source = `(${csvWorkerMain.toString()})()`;
  const url = URL.createObjectURL(new Blob([source], {type: "text/javascript"}));
  const worker = new Worker(url);
  worker.sourceUrl = url;
  return worker;
}

function disposeCsvWorker(worker) {
  if (!worker) return;
  worker.terminate();
  URL.revokeObjectURL(worker.sourceUrl);
}

function resourceFamily(resource) {
  if (resource === "分析.阶段") return "OPERATOR";
  const family = resource.split(".")[0].toUpperCase();
  return family === "ACC" ? "MXM" : family;
}

function resourceOrder(resource) {
  if (resource.startsWith("Operator.")) {
    const order = ["Router", "Restore", "Gate", "Up", "SwiGLU", "Down", "Matmul"];
    return [0, order.indexOf(resource.slice(9))];
  }
  const family = resourceFamily(resource);
  const familyRank = { C2C: 0, MEM: 1, MXM: 2, VXM: 3, SXM: 4 };
  const side = resource.includes(".E") ? 0 : resource.includes(".W") ? 1 : 2;
  const number = Number((resource.match(/(?:ALU|MXM)?(\d+)/) || [0, 0])[1]);
  const operation = resource.endsWith("Read") || resource.endsWith("Load")
    ? 0
    : resource.endsWith("Write") || resource.endsWith("Compute")
      ? 1
      : 2;
  return [familyRank[family] ?? 9, side, operation, number, resource];
}

function compareTuple(a, b) {
  for (let index = 0; index < Math.max(a.length, b.length); index += 1) {
    if (a[index] < b[index]) return -1;
    if (a[index] > b[index]) return 1;
  }
  return 0;
}

function eventColor(event) {
  if (diagnostic.data) {
    const r = event.resource;
    if (r === "分析.阶段") return {Gate:"#70a0e1", Up:"#86bedc", SwiGLU:"#f3ac6b", Down:"#93a5da"}[NativePipeline.label(event)];
    if (["ICU.ImemLoadWait", "MoE.WeightPending", "VXM.InputWait", "分析.收尾"].includes(r)
        && !diagnostic.highlight) return "#c6d2d7";
    if (NativePipeline.colors[r]) return NativePipeline.colors[r];
    if (r.endsWith(".MAC")) return "#3777be";
    if (r.endsWith(".WeightIngress")) return "#72b1d9";
    if (r === "VXM.TileBusy") return "#66b6a4";
  }
  const family = resourceFamily(event.resource);
  if (family === "C2C") return event.resource.endsWith("Sync")
    ? palette["MEM.Sync"] : palette["C2C.Prefetch"];
  if (family === "MEM") {
    const operation = event.resource.split(".").at(-1);
    return palette[`MEM.${operation}`] || palette.other;
  }
  if (family === "MXM") {
    if (event.resource.endsWith("Load")) return palette["MXM.Load"];
    const detail = event.detail.toLowerCase();
    const writesStream = /(?:^|\s)(?:destination|dst)=stream(?:\s|$)/
      .test(detail);
    const clearsAccumulator = /(?:^|\s)clear=(?:1|true)(?:\s|$)/
      .test(detail);
    const writesSram = /(?:^|\s)(?:destination|dst)=sram(?:\s|$)/
      .test(detail);
    const accumulatorRead = detail.startsWith("accumulatorread");
    if (writesStream
        || (accumulatorRead && clearsAccumulator)
        || detail.includes("final sum")) {
      return palette["MXM.Final"];
    }
    if (writesSram
        || detail.includes("partial sum")
        || event.resource.startsWith("ACC.")) {
      return palette["MXM.Partial"];
    }
    return palette["MXM.Compute"];
  }
  return palette[family] || palette.other;
}

// The inspector uses the complete source even while the chart is filtered.
const byId = id => document.getElementById(id);
const tracks = {
  enabled:new Set(), folded:new Set(), headers:new Map(), queries:[], toggles:[], mapping:null,
  reset() {
    this.mapping = null;
    this.enabled = new Set(PipelineLevels.names.keys());
    this.folded.clear();
    for (const q of this.queries) q.value = "";
    byId("layerFilters").open = false;
    byId("mapInfo").textContent = "";
    byId("clearMap").hidden = true;
  },
  refresh(resetScroll = true) {
    if (resetScroll) state.scrollY = 0;
    applyFilters();
  },
  setMap(mapping) {
    this.mapping = mapping;
    byId("clearMap").hidden = !mapping;
    const info = byId("mapInfo");
    info.dataset.error = String(!!mapping && (!mapping.matched || mapping.skipped.length > 0));
    info.title = mapping?.skipped.length ? "未匹配，已跳过 " + mapping.skipped.slice(0,12).join(", ") : "";
    const n = diagnostic.data.tasks.length;
    info.textContent = !mapping ? "" : !mapping.matched ? "映射未匹配，已跳过" :
      (n ? "任务 " + mapping.matchedTasks.size + "/" + n + " · " : "") +
      mapping.events.length + " 个算子窗口" +
      (mapping.skipped.length ? " · 跳过 " + mapping.skipped.length + " 段" : "");
    diagnostic.expandTask();
    diagnostic.taskInfo();
    state.selected = state.hover = null;
    updateInspector(null);
    this.refresh();
  }
};
PipelineLevels.names.forEach((name, i) => {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "L" + i + " " + name;
  button.title = "切换此层显示，保留其他层和筛选条件";
  button.onclick = () => {
    if (tracks.enabled.has(i)) tracks.enabled.delete(i);
    else { tracks.enabled.add(i); tracks.folded.delete(i); }
    tracks.refresh();
  };
  tracks.toggles.push(button);
  byId("layerToggles").append(button);
  const row = document.createElement("label");
  const q = document.createElement("input");
  q.type = "search";
  q.placeholder = ["专家、页号", "Gate、Up", "Compute", "MAC、Input", "交接、收尾"][i];
  q.oninput = () => tracks.refresh();
  tracks.queries.push(q);
  const solo = document.createElement("button");
  solo.type = "button";
  solo.textContent = "只看";
  solo.onclick = () => {
    tracks.enabled = new Set([i]);
    tracks.folded.delete(i);
    byId("layerFilters").open = false;
    tracks.refresh();
  };
  row.append(button.textContent, q, solo);
  byId("layerQueries").append(row);
});
byId("allLayers").onclick = () => {
  tracks.enabled = new Set(PipelineLevels.names.keys());
  tracks.folded.clear();
  diagnostic.core = false;
  tracks.refresh();
};
byId("foldLayers").onclick = () => {
  tracks.folded = new Set(PipelineLevels.names.keys());
  tracks.refresh();
};
byId("clearLayers").onclick = () => {
  for (const q of tracks.queries) q.value = "";
  tracks.refresh();
};
const linkView = {
  graph:null, selection:null, map:null, instances:null, version:0,
  reset() {
    this.version++;
    this.members = this.path = null;
    this.map = this.instances = this.selection = this.graph = null;
    byId("treeSearch").value = "";
    byId("onlyLinks").checked = false;
    byId("openInstances").disabled = true;
    byId("linkTree").hidden = true;
    byId("linkItems").replaceChildren();
    byId("linkDetail").replaceChildren();
  },
  install(map,instances=null) {
    const data = diagnostic.data;
    const scopes = PipelineLevels.parse(map,instances);
    const mapping = PipelineLevels.match(scopes,data,NativePipeline.fields);
    const graph = PipelineLinks.build(mapping,data,state.allEvents);
    this.map = map;
    this.instances = instances;
    this.graph = graph;
    this.members = this.path = null;
    this.selection = null;
    byId("linkTree").hidden = !graph.frames.length;
    byId("openInstances").disabled = false;
    byId("treeSearch").value = "";
    byId("onlyLinks").checked = false;
    tracks.setMap(mapping);
    if (instances) byId("mapInfo").textContent += " · 已载入实例";
    this.render();
  },
  async load(file,isRuntime) {
    if (!file || !diagnostic.data) return;
    const id = ++this.version;
    try {
      const obj = JSON.parse(await file.text());
      if (this.version !== id) return;
      this.install(isRuntime ? this.map : obj,isRuntime ? obj : null);
    } catch (error) {
      if (this.version !== id) return;
      byId("mapInfo").dataset.error = "true";
      byId("mapInfo").textContent = "未载入 · "+error.message+(this.map ? " · 保留原映射" : "");
    }
  },
  button(label,action,active=false) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    b.onclick = action;
    b.setAttribute("aria-pressed", String(active));
    return b;
  },
  render() {
    const box = byId("linkItems"), q = byId("treeSearch").value.trim().toLowerCase();
    box.replaceChildren();
    const sel = this.selection;
    byId("linkSelection").textContent = sel ? sel.frame.title+(sel.g ? " / "+sel.g.op+" #"+sel.g.panel : "") : "选择任务或算子以高亮";
    byId("onlyLinks").disabled = !sel;
    if (sel?.g && !sel.g.instance && !sel.frame.transfer)
      byId("linkSelection").append(" · 跨算子追踪需要 v3 映射及对应的重建模板");
    this.renderPath();
    let count = 0;
    for (const f of this.graph?.frames || []) {
      const groups = [...f.groups.values()].sort((a,b)=>a.start-b.start);
      const match = (f.title+" "+f.scope+" "+f.window.detail).toLowerCase().includes(q);
      const children = groups.filter(g=>match || (g.op+" "+g.panel+" "+g.event.detail).toLowerCase().includes(q));
      if (!match && !children.length && sel?.frame!==f) continue;
      if (++count > 150 && sel?.frame !== f) continue;
      const d = document.createElement("details"), h = document.createElement("summary");
      d.open = sel?.frame === f || !!q && count <= 8;
      h.append(this.button(f.title,()=>this.focus({frame:f}),sel?.frame===f && !sel.g));
      d.append(h);
      for (const g of children) {
        const button = this.button(g.op+" #"+g.panel+" · "+g.start+"–"+g.end,()=>this.focus({frame:f,g}),sel?.g===g);
        if (this.path?.groups.has(g)) button.classList.add("neighbor");
        d.append(button);
      }
      box.append(d);
      if (sel?.frame===f) box.scrollTop = d.offsetTop - box.offsetTop;
    }
    if (!count) box.textContent = "没有匹配项";
    if (count > 150) box.append("共 "+count+" 项，显示前 150 项和当前项，请缩小搜索范围");
  },
  trace(item) {
    this.path = null;
    if (!item) return null;
    if (!item.g?.instance || !this.graph.deps) return this.graph.members(item);
    const path = this.path = this.graph.deps.trace(item.g,{
      direction:byId("depDirection").value, depth:Number(byId("depDepth").value),
      resource:byId("depResource").checked, control:byId("depControl").checked
    });
    const byFrame = new Map();
    for (const g of path.groups) {
      if (!byFrame.has(g.frame)) byFrame.set(g.frame,new Set());
      byFrame.get(g.frame).add(g);
    }
    path.frames = byFrame;
    path.parents = new Set();
    for (const frame of byFrame.keys()) for (const key of frame.parents.keys()) path.parents.add(key);
    const result = this.graph.members(item);
    path.lo = result.first?.start ?? item.g.lo;
    path.hi = Math.max(result.last,item.g.hi);
    for (const [frame,groups] of byFrame) {
      if (frame===item.frame && groups.size===1) continue;
      const m = this.graph.members({frame,groups});
      for (const p of m.selected) result.selected.add(p);
      path.lo = Math.min(path.lo,m.first?.start ?? Infinity,...[...groups].map(g=>g.lo));
      path.hi = Math.max(path.hi,m.last,...[...groups].map(g=>g.hi));
    }
    return result;
  },
  renderPath() {
    const path = this.path, box = byId("depList");
    byId("dependencyControls").hidden = !path;
    box.replaceChildren();
    if (!path) return;
    const edges = path.edges.filter(e=>e.from!==e.to || e.from===this.selection.g);
    edges.sort((a,b)=>Number(a.from===a.to)-Number(b.from===b.to));
    const summary = byId("depSummary");
    summary.textContent = path.groups.size+" 个算子 · "+edges.length+" 组关联"+
      (edges.length>100 ? " · 列出前 100 组" : "")+(path.warning ? " · "+path.warning : "");
    const label = g => {
      const f = g.frame;
      const tag = f.task ? "G"+f.task.group+" P"+f.task.page+" T"+f.task.task : f.scope;
      return g.op+" #"+g.panel+(f===this.selection.frame ? "" : " · "+tag);
    };
    for (const e of edges.slice(0,100)) {
      const row = document.createElement("div"), note = document.createElement("small");
      row.className = e.type==="RAW" ? "dep-raw" : e.type==="CONTROL" ? "dep-control" : "dep-resource";
      const jump = g=>this.button(label(g),()=>this.focus({frame:g.frame,g}));
      row.append(jump(e.from)," → ",jump(e.to));
      let cycle;
      const describe = () => {
        const observed = e.source?.observed && e.target?.observed;
        note.textContent = e.type+" · "+e.role+" · "+e.evidence+
          (e.source ? " · "+(observed ? "Observed 发射" : "含推导发射")+
            " · "+e.version+" · "+e.source.t+" → "+e.target.t : " · 算子级");
        note.title = [e.tensor,e.source?.id,e.target?.id].filter(Boolean).join("\n");
        if (cycle) cycle.textContent = (e.sample+1)+"/"+e.count+" ›";
      };
      row.append(note);
      if (e.source) row.append(this.button("源指令",()=>this.jumpEndpoint(e.source)),
                               this.button("目标指令",()=>this.jumpEndpoint(e.target)));
      if (e.count>1) {
        cycle = this.button("",()=>{
          this.graph.deps.select(e,(e.sample+1)%e.count);
          describe();
          drawWave();
        });
        cycle.title = "切换下一对发射，末尾回到第一对";
        row.append(cycle);
      }
      describe();
      box.append(row);
    }
  },
  jumpEndpoint(point) {
    const row = InstructionTrace.onCycle(state.allEvents,point.t).find(r=>{
      if (r.event.resource!==point.lane) return false;
      const hit = this.graph.lookup(r.event,point.t);
      return hit?.g===point.g && hit.b?.instruction_id===point.b?.instruction_id;
    });
    if (!row) return;
    state.selected = row.event;
    state.hover = null;
    updateInspector(row.event,point.t);
    const index = state.rows.get(point.lane);
    if (index == null) byId("linkDetail").append("当前筛选隐藏了这条指令");
    else state.scrollY = Math.max(0,Math.min(maxScrollY(),index*30-90));
    state.viewStart = Math.max(state.fullStart,point.t-64);
    state.viewEnd = Math.min(state.fullEnd,point.t+96);
    drawAll();
  },
  drawEdges(ctx,width,height,events) {
    if (!this.path || !byId("depArrows").checked) return;
    const visible = new Set(), issued = new Map();
    for (const e of events) {
      if (e.resource.startsWith("Operator.")) visible.add((e.patternRef || e).id);
      else if (PipelineLevels.level(e.resource)===2) {
        if (!issued.has(e.resource)) issued.set(e.resource,[]);
        issued.get(e.resource).push(e);
      }
    }
    const shown = p=>issued.get(p.lane)?.some(e=>e.start<=p.t && p.t<e.end &&
      this.graph.lookup(e,p.t)?.b?.instruction_id===p.b?.instruction_id);
    const y = name=>state.rows.get(name)*30-state.scrollY+15;
    const seen = new Set();
    ctx.save();
    for (const e of this.path.edges) {
      if (e.from===e.to && e.from!==this.selection.g) continue;
      let a,b,t,u;
      if (e.source && shown(e.source) && shown(e.target)) {
        a = e.source.lane; b = e.target.lane;
        t = e.source.t; u = e.target.t;
      } else {
        if (e.from===e.to || !visible.has(e.from.event.id) || !visible.has(e.to.event.id)) continue;
        a = e.from.event.resource; b = e.to.event.resource;
        t = e.from.end; u = e.to.start;
        if (t>=u && e.to.execute) {
          if (!state.rows.has("RCU.Execute") ||
              !events.some(x=>x.resource==="RCU.Execute" && x.start===e.to.execute.start)) continue;
          b = "RCU.Execute";
          u = e.to.execute.start;
        }
        if (t>=u) { t=e.from.start; u=e.to.end; }
      }
      const x1=cycleToX(t,width), x2=cycleToX(u,width), y1=y(a), y2=y(b);
      if (![x1,x2,y1,y2].every(Number.isFinite) || y1<0 || y2<0 || y1>height || y2>height ||
          x1<0 || x2>width || x2<=x1) continue;
      const id = [a,b,Math.round(x1),Math.round(x2),e.type].join("/");
      if (seen.has(id)) continue;
      seen.add(id);
      const color = e.type==="RAW" ? "#0866c6" : e.type==="CONTROL" ? "#536274" : "#9133aa";
      ctx.strokeStyle = ctx.fillStyle = color;
      ctx.lineWidth = 1.8;
      ctx.setLineDash(e.type==="RAW" ? [] : e.type==="CONTROL" ? [3,4] : [7,3]);
      const dx=Math.max(4,(x2-x1)*0.43), lift = y1===y2 ? 17 : 0;
      ctx.beginPath();
      ctx.moveTo(x1,y1);
      ctx.bezierCurveTo(x1+dx,y1-lift,x2-dx,y2-lift,x2,y2);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(x1,y1,2.5,0,Math.PI*2);
      ctx.fill();
      ctx.save();
      ctx.translate(x2,y2);
      ctx.rotate(Math.atan2(lift,dx));
      ctx.beginPath();
      ctx.moveTo(1,0); ctx.lineTo(-7,-4); ctx.lineTo(-7,4); ctx.closePath();
      ctx.fill();
      ctx.restore();
    }
    ctx.restore();
  },
  focus(item) {
    const wasOnly = byId("onlyLinks").checked;
    this.selection = item;
    this.members = this.trace(item);
    const f = item?.frame, g = item?.g;
    if (!item) byId("onlyLinks").checked = false;
    const index = f ? diagnostic.data.tasks.indexOf(f.window) : diagnostic.task;
    if (diagnostic.task !== index) {
      diagnostic.task = index;
      diagnostic.expandTask();
      diagnostic.taskInfo();
      applyFilters();
    } else if (wasOnly) applyFilters();
    this.render();
    if (f) {
      const e = g?.event || f.model;
      const lo = g ? this.path?.lo ?? this.members.first?.start ?? g.lo : f.window.start;
      const hi = g ? this.path?.hi ?? Math.max(this.members.last,g.hi) : f.window.pageEnd ?? f.window.end;
      const pad = Math.max(6,(hi-lo)*0.1);
      state.viewStart = Math.max(state.fullStart,lo-pad);
      state.viewEnd = Math.min(state.fullEnd,hi+pad);
      state.selected = e;
      state.hover = null;
      updateInspector(e);
      const row = state.rows.get(e.resource);
      if (row != null) state.scrollY = Math.max(0,Math.min(maxScrollY(),row*30-60));
    }
    drawAll();
  },
  related(e) {
    if (!this.selection) return true;
    const sel = this.selection;
    if (PipelineLevels.level(e.resource)===0)
      return (this.path?.parents ?? sel.frame.parents).has(this.graph.modelKey(e));
    const hit = this.graph.lookup(e);
    if (this.path) return hit?.g ? this.path.groups.has(hit.g) : this.path.frames.has(hit?.frame);
    return hit?.frame === sel.frame && (!sel.g || hit.g === sel.g || PipelineLevels.level(e.resource) === 0);
  },
  jumpIssue(g) {
    this.focus({frame:g.frame,g});
    const e = this.members.first;
    if (!e) {
      byId("linkDetail").append("未找到对应发射记录");
      return;
    }
    state.selected = e;
    updateInspector(e,e.start);
    const index = state.rows.get(e.resource);
    if (index != null) state.scrollY = Math.max(0,Math.min(maxScrollY(),index*30-60));
    else byId("linkDetail").append("当前筛选隐藏了这条指令");
    drawAll();
  },
  inspect(e,cycle) {
    const box = byId("linkDetail");
    box.replaceChildren();
    if (!e || !this.graph) return;
    const hit = this.graph.lookup(e,cycle);
    if (!hit) {
      if (PipelineLevels.level(e.resource) === 2) box.textContent = "没有可核验的算子映射";
      return;
    }
    const {frame:f,g,b,evidence} = hit;
    const line = text => {
      const div = document.createElement("div");
      div.textContent = text;
      box.append(div);
    };
    line(f.title+(f.rebuilt ? " · 运行时重建" : ""));
    const t = f.task;
    if (t) {
      line("本地专家 "+t.local_expert+" · 有效行 "+t.valid_rows+" · 分配起点 "+t.assignment_base);
      line("基址 X "+t.input_base+" / Y "+t.output_base+" / W "+t.weight_base+" · 缓冲 "+t.buffer);
    }
    if (g) line(g.op+" #"+g.panel+(b?.role ? " · "+b.role : "")+
      (b?.run != null ? " · run "+b.run : ""));
    for (const p of f.pages || []) line("权重绑定 "+p.binding+" · 页 "+p.page+" · Bank "+p.bank);
    const tile = b?.shape ? b : g?.tile;
    if (tile?.shape) {
      const dim = tile.shape[2] ? 3 : 2;
      line((dim===3 ? "M×N×K " : "M×N ")+tile.shape.slice(0,dim).join("×")+(dim===3 ? " · 权重 " : " · 输入 ")+tile.dtype);
      line("分块 "+tile.begin.slice(0,dim).map((x,i)=>"MNK"[i]+"["+x+","+(x+tile.extent[i])+")").join(" "));
      if (Number.isFinite(+NativePipeline.fields(f.window.detail).column_begin)) {
        const offset = +NativePipeline.fields(f.window.detail).column_begin;
        const axis = g.op === "Down" ? 2 : 1;
        if (["Gate","Up","Down","SwiGLU"].includes(g.op)) {
          const start = offset+tile.begin[axis];
          line("全局 F["+start+","+(start+tile.extent[axis])+")");
        }
      }
    }
    if (b?.instruction_id) {
      line(b.operator_id+" · "+b.instruction_id);
      if (PipelineLevels.level(e.resource)===2 && g?.instance) {
        const at = Math.min(e.end-1,Math.max(e.start,Math.floor(cycle ?? e.start)));
        line("实例 "+g.instance+"/"+b.instruction_id+"@"+at);
      }
    }
    if (evidence) line(evidence);
    box.append(this.button("定位任务",()=>this.focus({frame:f})));
    if (g) box.append(this.button("定位算子",()=>this.focus({frame:f,g})));
    if (g && (!f.transfer || g.op==="HostInput" || this.members?.first && this.selection?.g===g)) box.append(this.button("首条指令",()=>this.jumpIssue(g)));
  }
};

byId("openMap").onclick = () => byId("mapFile").click();
byId("openInstances").onclick = () => byId("instanceFile").click();
byId("clearMap").onclick = () => { linkView.reset(); tracks.setMap(null); };
for (const id of ["mapFile","instanceFile"]) byId(id).onchange = e => {
  const file = e.target.files[0];
  e.target.value = "";
  linkView.load(file,id === "instanceFile");
};
byId("treeSearch").oninput = () => linkView.render();
byId("clearLinks").onclick = () => linkView.focus(null);
byId("onlyLinks").onchange = () => tracks.refresh();
for (const id of ["depDirection","depDepth","depControl","depResource"])
  byId(id).onchange = () => linkView.focus(linkView.selection);
byId("depArrows").onchange = () => drawWave();


const diagnostic = {
  data: null, extra: [], scope: "full", task: -1, core: true, highlight: true, key: "",
  reset(events) {
    tracks.reset();
    linkView.reset();
    this.data = NativePipeline.build(events);
    this.extra = [];
    this.task = -1;
    this.key = "";
    this.core = false;
    this.highlight = true;
    byId("nativeBar").hidden = byId("diagnostics").hidden = !this.data;
    document.body.classList.toggle("native-mode", !!this.data);
    updateInspector(null);
    if (!this.data) return;
    const {tasks, invocations} = this.data;
    this.scope = invocations.length === 1 ? "inv" : "full";
    document.querySelector('[data-range="inv"]').disabled = invocations.length !== 1;
    const list = byId("taskSelect");
    list.replaceChildren(new Option("选择任务并展开", "-1"));
    const options = document.createDocumentFragment();
    tasks.forEach((t, i) => {
      const f = NativePipeline.fields(t.detail);
      options.append(new Option("组 " + f.group + " / 页 " + f.page + " / 任务 " + f.task +
        " · 专家 " + f.expert, String(i)));
    });
    list.append(options);
    list.disabled = !tasks.length;
    byId("taskCount").textContent = tasks.length + " 个任务";
    byId("coreToggle").setAttribute("aria-pressed", "false");
    byId("gapToggle").setAttribute("aria-pressed", "true");
    this.taskInfo();
  },
  expandTask() {
    const task = this.data.tasks[this.task];
    this.extra = task ? this.data.expand(task) : [];
    if (tracks.mapping) this.extra = this.extra.filter(e => e.resource !== "分析.阶段");
  },
  taskInfo() {
    const t = this.data.tasks[this.task];
    byId("prevTask").disabled = this.task < 1;
    byId("nextTask").disabled = this.task + 1 >= this.data.tasks.length;
    byId("taskReturn").hidden = !t;
    byId("taskSelect").value = String(this.task);
    const info = byId("taskDescription");
    byId("handoffs").replaceChildren();
    if (!t) {
      info.textContent = this.data.tasks.length ? "双击 MoE.Task 色块或选择任务查看阶段与交接。" : "当前文件没有 MoE.Task 记录。";
      return;
    }
    const f = NativePipeline.fields(t.detail);
    const stages = this.extra.some(e => e.resource === "分析.阶段");
    info.textContent = "Token " + f.tokens + " · " + f.valid_rows + " 行 · " + (t.end - t.start) +
      " 周期。" + (tracks.mapping ? (tracks.mapping.matchedTasks.has(t)
        ? "算子映射通过发射校验，窗口含间隔。" : "映射与发射不匹配，已跳过此任务。") : stages ? "阶段由模板推断，含等待。" : "阶段特征不完整，仅显示可辨认的信号。");
    for (const e of this.extra.filter(e => e.resource === "分析.交接").sort((x,y) => x.start - y.start)) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = NativePipeline.label(e);
      button.title = "[" + e.start + ", " + e.end + ") · 仅为时间差";
      button.onclick = () => {
        this.jump(e.start, e.end, 0.23);
        state.selected = e;
        updateInspector(e);
        drawAll();
      };
      byId("handoffs").append(button);
    }
  },
  jump(start, end, pad = 0.035) {
    this.scope = "ab";
    state.cursorA = start;
    state.cursorB = end;
    const margin = (end - start) * pad;
    state.viewStart = start - margin;
    state.viewEnd = end + margin;
    drawAll();
  },
  selectTask(index) {
    if (linkView.selection) linkView.focus(null);
    const task = this.data.tasks[index];
    this.task = task ? index : -1;
    this.expandTask();
    this.taskInfo();
    state.selected = state.hover = null;
    state.scrollY = 0;
    updateInspector(null);
    applyFilters();
    if (task) this.jump(task.start, task.end);
    else {
      this.scope = this.data.invocations.length === 1 ? "inv" : "full";
      state.cursorA = Math.round(state.fullStart + (state.fullEnd - state.fullStart) * 0.25);
      state.cursorB = Math.round(state.fullStart + (state.fullEnd - state.fullStart) * 0.75);
      fitAll();
    }
  },
  update() {
    if (!this.data) return;
    let a = state.fullStart, b = state.fullEnd;
    if (this.scope === "inv") ({start:a, end:b} = this.data.invocations[0]);
    if (this.scope === "view") {
      a = Math.max(a, Math.floor(state.viewStart));
      b = Math.min(b, Math.ceil(state.viewEnd));
    }
    if (this.scope === "ab") {
      a = Math.round(Math.min(state.cursorA, state.cursorB));
      b = Math.round(Math.max(state.cursorA, state.cursorB));
    }
    const key = this.scope + "/" + a + "/" + b;
    if (key === this.key) return;
    this.key = key;
    for (const el of document.querySelectorAll("[data-range]"))
      el.setAttribute("aria-pressed", String(el.dataset.range === this.scope));
    byId("rangeStart").value = a;
    byId("rangeEnd").value = b;
    byId("rangeEnd").setCustomValidity("");
    const s = this.data.stats(a, b);
    const metrics = byId("metrics");
    metrics.replaceChildren();
    byId("sampleCount").textContent = s ? s.sampled.toLocaleString() + " 采样周期" : "无采样";
    byId("rangeNote").textContent = s ? "左闭右开 · 按全部轨道统计" +
      (s.sampled < b - a ? " · 已排除未采样周期" : "") : "请选择有采样的非空区间";
    if (!s) return;
    const metric = (name, value, color, tip, percent = false) => {
      const line = document.createElement("div");
      const label = document.createElement("span");
      const output = document.createElement("strong");
      const bar = document.createElement("i");
      label.textContent = name;
      output.textContent = percent ? value.toFixed(3) + "%" : value.toLocaleString() + " cy";
      const pct = percent ? value : 100 * value / s.sampled;
      line.title = tip + " · " + pct.toFixed(4) + "%";
      bar.style.background = color;
      bar.style.width = Math.min(100, pct) + "%";
      line.append(label, output, bar);
      metrics.append(line);
    };
    metric("MXM 乘加利用率", s.mac, "#3572ba", "各行传播推导的 MAC 数 / 全部启用阵列峰值", true);
    metric("VXM Tile 占用率", s.vxm, "#138979", "含等待和在途工作，不代表 ALU 利用率", true);
    metric("程序装载", s.load, "#7792ae", "程序装载与预热");
    metric("专家权重未就绪", s.weight, "#d89326", "当前任务等待权重就绪，可能包含传输和准备");
    metric("VXM 等输入", s.wait, "#d96048", "至少一个 Tile 未收齐所需输入");
    metric("其中全部 Tile 等待", s.allWait, "#b94736", "所有 Tile 均有未满足的输入请求");
  }
};

for (const button of document.querySelectorAll("[data-range]")) {
  button.onclick = () => { diagnostic.scope = button.dataset.range; drawAll(); };
}
byId("rangeEnd").oninput = byId("rangeStart").oninput = () => byId("rangeEnd").setCustomValidity("");
byId("rangeForm").onsubmit = event => {
  event.preventDefault();
  const a = byId("rangeStart").valueAsNumber, b = byId("rangeEnd").valueAsNumber;
  if (!(Number.isSafeInteger(a) && Number.isSafeInteger(b) && b > a && a >= state.fullStart && b <= state.fullEnd)) {
    byId("rangeEnd").setCustomValidity("周期需在文件范围内，且结束值大于起始值");
    byId("rangeEnd").reportValidity();
    return;
  }
  diagnostic.key = "";
  diagnostic.jump(a, b, 0);
};
byId("taskSelect").onchange = e => diagnostic.selectTask(Number(e.target.value));
byId("prevTask").onclick = () => diagnostic.selectTask(diagnostic.task - 1);
byId("nextTask").onclick = () => diagnostic.selectTask(diagnostic.task + 1);
byId("taskReturn").onclick = () => diagnostic.selectTask(diagnostic.task);
byId("coreToggle").onclick = () => {
  diagnostic.core = !diagnostic.core;
  byId("coreToggle").setAttribute("aria-pressed", String(diagnostic.core));
  state.scrollY = 0;
  applyFilters();
};
byId("gapToggle").onclick = () => {
  diagnostic.highlight = !diagnostic.highlight;
  byId("gapToggle").setAttribute("aria-pressed", String(diagnostic.highlight));
  state.overviewDirty = true;
  drawAll();
};
dom.waveCanvas.addEventListener("dblclick", event => {
  const hit = hitTest(event.clientX, event.clientY);
  if (diagnostic.data && hit?.resource === "MoE.Task") {
    const index = diagnostic.data.tasks.findIndex(t => t.start === hit.start && t.end === hit.end);
    if (index >= 0) diagnostic.selectTask(index);
  } else if (diagnostic.data && hit) {
    diagnostic.jump(hit.start, hit.end, 0.15);
  }
});

function setTrace(events, fileName) {
  if (!events.length) throw new Error("CSV 中没有 schedule event");
  state.allEvents = events;
  state.query = dom.searchInput.value = "";
  state.family = dom.familyFilter.value = "ALL";
  diagnostic.reset(events);
  state.fullStart = Infinity;
  state.fullEnd = -Infinity;
  for (const event of events) {
    state.fullStart = Math.min(state.fullStart, event.start);
    state.fullEnd = Math.max(state.fullEnd, event.patternEnd);
  }
  state.fileName = fileName;
  state.cursorA = state.fullStart + (state.fullEnd - state.fullStart) * 0.25;
  state.cursorB = state.fullStart + (state.fullEnd - state.fullStart) * 0.75;
  state.selected = null;
  state.scrollY = 0;
  applyFilters();
  fitAll();
  dom.fileName.textContent = fileName;
  const fullSpan = Math.ceil(state.fullEnd - state.fullStart);
  dom.traceSummary.textContent =
    `${events.length.toLocaleString()} events · ${fullSpan.toLocaleString()} cycles`;
  const logicalCount = events.reduce(
    (total, event) => total + event.logicalCount, 0);
  dom.traceSummary.textContent = `${events.length.toLocaleString()} patterns / `
    + `${logicalCount.toLocaleString()} events / `
    + `${fullSpan.toLocaleString()} cycles`;
  dom.interactionState.textContent = "Loaded";
}

function applyFilters() {
  const query = state.query.trim().toLowerCase();
  const source = state.allEvents.concat(diagnostic.extra, tracks.mapping?.events || []);
  const queries = tracks.queries.map(q => q.value.trim().toLowerCase());
  tracks.toggles.forEach((button,i) => {
    button.setAttribute("aria-pressed", String(tracks.enabled.has(i)));
    button.dataset.filtered = String(!!queries[i]);
  });
  byId("coreToggle").setAttribute("aria-pressed", String(diagnostic.core));
  const core = diagnostic.data && diagnostic.core && state.family === "ALL" && !query;
  const matches = (e, q) => !q || e.resource.toLowerCase().includes(q) ||
    (diagnostic.data && NativePipeline.label(e).toLowerCase().includes(q)) ||
    e.detail.toLowerCase().includes(q) || String(e.start).includes(q) || String(e.end).includes(q);
  const filtered = source.filter(e => {
    const i = PipelineLevels.level(e.resource);
    if (linkView.members && byId("onlyLinks").checked && !linkView.members.selected.has(e)) return false;
    return tracks.enabled.has(i) && (state.family === "ALL" || resourceFamily(e.resource) === state.family)
      && (!core || i === 1 || queries[i] || NativePipeline.isCore(e.resource))
      && matches(e, query) && matches(e, queries[i]);
  });
  const layout = PipelineLevels.layout(filtered, tracks.enabled, tracks.folded,
    (a,b) => (core && NativePipeline.rank(a) - NativePipeline.rank(b))
      || compareTuple(resourceOrder(a), resourceOrder(b)));
  tracks.headers = layout.headers;
  state.resources = layout.resources;
  state.events = filtered.filter(e => !tracks.folded.has(PipelineLevels.level(e.resource)));
  state.rows = new Map(state.resources.map((resource, index) => [resource, index]));
  state.groups = new Map(state.resources.map((resource) => [
    resource,
    { events: [], prefixMaxEnd: [] },
  ]));
  for (const event of state.events) state.groups.get(event.resource).events.push(event);
  for (const group of state.groups.values()) {
    group.events.sort((a, b) => a.start - b.start || a.patternEnd - b.patternEnd);
    let maxEnd = -Infinity;
    group.prefixMaxEnd = group.events.map((event) => {
      maxEnd = Math.max(maxEnd, event.patternEnd);
      return maxEnd;
    });
  }
  state.overviewDirty = true;
  state.scrollY = Math.min(state.scrollY, maxScrollY());
  buildLabels();
  drawAll();
  dom.interactionState.textContent = "Ready";
}

function fitAll() {
  const padding = Math.max(1, (state.fullEnd - state.fullStart) * 0.015);
  state.viewStart = state.fullStart - padding;
  state.viewEnd = state.fullEnd + padding;
  drawAll();
}

function zoomAt(factor, anchorCycle, deferred = false) {
  const span = state.viewEnd - state.viewStart;
  const fullSpan = Math.max(1, state.fullEnd - state.fullStart);
  const newSpan = Math.min(fullSpan * 2.5, Math.max(4, span * factor));
  const ratio = (anchorCycle - state.viewStart) / span;
  state.viewStart = anchorCycle - newSpan * ratio;
  state.viewEnd = state.viewStart + newSpan;
  clampViewport();
  if (deferred) requestDrawAll();
  else drawAll();
}

function panCycles(delta, deferred = false) {
  state.viewStart += delta;
  state.viewEnd += delta;
  clampViewport();
  if (deferred) requestDrawAll();
  else drawAll();
}

function clampViewport() {
  const span = state.viewEnd - state.viewStart;
  const min = state.fullStart - span * 0.1;
  const max = state.fullEnd + span * 0.1;
  if (state.viewStart < min) {
    state.viewStart = min;
    state.viewEnd = min + span;
  }
  if (state.viewEnd > max) {
    state.viewEnd = max;
    state.viewStart = max - span;
  }
}

function maxScrollY() {
  return Math.max(0, state.resources.length * 30 - dom.canvasViewport.clientHeight);
}

function buildLabels() {
  dom.resourceLabels.replaceChildren();
  state.resources.forEach((resource, index) => {
    const header = tracks.headers.get(resource);
    const label = document.createElement(header ? "button" : "div");
    label.className = "resource-label";
    label.style.top = `${index * 30 - state.scrollY}px`;
    if (header) {
      const {i, count} = header, closed = tracks.folded.has(i);
      label.type = "button";
      label.classList.add("level-header");
      label.setAttribute("aria-expanded", String(!closed));
      label.textContent = (closed ? "▸ " : "▾ ") + "L" + i + " " + PipelineLevels.names[i] + " · " + count;
      label.onclick = () => {
        if (closed) tracks.folded.delete(i);
        else tracks.folded.add(i);
        tracks.refresh(false);
      };
      dom.resourceLabels.append(label);
      return;
    }
    label.textContent = resource === "分析.阶段" ? "算子阶段（推断）" : resource;
    if (diagnostic.data && NativePipeline.colors[resource])
      label.style.borderLeft = "3px solid " + NativePipeline.colors[resource];
    label.title = resource;
    dom.resourceLabels.append(label);
  });
}

function resizeCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.round(rect.width * dpr));
  const height = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const context = canvas.getContext("2d");
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { context, width: rect.width, height: rect.height, dpr };
}

function cycleToX(cycle, width) {
  return ((cycle - state.viewStart) / (state.viewEnd - state.viewStart)) * width;
}

function xToCycle(x, width) {
  return state.viewStart + (x / width) * (state.viewEnd - state.viewStart);
}

function niceStep(span, targetTicks) {
  const rough = span / targetTicks;
  const exponent = 10 ** Math.floor(Math.log10(Math.max(rough, 1e-9)));
  const fraction = rough / exponent;
  const nice = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 5 ? 5 : 10;
  return nice * exponent;
}

function drawRuler() {
  const { context, width, height } = resizeCanvas(dom.rulerCanvas);
  context.clearRect(0, 0, width, height);
  context.fillStyle = "#f3f6f7";
  context.fillRect(0, 0, width, height);
  const span = state.viewEnd - state.viewStart;
  const step = niceStep(span, Math.max(3, Math.floor(width / 110)));
  const first = Math.ceil(state.viewStart / step) * step;
  context.strokeStyle = "#aeb9be";
  context.fillStyle = "#526068";
  context.font = '10px "Segoe UI", sans-serif';
  context.textAlign = "center";
  for (let cycle = first; cycle <= state.viewEnd; cycle += step) {
    const x = cycleToX(cycle, width);
    context.beginPath();
    context.moveTo(x + 0.5, height - 7);
    context.lineTo(x + 0.5, height);
    context.stroke();
    const tick = (Math.round(cycle) || 0).toLocaleString();
    const half = context.measureText(tick).width / 2 + 2;
    if (x >= half && x <= width - half) context.fillText(tick, x, 12);
  }
}

function patternVisibleSegments(pattern, viewStart, viewEnd) {
  const duration = pattern.end - pattern.start;
  const segments = [];
  let total = 0;
  for (let outer = 0; outer < pattern.outerCount; outer += 1) {
    const outerStart = pattern.start + outer * pattern.outerInterval;
    // A singleton inner axis still needs viewport clipping. Counting every
    // outer instance can trigger LOD sampling even when zoomed in, dropping
    // real compute blocks and making a continuous stream look idle.
    const outerEnd = outerStart
      + (pattern.innerCount - 1) * pattern.innerInterval + duration;
    if (outerEnd < viewStart || outerStart > viewEnd) continue;
    let first = pattern.innerCount === 1 ? 0
      : Math.ceil((viewStart - duration - outerStart) / pattern.innerInterval);
    let last = pattern.innerCount === 1 ? 0
      : Math.floor((viewEnd - outerStart) / pattern.innerInterval);
    first = Math.max(0, first);
    last = Math.min(pattern.innerCount - 1, last);
    if (pattern.skipFirst && outer === 0 && first === 0) first = 1;
    if (last < first) continue;
    const count = last - first + 1;
    segments.push({outer, first, count, offset: total});
    total += count;
  }
  return {pattern, segments, total};
}

function adjustInducedDetail(detail, induction, delta) {
  if (!delta) return detail;
  const update = (expression) => detail.replace(expression,
    (match, prefix, value) => `${prefix}${Number(value) + delta}`);
  if (induction === "mem_address") return update(/(\baddr=)(-?\d+)/);
  if (induction === "mxm_weight_column") return update(/(\bcolumn=)(-?\d+)/);
  if (induction === "mxm_accumulator_address") return update(/(\bacc=)(-?\d+)/);
  return detail;
}

function materializePatternInstance(info, rank) {
  let segment = info.segments[0];
  for (const candidate of info.segments) {
    if (rank < candidate.offset + candidate.count) {
      segment = candidate;
      break;
    }
  }
  const inner = segment.first + rank - segment.offset;
  const {pattern} = info;
  const start = pattern.start
    + segment.outer * pattern.outerInterval
    + inner * pattern.innerInterval;
  const delta = pattern.baseDelta
    + segment.outer * pattern.outerStride
    + inner * pattern.innerStride;
  return {
    id: `${pattern.id}:${segment.outer}:${inner}`,
    start,
    end: start + pattern.end - pattern.start,
    resource: pattern.resource,
    detail: adjustInducedDetail(pattern.detail, pattern.induction, delta),
    patternRef: pattern,
    ordinal: segment.outer * pattern.innerCount + inner - (pattern.skipFirst ? 1 : 0),
  };
}

function visibleEvents() {
  const topRow = Math.max(0, Math.floor(state.scrollY / 30));
  const bottomRow = Math.min(
    state.resources.length - 1,
    topRow + Math.ceil(dom.canvasViewport.clientHeight / 30) + 1);
  const visible = [];
  let total = 0;
  let sampled = false;
  const visibleRows = Math.max(1, bottomRow - topRow + 1);
  const perRowBudget = Math.max(300, Math.floor(18_000 / visibleRows));
  for (let row = topRow; row <= bottomRow; row += 1) {
    const group = state.groups.get(state.resources[row]);
    if (!group) continue;
    const first = lowerBound(group.prefixMaxEnd, state.viewStart);
    const last = upperBoundEvents(group.events, state.viewEnd);
    const infos = [];
    let rowTotal = 0;
    for (let index = first; index < last; index += 1) {
      const pattern = group.events[index];
      if (pattern.patternEnd < state.viewStart) continue;
      const info = patternVisibleSegments(
        pattern, state.viewStart, state.viewEnd);
      if (!info.total) continue;
      info.offset = rowTotal;
      rowTotal += info.total;
      infos.push(info);
    }
    total += rowTotal;
    const stride = Math.max(1, Math.ceil(rowTotal / perRowBudget));
    if (stride > 1) sampled = true;
    let nextRank = 0;
    for (const info of infos) {
      while (nextRank < info.offset + info.total) {
        if (nextRank >= info.offset)
          visible.push(materializePatternInstance(info, nextRank - info.offset));
        nextRank += stride;
      }
    }
  }
  return {events: visible, total, sampled};
}

function lowerBound(values, target) {
  let low = 0;
  let high = values.length;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if (values[middle] < target) low = middle + 1;
    else high = middle;
  }
  return low;
}

function upperBoundEvents(events, target) {
  let low = 0;
  let high = events.length;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if (events[middle].start <= target) low = middle + 1;
    else high = middle;
  }
  return low;
}

function drawWave() {
  const { context, width, height } = resizeCanvas(dom.waveCanvas);
  context.clearRect(0, 0, width, height);
  context.fillStyle = "#ffffff";
  context.fillRect(0, 0, width, height);
  const firstRow = Math.floor(state.scrollY / 30);
  const offset = -(state.scrollY % 30);
  const rowCount = Math.ceil(height / 30) + 1;
  for (let local = 0; local < rowCount; local += 1) {
    const y = offset + local * 30;
    context.fillStyle = tracks.headers.has(state.resources[firstRow + local]) ? "#eef4f7" :
      (firstRow + local) % 2 ? "#f8fafb" : "#ffffff";
    context.fillRect(0, y, width, 30);
    context.strokeStyle = "#e5e9eb";
    context.beginPath();
    context.moveTo(0, Math.round(y + 29.5));
    context.lineTo(width, Math.round(y + 29.5));
    context.stroke();
  }
  if (diagnostic.data && diagnostic.scope === "ab") {
    const a = cycleToX(state.cursorA, width), b = cycleToX(state.cursorB, width);
    context.fillStyle = "rgba(26,139,129,.055)";
    context.fillRect(Math.min(a,b), 0, Math.abs(b-a), height);
  }
  drawGrid(context, width, height);
  const visible = visibleEvents();
  if (diagnostic.data && diagnostic.highlight) {
    context.save();
    context.globalAlpha = 0.10;
    for (const e of visible.events) {
      if (!["ICU.ImemLoadWait","MoE.WeightPending","VXM.InputWait","分析.收尾"].includes(e.resource)) continue;
      const x = cycleToX(e.start, width);
      context.fillStyle = NativePipeline.colors[e.resource];
      context.fillRect(x, 0, Math.max(1,cycleToX(e.end, width) - x), height);
    }
    context.restore();
  }
  const selected = state.selected;
  let top;
  for (const event of visible.events) {
    if (selected && (selected.id === event.id || selected.id === event.patternRef?.id ||
        (!selected.id && selected.resource === event.resource && selected.start === event.start)) &&
        (!byId("onlyLinks").checked || linkView.related(event))) {
      top = event;
      continue;
    }
    if (!linkView.selection || linkView.related(event)) drawEvent(context,width,event);
    else if (!byId("onlyLinks").checked) {
      context.save();
      context.globalAlpha = 0.13;
      const row = state.rows.get(event.resource);
      context.fillStyle = eventColor(event);
      context.fillRect(cycleToX(event.start,width),row*30-state.scrollY+5,
        Math.max(2,cycleToX(event.end,width)-cycleToX(event.start,width)),20);
      context.restore();
    }
  }
  if (top) drawEvent(context,width,top);
  linkView.drawEdges(context,width,height,visible.events);
  drawCursor(context, width, height, state.cursorA, "#167a72", "A");
  drawCursor(context, width, height, state.cursorB, "#c45055", "B");
  dom.visibleReadout.textContent = byId("onlyLinks").checked
    ? "只看关联" + (visible.sampled ? " · LOD" : "") : visible.sampled
    ? `${visible.total.toLocaleString()} visible · LOD ${visible.events.length.toLocaleString()}`
    : `${visible.total.toLocaleString()} visible events`;
  dom.emptyState.hidden = state.resources.length !== 0;
  if (!dom.emptyState.hidden) {
    dom.emptyState.textContent = diagnostic.data && diagnostic.task < 0 &&
      (tracks.enabled.has(1) || tracks.enabled.has(4))
      ? "当前筛选无事件。选择专家任务可查看推断阶段与交接，或导入算子映射。"
      : "当前筛选条件下没有事件";
  }
}

function drawGrid(context, width, height) {
  const span = state.viewEnd - state.viewStart;
  const step = niceStep(span, Math.max(3, Math.floor(width / 110)));
  const first = Math.ceil(state.viewStart / step) * step;
  context.strokeStyle = "#e1e6e8";
  context.lineWidth = 1;
  for (let cycle = first; cycle <= state.viewEnd; cycle += step) {
    const x = Math.round(cycleToX(cycle, width)) + 0.5;
    context.beginPath();
    context.moveTo(x, 0);
    context.lineTo(x, height);
    context.stroke();
  }
}

function drawEvent(context, width, event) {
  const row = state.rows.get(event.resource);
  const y = row * 30 - state.scrollY + 5;
  const x1 = cycleToX(event.start, width);
  const x2 = cycleToX(event.end, width);
  const eventWidth = Math.max(2, x2 - x1);
  const selected = state.selected?.id === event.id;
  const hovered = state.hover?.id === event.id;
  context.fillStyle = eventColor(event);
  context.globalAlpha = selected ? 1 : hovered ? 0.94 : 0.84;
  context.fillRect(x1, y, eventWidth, 20);
  context.globalAlpha = 1;
  context.strokeStyle = selected ? "#152228" : "rgba(18, 31, 37, 0.28)";
  context.lineWidth = selected ? 2 : 1;
  context.strokeRect(x1 + 0.5, y + 0.5, Math.max(1, eventWidth - 1), 19);
  if (eventWidth > 38) {
    const label = (diagnostic.data ? NativePipeline.label(event) : event.detail)
      || event.resource.split(".").at(-1);
    context.save();
    context.beginPath();
    context.rect(x1 + 3, y, eventWidth - 6, 20);
    context.clip();
    context.fillStyle = "#132127";
    context.font = '10px "Segoe UI", sans-serif';
    context.textAlign = "left";
    const left = Math.max(0, x1) + 4;
    const room = Math.min(x2, width) - left - 2;
    if (room > 15) {
      const short = diagnostic.data && event.resource === "分析.交接" && context.measureText(label).width > room
        ? (event.end - event.start) + " cy" : label;
      context.fillText(short, left, y + 14, Math.max(room, context.measureText(short).width * 0.85));
    }
    context.restore();
  }
}

function drawCursor(context, width, height, cycle, color, label) {
  const x = cycleToX(cycle, width);
  if (x < -10 || x > width + 10) return;
  context.strokeStyle = color;
  context.lineWidth = 1;
  context.beginPath();
  context.moveTo(Math.round(x) + 0.5, 0);
  context.lineTo(Math.round(x) + 0.5, height);
  context.stroke();
  context.fillStyle = color;
  context.fillRect(x - 8, 0, 16, 14);
  context.fillStyle = "#fff";
  context.font = 'bold 9px "Segoe UI", sans-serif';
  context.textAlign = "center";
  context.fillText(label, x, 10);
}

function drawOverview() {
  const { context, width, height, dpr } = resizeCanvas(dom.overviewCanvas);
  context.clearRect(0, 0, width, height);
  if (!state.overviewCache
      || state.overviewCache.width !== width
      || state.overviewCache.height !== height
      || state.overviewCache.dpr !== dpr) {
    state.overviewCache = {
      canvas: document.createElement("canvas"),
      width,
      height,
      dpr,
    };
    state.overviewDirty = true;
  }
  if (state.overviewDirty) rebuildOverviewCache();
  context.drawImage(state.overviewCache.canvas, 0, 0, width, height);
  const { x: viewX, width: viewWidth } = overviewViewportGeometry(width);
  context.fillStyle = "rgba(22, 122, 114, 0.08)";
  context.fillRect(viewX, 1, viewWidth, height - 2);
  context.strokeStyle = "#167a72";
  context.lineWidth = 2;
  context.strokeRect(viewX + 1, 2, Math.max(0, viewWidth - 2), height - 4);
  if (viewWidth >= OVERVIEW_HANDLE_MIN_WIDTH) {
    const gripX = viewX + viewWidth / 2;
    context.strokeStyle = "rgba(22, 122, 114, 0.65)";
    context.lineWidth = 1;
    for (const offset of [-3, 0, 3]) {
      context.beginPath();
      context.moveTo(Math.round(gripX + offset) + 0.5, height / 2 - 5);
      context.lineTo(Math.round(gripX + offset) + 0.5, height / 2 + 5);
      context.stroke();
    }
  }
}

function overviewViewportGeometry(width) {
  const fullSpan = Math.max(1, state.fullEnd - state.fullStart);
  const center = ((state.viewStart + state.viewEnd) / 2 - state.fullStart)
    / fullSpan * width;
  const actualWidth = (state.viewEnd - state.viewStart) / fullSpan * width;
  const handleWidth = Math.min(width, Math.max(OVERVIEW_HANDLE_MIN_WIDTH, actualWidth));
  return {
    x: Math.max(0, Math.min(width - handleWidth, center - handleWidth / 2)),
    width: handleWidth,
  };
}

function rebuildOverviewCache() {
  const { canvas, width, height, dpr } = state.overviewCache;
  canvas.width = Math.max(1, Math.round(width * dpr));
  canvas.height = Math.max(1, Math.round(height * dpr));
  const context = canvas.getContext("2d");
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  context.fillStyle = "#eef2f3";
  context.fillRect(0, 0, width, height);
  const fullSpan = Math.max(1, state.fullEnd - state.fullStart);
  const resourceCount = Math.max(1, state.resources.length);
  const stride = Math.max(1, Math.ceil(state.events.length / 120_000));
  for (const [resource, group] of state.groups) {
    const row = state.rows.get(resource);
    for (let index = 0; index < group.events.length; index += stride) {
      const event = group.events[index];
      const x = ((event.start - state.fullStart) / fullSpan) * width;
      const eventWidth = Math.max(1,
        ((event.patternEnd - event.start) / fullSpan) * width);
      const y = 4 + (row / resourceCount) * (height - 8);
      context.fillStyle = eventColor(event);
      context.globalAlpha = 0.72;
      context.fillRect(x, y, eventWidth, Math.max(1, (height - 8) / resourceCount));
    }
  }
  context.globalAlpha = 1;
  state.overviewDirty = false;
}

function updateReadouts() {
  const start = Math.round(state.viewStart);
  const end = Math.round(state.viewEnd);
  dom.viewportReadout.textContent = `${start.toLocaleString()} – ${end.toLocaleString()}`;
  dom.spanReadout.textContent = `${Math.round(end - start).toLocaleString()} cycles`;
  dom.cursorAReadout.textContent = Math.round(state.cursorA).toLocaleString();
  dom.cursorBReadout.textContent = Math.round(state.cursorB).toLocaleString();
  dom.cursorDeltaReadout.textContent =
    `${Math.round(Math.abs(state.cursorB - state.cursorA)).toLocaleString()} cycles`;
}

function updateInspector(event, cycle) {
  linkView.inspect(event,cycle);
  IssueInspector.inspect(event,cycle);
  if (!event) {
    dom.detailResource.textContent = "选择一个事件";
    dom.detailCycles.textContent = "—";
    dom.detailDuration.textContent = "—";
    dom.detailText.textContent = "—";
    dom.eventColor.style.background = "#d5dde0";
    return;
  }
  dom.detailResource.textContent = event.resource;
  dom.detailCycles.textContent = `${event.start.toLocaleString()} – ${event.end.toLocaleString()}`;
  dom.detailDuration.textContent = `${(event.end - event.start).toLocaleString()} cycles`;
  const owner = linkView.graph ? "" : tracks.mapping?.owner(event);
  dom.detailText.textContent = (owner ? owner + " · " : "") +
    (PipelineLevels.level(event.resource) === 2 && event.patternRef
      ? event.detail.replace(/\s+issues=\d+$/, "") : event.detail || "—");
  dom.eventColor.style.background = eventColor(event);
}

function drawAll() {
  if (!state.allEvents.length) return;
  drawRuler();
  drawWave();
  drawOverview();
  updateReadouts();
  diagnostic.update();
}

function requestDrawAll() {
  state.drawFullPending = true;
  if (state.drawPending) return;
  state.drawPending = true;
  requestAnimationFrame(() => {
    state.drawPending = false;
    const full = state.drawFullPending;
    state.drawFullPending = false;
    if (full) drawAll();
    else drawWave();
  });
}

function requestDrawWave() {
  if (state.drawPending) return;
  state.drawPending = true;
  requestAnimationFrame(() => {
    state.drawPending = false;
    const full = state.drawFullPending;
    state.drawFullPending = false;
    if (full) drawAll();
    else drawWave();
  });
}

function hitTest(clientX, clientY) {
  const rect = dom.waveCanvas.getBoundingClientRect();
  const x = clientX - rect.left;
  const y = clientY - rect.top;
  const cycle = xToCycle(x, rect.width);
  const row = Math.floor((y + state.scrollY) / 30);
  const resource = state.resources[row];
  if (!resource) return null;
  const group = state.groups.get(resource);
  const candidates = [];
  const first = lowerBound(group.prefixMaxEnd, cycle);
  for (let index = first; index < group.events.length; index += 1) {
    const pattern = group.events[index];
    if (pattern.start > cycle) break;
    if (pattern.patternEnd < cycle) continue;
    const info = patternVisibleSegments(pattern, cycle, cycle);
    for (let rank = 0; rank < info.total; rank += 1)
      candidates.push(materializePatternInstance(info, rank));
  }
  return candidates.filter(e => e.start <= cycle && cycle < e.end &&
    (!byId("onlyLinks").checked || linkView.related(e))).sort((a, b) => (a.end - a.start) - (b.end - b.start))[0] || null;
}

function setActiveCursor(name) {
  state.activeCursor = name;
  for (const [mode, button] of [["A", dom.cursorAButton], ["B", dom.cursorBButton],
      ["locked", dom.cursorLockButton]]) {
    button.classList.toggle("active", name === mode);
    button.setAttribute("aria-pressed", String(name === mode));
  }
  dom.waveCanvas.classList.toggle("cursor-locked", name === "locked");
}

async function loadFile(file, gzip = null) {
  if (!file) return;
  disposeCsvWorker(state.loadWorker);
  state.loadWorker = null;
  const patterns = [];
  try {
    dom.interactionState.textContent = "Streaming 0%";
    const worker = createCsvWorker();
    state.loadWorker = worker;
    await new Promise((resolve, reject) => {
      worker.onmessage = ({data}) => {
        if (data.type === "batch") {
          patterns.push(...data.patterns);
        } else if (data.type === "progress") {
          const percent = Math.min(100,
            Math.floor(data.loaded / Math.max(1, data.size) * 100));
          dom.interactionState.textContent = `Streaming ${percent}%`;
        } else if (data.type === "done") {
          resolve();
        } else if (data.type === "error") {
          reject(new Error(data.message));
        }
      };
      worker.onerror = (event) => reject(
        new Error(event.message || "CSV worker failed"));
      worker.postMessage({file, gzip});
    });
    disposeCsvWorker(worker);
    state.loadWorker = null;
    dom.interactionState.textContent = "Indexing";
    setTrace(patterns, file.name);
  } catch (error) {
    disposeCsvWorker(state.loadWorker);
    state.loadWorker = null;
    dom.interactionState.textContent = error.message;
  } finally {
    dom.fileInput.value = "";
  }
}

dom.fileInput.addEventListener("change", () => loadFile(dom.fileInput.files[0]));
dom.fitButton.addEventListener("click", () => {
  if (diagnostic.data) diagnostic.selectTask(-1);
  else fitAll();
});
dom.zoomInButton.addEventListener("click", () =>
  zoomAt(0.65, (state.viewStart + state.viewEnd) / 2));
dom.zoomOutButton.addEventListener("click", () =>
  zoomAt(1.5, (state.viewStart + state.viewEnd) / 2));
dom.cursorAButton.addEventListener("click", () => setActiveCursor("A"));
dom.cursorBButton.addEventListener("click", () => setActiveCursor("B"));
dom.cursorLockButton.addEventListener("click", () => setActiveCursor("locked"));
dom.familyFilter.addEventListener("change", () => {
  state.family = dom.familyFilter.value;
  state.scrollY = 0;
  applyFilters();
});
dom.searchInput.addEventListener("input", () => {
  state.query = dom.searchInput.value;
  clearTimeout(state.filterTimer);
  dom.interactionState.textContent = "Filtering";
  state.filterTimer = setTimeout(applyFilters, 180);
});

dom.waveCanvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  const rect = dom.waveCanvas.getBoundingClientRect();
  if (event.shiftKey) {
    panCycles(event.deltaY * (state.viewEnd - state.viewStart) / rect.width, true);
  } else if (event.altKey || event.ctrlKey || event.metaKey) {
    state.scrollY = Math.max(0, Math.min(maxScrollY(), state.scrollY + event.deltaY));
    buildLabels();
    requestDrawWave();
  } else {
    const anchor = xToCycle(event.clientX - rect.left, rect.width);
    zoomAt(Math.exp(event.deltaY * 0.0015), anchor, true);
  }
}, { passive: false });

dom.resourceLabels.addEventListener("wheel", (event) => {
  event.preventDefault();
  state.scrollY = Math.max(0, Math.min(maxScrollY(), state.scrollY + event.deltaY));
  buildLabels();
  requestDrawWave();
}, { passive: false });

dom.waveCanvas.addEventListener("contextmenu", event => {
  const hit = hitTest(event.clientX,event.clientY);
  if (!hit || PipelineLevels.level(hit.resource) !== 2) return;
  event.preventDefault();
  const rect = dom.waveCanvas.getBoundingClientRect();
  state.selected = hit;
  updateInspector(hit,xToCycle(event.clientX - rect.left,rect.width));
  drawAll();
  IssueInspector.open();
});

dom.waveCanvas.addEventListener("pointerdown", (event) => {
  if (event.button !== 0) return;
  dom.waveCanvas.setPointerCapture(event.pointerId);
  state.drag = {
    x: event.clientX,
    viewStart: state.viewStart,
    viewEnd: state.viewEnd,
    moved: false,
  };
  dom.waveCanvas.classList.add("panning");
});

dom.waveCanvas.addEventListener("pointermove", (event) => {
  const hit = hitTest(event.clientX, event.clientY);
  state.hover = hit;
  if (state.drag) {
    const rect = dom.waveCanvas.getBoundingClientRect();
    const pixels = event.clientX - state.drag.x;
    if (Math.abs(pixels) > 2) state.drag.moved = true;
    const delta = -pixels * (state.drag.viewEnd - state.drag.viewStart) / rect.width;
    state.viewStart = state.drag.viewStart + delta;
    state.viewEnd = state.drag.viewEnd + delta;
    clampViewport();
    dom.interactionState.textContent = "Panning";
  } else {
    dom.interactionState.textContent = hit
      ? `${hit.resource} · ${hit.start}–${hit.end}`
      : "Ready";
  }
  requestDrawAll();
});

dom.waveCanvas.addEventListener("pointerup", (event) => {
  if (state.drag && !state.drag.moved) {
    const rect = dom.waveCanvas.getBoundingClientRect();
    const x = xToCycle(event.clientX - rect.left, rect.width);
    const cycle = Math.max(state.fullStart, Math.min(state.fullEnd, Math.round(x)));
    const hit = hitTest(event.clientX, event.clientY);
    const operator = hit?.resource.startsWith("Operator.") && linkView.graph?.lookup(hit);
    if (operator?.g) linkView.focus(operator);
    else {
      if (state.activeCursor === "A") state.cursorA = cycle;
      else if (state.activeCursor === "B") state.cursorB = cycle;
      state.selected = hit;
      updateInspector(state.selected, x);
    }
  }
  state.drag = null;
  dom.waveCanvas.classList.remove("panning");
  dom.interactionState.textContent = "Ready";
  drawAll();
});

dom.waveCanvas.addEventListener("pointerleave", () => {
  if (!state.drag) {
    state.hover = null;
    requestDrawWave();
  }
});

function beginOverviewDrag(event) {
  const rect = dom.overviewCanvas.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const handle = overviewViewportGeometry(rect.width);
  if (x < handle.x || x > handle.x + handle.width) {
    const center = state.fullStart
      + Math.max(0, Math.min(1, x / rect.width)) * (state.fullEnd - state.fullStart);
    const span = state.viewEnd - state.viewStart;
    state.viewStart = center - span / 2;
    state.viewEnd = center + span / 2;
    clampViewport();
  }
  dom.overviewCanvas.setPointerCapture(event.pointerId);
  state.overviewDrag = { x: event.clientX };
  dom.overviewCanvas.classList.add("panning");
  dom.interactionState.textContent = "Overview panning";
  drawAll();
}

dom.overviewCanvas.addEventListener("pointerdown", beginOverviewDrag);

dom.overviewCanvas.addEventListener("pointermove", (event) => {
  if (!state.overviewDrag) return;
  const rect = dom.overviewCanvas.getBoundingClientRect();
  const pixels = event.clientX - state.overviewDrag.x;
  const fineFactor = event.shiftKey ? OVERVIEW_FINE_PAN_FACTOR : 1;
  const cycles = pixels / rect.width
    * (state.fullEnd - state.fullStart) * fineFactor;
  state.overviewDrag.x = event.clientX;
  panCycles(cycles, true);
});

function endOverviewDrag(event) {
  if (!state.overviewDrag) return;
  state.overviewDrag = null;
  if (dom.overviewCanvas.hasPointerCapture(event.pointerId)) {
    dom.overviewCanvas.releasePointerCapture(event.pointerId);
  }
  dom.overviewCanvas.classList.remove("panning");
  dom.interactionState.textContent = "Ready";
  drawAll();
}

dom.overviewCanvas.addEventListener("pointerup", endOverviewDrag);
dom.overviewCanvas.addEventListener("pointercancel", endOverviewDrag);

dom.overviewCanvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  const rect = dom.overviewCanvas.getBoundingClientRect();
  const wheelDelta = Math.abs(event.deltaX) > Math.abs(event.deltaY)
    ? event.deltaX
    : event.deltaY;
  const fineFactor = event.shiftKey ? OVERVIEW_FINE_PAN_FACTOR : 1;
  panCycles(wheelDelta * (state.viewEnd - state.viewStart)
    / rect.width * fineFactor, true);
}, { passive: false });

dom.overviewCanvas.addEventListener("keydown", (event) => {
  if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
  event.preventDefault();
  const direction = event.key === "ArrowLeft" ? -1 : 1;
  const step = (state.viewEnd - state.viewStart)
    * (event.shiftKey ? 0.02 : 0.1);
  panCycles(direction * step);
});

document.body.addEventListener("dragover", (event) => {
  event.preventDefault();
  dom.canvasViewport.classList.add("dragging");
});
document.body.addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) dom.canvasViewport.classList.remove("dragging");
});
document.body.addEventListener("drop", (event) => {
  event.preventDefault();
  dom.canvasViewport.classList.remove("dragging");
  loadFile(event.dataTransfer.files[0]);
});

window.addEventListener("resize", () => {
  state.overviewDirty = true;
  state.scrollY = Math.min(state.scrollY, maxScrollY());
  buildLabels();
  drawAll();
});

IssueInspector.setup();
setTrace(parseCsv(SAMPLE_CSV), "sample_trace.csv");

const pageParams = new URLSearchParams(window.location.search);
const csvUrl = pageParams.get("csv");
if (csvUrl) {
  const name = csvUrl.split("/").filter(Boolean).pop() || "runtime.csv";
  dom.interactionState.textContent = "Fetching runtime CSV";
  fetch(csvUrl, {cache: "no-store"})
    .then((response) => {
      if (!response.ok)
        throw new Error(`CSV fetch failed: ${response.status}`);
      return response.blob();
    })
    .then((blob) => loadFile(new File([blob], name, {type: "text/csv"})))
    .then(() => {
      const family = pageParams.get("family");
      if ([...dom.familyFilter.options].some((option) => option.value === family)) {
        state.family = family;
        dom.familyFilter.value = family;
        state.scrollY = 0;
        applyFilters();
      }
      const start = Number(pageParams.get("start"));
      const end = Number(pageParams.get("end"));
      if (pageParams.has("start") && pageParams.has("end")
          && Number.isFinite(start) && Number.isFinite(end) && end > start) {
        state.viewStart = start;
        state.viewEnd = end;
        drawAll();
      }
    })
    .catch((error) => {
      dom.interactionState.textContent = error.message;
    });
}

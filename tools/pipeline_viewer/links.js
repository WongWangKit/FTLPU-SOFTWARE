"use strict";

// Index ownership by physical launch and macro identity. A time intersection
// alone never establishes a dependency. Keep repeated records compressed.
const PipelineLinks = (() => {
  const fields = NativePipeline.fields;
  const modelKey = e => [e.resource,e.start,e.end].join("/");
  const nodeKey = b => b.op + "/" + b.panel;
  const isTask = f => f.scope.startsWith("task/");
  const endOf = f => f.window.pageEnd ?? f.window.end;
  function build(mapping, data, patterns) {
    const frames = [...mapping.frames], byModel = new Map(), byOperator = new Map();
    const byKind = new Map();
    const geometry = fields(patterns.find(p=>p.resource==="Trace.Sampled")?.detail || "");
    const receivers = [], combine = new Set();
    for (const p of patterns) {
      if (!/^C2C\.[EW]\.RX$/.test(p.resource) && p.resource !== "VXM.Command") continue;
      if (!p.issueData || (p.resource==="VXM.Command" && !p.issueData.includes("params=combine"))) continue;
      const info = patternVisibleSegments(p,p.start,p.patternEnd);
      for (let i=0; i<info.total; i++) {
        const e = materializePatternInstance(info,i), r = InstructionTrace.decode(e).f;
        if (r.params === "combine") combine.add(e.start);
        else if (r.target_slice != null) receivers.push({e,r});
      }
    }
    const add = (m,k,x) => {
      if (!m.has(k)) m.set(k, []);
      m.get(k).push(x);
    };
    const single = (resource,start,end,detail,id) => ({resource,start,end,detail,id,
      patternEnd:end,logicalCount:1,pattern:"single",innerCount:1,outerCount:1,
      innerInterval:0,outerInterval:0,baseDelta:0,innerStride:0,outerStride:0,induction:"none"});
    for (const p of patterns) {
      if (!/^C2C\.(HostInput|HostOutput|Output)$/.test(p.resource)) continue;
      const info = patternVisibleSegments(p,p.start,p.patternEnd);
      for (let i = 0; i < info.total; i++) {
        const w = materializePatternInstance(info,i);
        const op = p.resource.split(".")[1];
        const g = {op,panel:0,start:w.start,end:w.end,event:single("Operator."+op,w.start,w.end,
          op+" · Runtime 传输 · "+w.detail,"map-"+mapping.events.length)};
        mapping.events.push(g.event);
        frames.push({scope:"transfer/"+frames.length,window:w,origin:w.start,groups:new Map([[op,g]]),
          pending:[],bindings:[],transfer:true});
      }
    }
    const rcus = data.runs("RCU.Command",-Infinity,Infinity);
    const executions = data.runs("RCU.Execute",-Infinity,Infinity);
    const packets = ["Transpose","Permute"].flatMap(type => ["E","W"].flatMap(side =>
      data.runs("SXM."+side+"."+type,-Infinity,Infinity).map(x => ({...x,type}))));
    function related(a, b, f, apply) {
      let lo = 0, hi = a.length;
      while (lo < hi) {
        const mid = (lo+hi) >>> 1;
        if (a[mid].start < f.window.start) lo = mid+1; else hi = mid;
      }
      for (; lo < a.length && a[lo].start < b; ++lo) apply(a[lo]);
    }
    packets.sort((a,b)=>a.start-b.start);
    for (const f of frames) {
      const w = f.window, kind = f.scope.split("/")[0], meta = fields(w.detail);
      // For standalone blocks the matcher sees only the native launch span.
      // MEM can start earlier and drain later. Adjacent block origins bound it.
      if (kind === "block") {
        w.start = Math.max(w.invocation.start,f.origin);
        w.end = w.invocation.end;
      }
      if (f.transfer) f.receivers = receivers.filter(x=>x.e.start>=w.start && x.e.end<=w.end);
      const resource = {task:"MoE.Task",page:"MoE.Page",router:"MoE.Router",block:"Session.Invocation"}[kind] || w.resource;
      f.model = {...(w.invocation || w),resource,end:w.invocation?.end ?? endOf(f)};
      f.title = kind === "block" ? "程序块 "+f.scope.split("/")[1] :
        f.transfer ? resource+" · "+(meta.role || meta.value || "") :
        (isTask(f) ? "组 "+meta.group+" 页 "+meta.page+" · " : "") + NativePipeline.label(f.model);
      add(byKind,kind,f);
      add(byModel,modelKey(f.model),f);
      f.lanes = new Map();
      f.records = new Map();
      f.controls = new Map();
      for (const p of f.pending) {
        add(f.lanes,p.r.resource,p);
        p.g.tile ||= p.r;
      }
      for (const b of f.bindings) {
        const key = [b.resource,b.resource === "MEM" ? b.queue : "",b.record].join("/");
        add(f.records,key,b);
      }
      function groupFor(b, start, end) {
        const key = nodeKey(b);
        if (!f.groups.has(key)) {
          const ev = single("Operator."+b.op,start,end,b.op+" · 指令窗口 · "+f.scope+" · "+w.detail,
            "map-"+mapping.events.length);
          mapping.events.push(ev);
          f.groups.set(key,{op:b.op,panel:b.panel,event:ev,start,end});
        }
        const g = f.groups.get(key);
        g.event.start = g.start = Math.min(g.start,start);
        g.event.patternEnd = g.event.end = g.end = Math.max(g.end,end);
        return g;
      }
      if (kind === "page" || kind === "router") {
        related(rcus,endOf(f),f,x=>{
          const r = fields(x.detail), b = f.records.get("RCU//"+r.descriptor)?.[0];
          if (!b || !x.detail.startsWith("ROUTE_"+(b.op === "TopK" ? "SELECT" : b.op.toUpperCase()))) return;
          const g = groupFor(b,x.start,x.end);
          f.controls.set(x.start,{g,b});
          f.controls.set("instance/"+r.instance,{g,b});
        });
        related(executions,endOf(f),f,x=>{
          const c = f.controls.get("instance/"+fields(x.detail).instance);
          if (c && x.detail.startsWith("ROUTE_"+(c.g.op==="TopK" ? "SELECT" : c.g.op.toUpperCase())))
            c.g.execute = x;
        });
        related(packets,w.end,f,x=>{
          const list = f.records.get(x.type+"//"+fields(x.detail).pc);
          if (list?.length === 1) groupFor(list[0],x.start,x.end);
        });
      }
      for (const g of f.groups.values()) {
        g.frame = f;
        g.lo = g.start;
        g.hi = g.end;
        byOperator.set(g.event.id,g);
      }
      for (const b of f.bindings) {
        const g = f.groups.get(nodeKey(b));
        if (g && b.resource === "MEM") g.lo = Math.min(g.lo, f.origin+b.start);
      }
    }
    for (const list of byKind.values()) list.sort((a,b)=>a.window.start-b.window.start);
    const blocks = byKind.get("block") || [];
    for (let i = 1; i < blocks.length; ++i) {
      const p = blocks[i-1].window;
      p.end = Math.min(p.end,blocks[i].window.start);
    }
    function candidates(t) {
      const a = [];
      for (const list of byKind.values()) {
        let lo = 0, hi = list.length;
        while (lo < hi) {
          const mid = (lo+hi) >>> 1;
          if (list[mid].window.start <= t) lo = mid+1; else hi = mid;
        }
        if (lo && t < endOf(list[lo-1])) a.push(list[lo-1]);
      }
      return a;
    }
    function stripe(b, index) {
      const axis = b.op === "Down" || b.op === "Restore" ? 1 : 2;
      if (!Number.isInteger(index) || !b.extent || b.extent[axis] <= 32 ||
          index < 0 || 32*index >= b.extent[axis]) return b;
      const begin = [...b.begin], extent = [...b.extent];
      begin[axis] += index*32;
      extent[axis] = 32;
      return {...b,begin,extent};
    }
    function launch(f,lane,t) {
      const a = f.lanes.get(lane);
      if (!a) return;
      const p = a.find(p=>p.start<=t && t<p.end && (t-p.start)%p.r.interval===0);
      if (!p) return;
      const load = isTask(f) && f.lanes.get(lane.replace(/\.[^.]+$/,".Load"))?.find(x=>x.g===p.g);
      const b = load?.n > 1 ? stripe(p.r,Math.floor((t-load.start)/load.r.interval)) : p.r;
      return {g:p.g,b,evidence:"发射序列匹配"};
    }
    function lookup(e,cycle=e.start) {
      const lane = e.resource, level = PipelineLevels.level(lane);
      if (level === 0) {
        const list = byModel.get(modelKey(e));
        return list?.length === 1 ? {frame:list[0]} : null;
      }
      if (level === 1) {
        const g = byOperator.get((e.patternRef || e).id);
        return g ? {frame:g.frame,g,b:g.tile} : null;
      }
      const t = Math.max(e.start,Math.min(e.end-1,Math.floor(cycle ?? e.start)));
      const hits = [];
      for (const f of candidates(t)) {
        let hit;
        if (lane.endsWith(".WriteSync") && f.transfer) {
          const r = fields(e.detail);
          const rx = f.receivers.filter(x=>x.r.target_slice===r.slice && x.r.bank===r.bank &&
            "W"+x.r.fabric_stream===r.stream && x.e.resource.split(".")[1]===lane.split(".")[1]);
          if (rx.length === 1) hit = {g:f.groups.values().next().value,evidence:"RX 目标、Bank 与数据流匹配"};
        } else if (lane.startsWith("MEM.")) {
          if (f.transfer || !e.patternRef) continue;
          const r = InstructionTrace.decode(e,t-e.start).f;
          const list = f.records.get(["MEM",r.queue_index,r.pc].join("/"));
          const b = list?.find(x=>x.start === +r.template_start && f.origin+x.start <= t);
          const g = b && f.groups.get(nodeKey(b));
          if (g) {
            const dt = t - f.origin - b.start;
            const outer = +r.template_outer > 1 ? Math.floor(dt/+r.template_period) : 0;
            const rem = dt - outer*(+r.template_period || 0);
            if (outer >= +r.template_outer || rem % +r.template_interval ||
                rem >= +r.template_inner * +r.template_interval) continue;
            hit = {g,b:isTask(f) && +r.template_outer > 1 ? stripe(b,outer) : b,
              evidence:"物理队列、PC、模板起点匹配"};
          }
        } else if (lane.startsWith("SXM.")) {
          const list = f.records.get(lane.split(".").at(-1)+"//"+fields(e.detail).pc)
            ?.filter(x=>x.queue === (lane.startsWith("SXM.W.") ? 1 : 0));
          const b = list?.length === 1 ? list[0] : null;
          const g = b && f.groups.get(nodeKey(b));
          if (g && t < f.window.end) hit = {g,b,evidence:"页内 SXM 队列与 PC 匹配"};
        } else if (/^C2C\.[EW]\./.test(lane) && f.transfer) {
          hit = {g:f.groups.values().next().value,evidence:"Runtime 传输窗口推导"};
        } else if (lane === "RCU.Command" || lane === "RCU.Execute") {
          const c = f.controls.get(lane === "RCU.Command" ? e.start : "instance/"+fields(e.detail).instance);
          if (c) hit = {...c,evidence:lane === "RCU.Command" ? "描述符及操作码匹配" : "RCU 实例匹配"};
        } else if (lane === "VXM.Configure" && e.end-e.start===1) {
          const p = launch(f,"VXM.Command",e.start-1);
          if (p) hit = {...p,evidence:"推导 · Command 后 1 周期加载 SL0"};
          else if (combine.has(e.start-1) && f.groups.has("Combine/0"))
            hit = {g:f.groups.get("Combine/0"),evidence:"推导 · Combine 发射后 1 周期加载 SL0"};
        } else if (lane.endsWith(".MAC")) {
          // The trace shifts each row pulse by one cycle to column zero.
          // Use this program's configured row hop and reject ambiguous waves.
          const possible = [];
          const n = f.computeHop ? Math.min(128,+geometry.rows) : 1;
          for (let i=0; i<n; i++) {
            const delay = 1+i*(f.computeHop || 0);
            const p = launch(f,lane.replace(/\.MAC$/,".Compute"),e.start-delay);
            if (p) possible.push({...p,evidence:"推导 · Compute 后 "+delay+" 周期进入第 "+i+" 行首列"});
          }
          if (possible.length===1 && e.end-e.start===+geometry.columns) hit=possible[0];
        } else if (level === 2) {
          hit = launch(f,lane,t);
          if (!hit && lane === "VXM.Command" && e.patternRef && InstructionTrace.decode(e).f.params === "combine") {
            const g = f.groups.get("Combine/0");
            if (g && t >= g.start) hit = {g,evidence:"Combine 控制器推导"};
          }
        }
        if (hit) hits.push({...hit,frame:f});
      }
      return hits.length === 1 ? hits[0] : null;
    }
    frames.sort((a,b)=>a.window.start-b.window.start);
    // Model containment is independent of data flow. Include enclosing
    // invocation/page lanes without selecting their other operators.
    const pages = data.runs("MoE.Page",-Infinity,Infinity);
    for (const f of frames) {
      const parents = new Map();
      const remember = (resource,w)=>parents.set(modelKey({...w,resource}),resource);
      remember(f.model.resource,f.model);
      const contains = w=>w.start<=f.window.start && endOf(f)<=w.end;
      const inv = data.invocations.find(contains);
      if (inv) remember("Session.Invocation",inv);
      if (isTask(f)) {
        const meta = fields(f.window.detail);
        const page = pages.find(w=>{
          if (!contains(w)) return false;
          const p = fields(w.detail);
          return p.group===meta.group && p.page===meta.page;
        });
        if (page) remember("MoE.Page",page);
      }
      f.parents = parents;
    }
    // Only visit repetitions inside the selected execution, on demand.
    function members({frame,g,groups}) {
      const selected = new Set();
      const w = frame.window, lo = w.start, hi = endOf(frame);
      let first = null, last = 0;
      for (const p of patterns) {
        if (p.start >= hi || p.patternEnd <= lo) continue;
        if (PipelineLevels.level(p.resource)===0 && p.start <= lo && p.patternEnd >= hi &&
            [...frame.parents.values()].includes(p.resource)) {
          selected.add(p);
          continue;
        }
        if (!/^(MEM|MXM|VXM|RCU|C2C|SXM)\./.test(p.resource)) continue;
        const info = patternVisibleSegments(p,lo,hi);
        for (let i=0; i<info.total; i++) {
          const e = materializePatternInstance(info,i);
          if (e.start < lo || e.start >= hi) continue;
          const hit = lookup(e);
          if (hit?.frame !== frame || (groups ? !groups.has(hit.g) : g && hit.g !== g)) continue;
          selected.add(p);
          if (PipelineLevels.level(p.resource) === 2 && (!first || e.start < first.start)) first = e;
          last = Math.max(last,e.end);
        }
      }
      for (const child of frame.groups.values()) if (groups ? groups.has(child) : !g || child===g) selected.add(child.event);
      return {selected,first,last};
    }
    const deps = typeof PipelineDependencies === "undefined" ? null :
      PipelineDependencies.build(frames,data,patterns,lookup);
    return {frames,lookup,members,deps,modelKey};
  }
  return {build};
})();

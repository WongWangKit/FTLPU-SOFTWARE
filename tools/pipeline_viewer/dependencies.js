"use strict";

// Operators are dynamic instances. A template or a physical address alone
// is never sufficient evidence of data flow.
const PipelineDependencies = (() => {
  const append = (map,key,item) => {
    if (!map.has(key)) map.set(key,[]);
    map.get(key).push(item);
  };
  const key = g => g.frame.scope+"/"+g.op+"/"+g.panel;
  const task = f => f.scope.startsWith("task/");
  const pair = (a,b) => a.event.id+":"+b.event.id;
  function compatible(a,b,role) {
    if (a === b) return true;
    if (a.inv !== b.inv || a.origin > b.origin && role !== "expert_output") return false;
    if (a.scope.startsWith("router/")) return true;
    if (a.scope.startsWith("block/")) return a.window.invocation === b.window.invocation;
    if (a.meta.group == null || a.meta.group !== b.meta.group) return false;
    if (role === "partial") {
      const x = a.task, y = b.task;
      return x && y && x.page+1 === y.page &&
        ["expert","local_expert","tokens","output_base","valid_rows","assignment_base"]
          .every(k=>x[k] === y[k]);
    }
    return a.meta.page === b.meta.page && !(task(a) && task(b));
  }
  function build(frames,data,patterns,lookup) {
    if (!frames.some(f=>f.incoming)) return null;
    const nodes = new Map(), incoming = new Map(), outgoing = new Map(), raw = new Map();
    const edges = [], resources = new Map();
    const add = edge => {
      edges.push(edge);
      append(incoming,edge.to,edge);
      append(outgoing,edge.from,edge);
      if (edge.tensor) raw.set(pair(edge.from,edge.to),edge);
      return edge;
    };
    for (const f of frames) {
      if (!f.incoming) continue;
      f.meta = NativePipeline.fields(f.window.detail);
      f.inv = data.invocations.findIndex(x=>x.start<=f.window.start && f.window.start<x.end);
      for (const g of f.groups.values()) {
        g.instance = [f.inv,f.meta.group ?? "-",f.meta.page ?? "-",f.meta.task ?? "-",f.origin,key(g)].join("/");
        append(nodes,key(g),g);
      }
    }
    for (const list of nodes.values()) for (const to of list) {
      const f = to.frame;
      const specs = [...(f.incoming.get(key(to)) || [])];
      // A rebuilt resident template omits the once-per-invocation router.
      if (f.rebuilt) for (const e of f.globalIncoming?.get(key(to)) || [])
        if (e.producer_id.startsWith("router/") && !specs.some(x=>x.producer_id===e.producer_id)) specs.push(e);
      for (const spec of specs) {
        const local = spec.producer_id.startsWith(f.scope+"/");
        const sources = local ? [f.groups.get(spec.producer_id.slice(f.scope.length+1))].filter(Boolean)
          : (nodes.get(spec.producer_id) || []).filter(g=>compatible(g.frame,f,spec.role));
        if (sources.length !== 1 && spec.role !== "expert_output") continue;
        for (const from of sources) {
          // Commands may be queued before their operands exist (RCU Select,
          // VXM). Static tensor flow does not impose an issue ordering.
          add({from,to,type:spec.type,role:spec.role,tensor:spec.tensor_id && from.instance+"/out",
            evidence:"Compiler",count:0});
        }
      }
    }

    // Group the lines by relationship, retaining individual byte planes,
    // K stripes and accumulator slots for navigation.
    function record(x,y,type,role,version) {
      if (!x?.g || !y?.g || x.t >= y.t) return;
      let edge = type === "RAW" && raw.get(pair(x.g,y.g));
      const same = x.g.frame === y.g.frame;
      if (!edge && !same && !(x.g.frame.scope.startsWith("block/") &&
          x.g.frame.window.invocation === y.g.frame.window.invocation)) return;
      if (!edge && type === "RAW" && x.g !== y.g) return;
      if (edge && ((role==="accumulator") !== (edge.role==="accumulator"))) return;
      if (edge && role==="SRAM" && ["gate","up","activation","partial"].includes(edge.role) &&
          (x.b?.role!=="result" || y.b?.role!==edge.role)) return;
      if (!edge) {
        const k = [pair(x.g,y.g),role,type].join("/");
        edge = resources.get(k);
        if (!edge) {
          edge = add({from:x.g,to:y.g,type,role,evidence:"Derived",count:0});
          resources.set(k,edge);
        }
      }
      if (!edge.count) {
        edge.samples = [];
        edge.sample = 0;
        edge.evidence = edge.tensor ? "Compiler + Derived" : "Derived";
      }
      const sample = {source:x,target:y,version};
      edge.samples.push(sample);
      if (!edge.count++) Object.assign(edge,sample);
    }
    // Lazy, bounded expansion. Never treat a partial scan as a valid version history.
    let indexed = false, warning = "";
    function index() {
      if (indexed) return;
      indexed = true;
      const spans = [];
      let total = 0;
      for (const p of patterns) {
        if (!/^(MEM\.[EW]\.(Read|Write)|MXM\.[EW]\d+\.(Load|Compute|Backend))$/.test(p.resource)) continue;
        const info = patternVisibleSegments(p,p.start,p.patternEnd);
        total += info.total * (InstructionTrace.metadata(p).count || 1);
        if (total > 500000) {
          warning = "超过 50 万次发射，仅显示编译依赖";
          return;
        }
        for (let i=0;i<info.total;i++) spans.push(materializePatternInstance(info,i));
      }
      const mem = new Map(), buffers = new Map(), slots = new Map(), queues = new Map();
      // Merge concurrent spans beat by beat, including unknown writes as barriers.
      const active = [];
      spans.sort((a,b)=>a.start-b.start);
      let cursor = 0;
      while (cursor < spans.length || active.length) {
        const t = active.length ? active[0].next : spans[cursor].start;
        while (cursor < spans.length && spans[cursor].start === t) {
          const event = spans[cursor++], m = InstructionTrace.metadata(event.patternRef);
          active.push({event,next:t,end:t+(m.canExpand ? m.count : 1)});
        }
        const batch = [];
        for (let i=0;i<active.length;) {
          const s = active[i], e = s.event;
          const {f} = InstructionTrace.decode(e,t-e.start);
          const hit = lookup(e,t);
          const x = {t,g:hit?.g,b:hit?.b,lane:e.resource,observed:f.evidence==="observed" || f.action==="macro_issue"};
          if (x.g && x.b?.instruction_id) x.id = x.g.instance+"/"+x.b.instruction_id+"@"+t;
          if (e.resource.startsWith("MEM.")) {
            const k = [e.resource.split(".")[1],f.slice,f.bank,f.addr].join("/");
            if (f.addr != null) batch.push({x,k,write:f.operation==="write"});
            else if (e.resource.endsWith(".Write")) mem.clear();
          } else {
            const unit = e.resource.split(".")[1];
            const k = unit+"/buf"+f.buffer;
            if (e.resource.endsWith(".Load")) {
              buffers.set(k,{x,v:(buffers.get(k)?.v || 0)+1});
            } else if (e.resource.endsWith(".Compute")) {
              const load = buffers.get(k);
              if (load && f.buffer != null) record(load.x,x,"RAW","weight",k+" v"+load.v);
              append(queues,unit,x);
            } else {
              const compute = queues.get(unit)?.shift();
              if (compute?.g === x.g) record(compute,x,"RAW","compute",unit+" FIFO");
              const a = unit+"/acc"+f.acc, prev = slots.get(a);
              if (f.acc != null && prev && ["AccStore","AccOut"].includes(f.op))
                record(prev.x,x,"RAW","accumulator",a+" v"+prev.v);
              if (["Store","AccStore"].includes(f.op)) slots.set(a,{x,v:(prev?.v || 0)+1});
              else if (f.op !== "DirectOut") slots.set(a,{x:null,v:prev?.v || 0});
            }
          }
          if (++s.next === s.end) active.splice(i,1); else ++i;
        }
        const writes = new Set(batch.filter(r=>r.write).map(r=>r.k));
        for (const {x,k,write} of batch) {
          const prev = mem.get(k);
          if (write) {
            if (prev?.time === t) { prev.x=null; continue; }
            const v = (prev?.v || 0)+1;
            if (prev) {
              record(prev.x,x,"WAW","SRAM",k+" v"+prev.v+"→"+v);
              for (const r of prev.readers.values()) record(r,x,"WAR","SRAM",k+" v"+prev.v+"→"+v);
            }
            mem.set(k,{time:t,x,v,readers:new Map()});
          } else if (!writes.has(k) && x.g) {
            const state = prev || {v:0,readers:new Map()};
            record(state.x,x,"RAW","SRAM",k+" v"+state.v);
            state.readers.set(x.g,x);
            mem.set(k,state);
          }
        }
      }
    }
    function trace(root,{direction="both",depth=1,control=false,resource=false}={}) {
      index();
      const groups = new Set([root]), selected = new Set();
      function walk(map,field) {
        const seen = new Set([root]), queue = [[root,0]];
        for (const [g,d] of queue) {
          for (const edge of map.get(g) || []) {
            if (edge.type === "CONTROL" ? !control : edge.type !== "RAW" && !resource) continue;
            const next = edge[field];
            if (next!==g && d>=depth) continue;
            selected.add(edge);
            groups.add(next);
            if (!seen.has(next)) {
              seen.add(next);
              queue.push([next,d+1]);
            }
          }
        }
      }
      if (direction==="self") {
        for (const e of incoming.get(root) || [])
          if (e.from===root && (e.type==="RAW" || resource)) selected.add(e);
      }
      if (direction==="up" || direction==="both") walk(incoming,"from");
      if (direction==="down" || direction==="both") walk(outgoing,"to");
      return {groups,edges:[...selected],warning};
    }
    function select(edge,index) {
      if (!Number.isInteger(index) || !edge.samples?.[index]) return;
      edge.sample = index;
      Object.assign(edge,edge.samples[index]);
    }
    return {trace,edges,select};
  }
  return {build};
})();

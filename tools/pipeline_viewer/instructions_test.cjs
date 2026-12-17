// Run with Node 18+. Feed the same CSV parser and pattern materializer as the browser.
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");
const {Readable} = require("node:stream");
const read = name => fs.readFileSync(path.join(__dirname,name),"utf8");
const app = read("app.js");
const part = (a,b) => app.slice(app.indexOf("function " + a),app.indexOf("function " + b));
const api = vm.runInNewContext([part("patternVisibleSegments(","visibleEvents("),
  read("native.js"), read("layers.js"), read("instructions.js"), read("dependencies.js"), read("links.js"),
  "({trace:InstructionTrace, model:NativePipeline, levels:PipelineLevels, links:PipelineLinks})"].join("\n"));
const {trace} = api;
async function load(name) {
  const patterns = [];
  let done = false;
  const worker = {postMessage(m) {
    if (m.type === "error") throw Error(m.message);
    if (m.type === "batch") patterns.push(...m.patterns);
    if (m.type === "done") done = true;
  }};
  vm.runInNewContext(part("csvWorkerMain(","createCsvWorker(") + "csvWorkerMain();",
    {self:worker, TextDecoder});
  const file = path.resolve(__dirname,name);
  await worker.onmessage({data:{file:{size:fs.statSync(file).size,
    stream:()=>Readable.toWeb(fs.createReadStream(file))}}});
  assert.ok(done);
  return patterns;
}
async function main() {
  const patterns = await load("moe-2token.instructions.csv");
  const old = await load("moe-2token.pipeline.csv");
  const mem = (rows,cycle) => trace.onCycle(rows,cycle).find(r =>
    r.event.resource==="MEM.E.Read" && r.f.slice==="0" && r.f.bank==="1" && r.f.pc==="0");
  const start = mem(patterns,30425);
  assert.deepEqual([start.count,start.total,start.f.addr,start.f.delay3],[32,64,"64","1"]);
  assert.equal(trace.addressStep(start),1);
  assert.equal(trace.decode(start.event,31).f.addr,"95");
  assert.equal(mem(old,30425).count,32);
  assert.equal(mem(old,30425).f.addr,undefined);
  assert.equal(mem(patterns,30457),undefined);
  const second = trace.adjacent(patterns,mem(patterns,30456),1);
  assert.equal(second.cycle,35418);
  assert.equal(second.f.addr,"64");
  assert.equal(trace.adjacent(patterns,second,-1).cycle,30456);
  assert.equal(trace.adjacent(patterns,start,1).cycle,30426);
  assert.ok(trace.onCycle(patterns,30425).length > 1);
  const bad = {...start.event.patternRef,issueData:"addr=5"};
  assert.equal(trace.decode({...start.event,patternRef:bad}).canExpand,false);
  const one = (t,name) => trace.onCycle(patterns,t).find(r => r.event.resource===name);
  const sxm = one(9684,"SXM.W.Transpose");
  assert.equal(sxm.count,1);
  assert.equal(sxm.event.end-sxm.event.start,19);
  assert.equal(one(9685,"SXM.W.Transpose"),undefined);
  assert.equal(sxm.f.src,"E0,E1");
  assert.equal(one(14728,"MXM.E0.Compute").f.activation_stream,"E8");
  assert.equal(one(14751,"MXM.E0.Backend").f.op,"DirectOut");
  assert.equal(one(14952,"VXM.Command").f.chain,"8");
  assert.equal(one(15064,"VXM.Command").f.chain,"2");
  assert.equal(one(36106,"VXM.Command").f.params,"combine");
  assert.equal(api.levels.level("ICU.ControlWait"),3);
  assert.equal(api.levels.level("ICU.Control"),2);
  assert.equal(api.levels.level("VXM.CommandBusy"),3);
  const model = api.model.build(patterns);
  const map = api.levels.parse(JSON.parse(read("moe-2token.operators.json")));
  assert.equal(api.levels.match(map,model,api.model.fields).matchedTasks.size,6);
  assert.equal(model.stats(56,36305).sampled,36249);
  const compiled = JSON.parse(read("moe-2token.v2.operators.json"));
  const runtime = JSON.parse(read("moe-2token.instances.json"));
  const bind = (m,t) => api.levels.match(api.levels.parse(m,t),model,api.model.fields);
  const before = bind(compiled);
  assert.equal(before.skipped[0],"page/0");
  const mapped = bind(compiled,runtime);
  assert.equal(mapped.skipped.length,0);
  assert.equal(mapped.matchedTasks.size,6);
  assert.equal(mapped.matched,10);
  const graph = api.links.build(mapped,model,patterns);
  const lookup = (t,r) => graph.lookup(one(t,r).event,t);
  const gate = graph.lookup(start.event,30456);
  assert.deepEqual([gate.g.op,gate.b.role,gate.frame.task.expert,gate.frame.task.tokens],
                   ["Gate","weight",51,"1"]);
  assert.deepEqual([...gate.b.extent],[1,32,32]);
  assert.deepEqual([gate.frame.task.weight_base,gate.frame.task.buffer],[64,0]);
  assert.equal(graph.lookup(second.event).frame.task.expert,53);
  assert.equal(graph.lookup(gate.g.event).g,gate.g);
  const members = graph.members(gate);
  assert.equal(members.first.start,30425);
  assert.ok(members.selected.has(gate.g.event));
  assert.ok(!members.selected.has(gate.frame.groups.get("Up/0").event));
  assert.equal(graph.lookup({resource:"MXM.E0.MAC",start:14738,end:14742}).g.op,"Gate");
  assert.equal(graph.lookup({resource:"VXM.Configure",start:36107,end:36108}).g.op,"Combine");
  assert.equal(lookup(46,"MEM.E.WriteSync").g.op,"HostInput");
  assert.equal(graph.lookup(gate.frame.model).frame,gate.frame);
  assert.equal(lookup(9684,"SXM.W.Transpose").g.op,"ScorePack");
  assert.equal(lookup(9762,"SXM.W.Permute").g.op,"ScorePack");
  assert.equal(lookup(9433,"RCU.Command").g.op,"TopK");
  assert.equal(lookup(10289,"RCU.Command").g.op,"Dispatch");
  assert.equal(lookup(36106,"VXM.Command").g.op,"Combine");
  assert.equal(lookup(0,"C2C.E.DMA").g.op,"HostInput");
  assert.equal(lookup(14728,"MXM.E0.Compute").g.op,"Gate");
  assert.equal(lookup(14952,"VXM.Command").g.op,"SwiGLU");
  assert.equal(graph.lookup({resource:"MXM.E0.MAC",start:14729,end:14733}).g.op,"Gate");
  assert.equal(graph.lookup({resource:"VXM.Configure",start:14953,end:14954}).g.op,"SwiGLU");
  assert.equal(graph.lookup({resource:"VXM.InputWait",start:14956,end:14957}),null);
  assert.equal(graph.lookup({...start.event,detail:start.event.detail.replace("pc=0","pc=999")}),null);
  assert.throws(()=>bind(compiled,{...runtime,program_id:"0"}));
  const wrong = structuredClone(runtime);
  wrong.tasks[0].expert++;
  assert.throws(()=>bind(compiled,wrong));
  assert.throws(()=>api.levels.parse({...compiled,bindings:compiled.bindings.concat(compiled.bindings[0])}));
  assert.equal(graph.deps,null);
  const v3 = JSON.parse(read("moe-2token.v3.operators.json"));
  const live = JSON.parse(read("moe-2token.v3.instances.json"));
  const badID = structuredClone(v3);
  badID.bindings[0].instruction_id = badID.runs[0].instruction_id;
  assert.throws(()=>bind(badID,live),/标识/);
  const badTensor = structuredClone(v3);
  badTensor.dependencies.find(x=>x.type==="RAW").tensor_id = "missing";
  assert.throws(()=>bind(badTensor,live),/张量/);
  const current = api.links.build(bind(v3,live),model,patterns);
  const task = current.frames.find(f=>f.task?.task===5);
  assert.deepEqual([...task.parents.values()].sort(),["MoE.Page","MoE.Task","Session.Invocation"]);
  const sw = task.groups.get("SwiGLU/0");
  const {trace:walk} = current.deps;
  const traced = walk(sw), inputs = traced.edges.filter(e=>e.to===sw && e.from!==sw);
  assert.equal(traced.groups.size,4);
  assert.equal(inputs.length,2);
  for (const edge of inputs) {
    assert.equal(edge.from.frame,task);
    assert.equal(edge.source.t,edge.role==="gate"?30521:30665);
    assert.equal(edge.target.t,30748); // VXM command is earlier than both operands' reads.
    assert.equal(edge.target.lane,"MEM.E.Read");
    assert.equal(edge.count,2);
    assert.match(edge.version,/^E\/(40|42)\/0\/200 v5$/);
    assert.match(edge.tensor,/task\/0\/(Gate|Up)\/0\/out$/);
    assert.ok(edge.source.id && edge.target.id);
  }
  const gateInput = inputs.find(e=>e.role==="gate");
  current.deps.select(gateInput,1);
  assert.match(gateInput.version,/^E\/41\/0\/200 v5$/);
  current.deps.select(gateInput,0);
  assert.ok(walk(sw,{direction:"self"}).edges.every(e=>e.from===sw && e.to===sw));
  const names = opts=>Array.from(walk(sw,opts).groups,g=>g.op).sort().join(",");
  assert.equal(names({direction:"self"}),"SwiGLU");
  assert.equal(names({direction:"up"}),"Gate,SwiGLU,Up");
  assert.equal(names({direction:"down",depth:2}),"Combine,Down,SwiGLU");
  assert.equal(names({direction:"up",control:true,depth:2}),"Dispatch,Gate,SwiGLU,Up");
  // Bidirectional walks never turn around at a sibling's shared consumer.
  const all = walk(sw,{depth:Infinity,control:true});
  assert.ok([...all.groups].every(g=>!g.frame.task || g.frame===task));
  assert.ok([...all.groups].some(g=>g.frame.scope==="router/0"));
  const topK = [...all.groups].find(g=>g.op==="TopK" && g.frame.scope==="page/0");
  assert.equal(topK.start,9433);
  assert.equal(topK.execute.start,9995);
  const weight = traced.edges.find(e=>e.from.op==="Gate" && e.role==="weight");
  assert.equal(weight.source.lane,"MXM.E0.Load");
  assert.equal(weight.target.lane,"MXM.E0.Compute");
  const six = current.frames.find(f=>f.task?.task===6).groups.get("SwiGLU/0");
  const next = walk(six).edges.find(e=>e.role==="gate");
  assert.notEqual(next.tensor,inputs.find(e=>e.role==="gate").tensor);
  assert.match(next.version,/ v6$/);
  const summary = api.model.build(old);
  const legacy = api.links.build(api.levels.match(api.levels.parse(v3,live),summary,api.model.fields),summary,old);
  const legacySw = legacy.frames.find(f=>f.task?.task===5).groups.get("SwiGLU/0");
  assert.equal(legacy.deps.trace(legacySw).edges.find(e=>e.role==="gate").evidence,"Compiler");
  console.log("v3 graph, dynamic ownership, versioning, direction, depth and summary fallback passed");
  // Optional real H64/F288, one-token, two-page MoE integration fixture.
  if (process.argv[2]) {
    const dir = path.resolve(process.argv[2]);
    const csv = await load(path.join(dir,"pipeline.csv"));
    const runtime = JSON.parse(fs.readFileSync(path.join(dir,"instances.json")));
    const map = JSON.parse(fs.readFileSync(process.argv[3] || path.join(dir,"moe.ftlpu.operators.json")));
    const data = api.model.build(csv);
    const build = t=>api.links.build(api.levels.match(api.levels.parse(map,t),data,api.model.fields),data,csv);
    const wide = build(runtime);
    const restores = wide.frames.filter(f=>f.task?.page===1).map(f=>f.groups.get("Restore/1"));
    assert.equal(restores.length,3);
    for (const root of restores) {
      const view = wide.deps.trace(root);
      const prev = view.edges.filter(e=>e.role==="partial");
      assert.equal(prev.length,1);
      assert.equal(prev[0].from.panel,7);
      assert.equal(prev[0].from.frame.task.page,0);
      assert.equal(prev[0].from.frame.task.expert,root.frame.task.expert);
      assert.equal(prev[0].count,4);
      assert.equal(view.edges.find(e=>e.role==="accumulator").count,2);
      const gate = prev[0].from.frame.groups.get("Gate/0");
      const ops = wide.deps.trace(gate);
      assert.ok(ops.edges.some(e=>e.role==="accumulator" && e.from===gate && e.to===gate));
      assert.ok(ops.edges.every(e=>e.type==="RAW"));
      const hazards = wide.deps.trace(gate,{resource:true,depth:2});
      for (const type of ["WAR","WAW"]) assert.ok(hazards.edges.some(e=>e.type===type));
    }
    const mismatch = structuredClone(runtime);
    mismatch.tasks.find(t=>t.page===1).output_base += 1;
    const broken = build(mismatch);
    assert.equal(broken.deps.edges.filter(e=>e.role==="partial").length,2);
    console.log("Two-page partial sums, accumulator stripes, resource edges and mismatched assignments passed");
  }
  console.log("Task, operator, queue, tensor, instance, hardware and mismatch tests passed");
  console.log("Instruction expansion, legacy summary, PC navigation, native decodes and mapping passed");
}
main().catch(e=>{console.error(e);process.exitCode=1;});

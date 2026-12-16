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
  read("native.js"), read("layers.js"), read("instructions.js"), read("links.js"),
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
  const file = path.join(__dirname,name);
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
  console.log("Task, operator, queue, tensor, instance, hardware and mismatch tests passed");
  console.log("Instruction expansion, legacy summary, PC navigation, native decodes and mapping passed");
}
main().catch(e=>{console.error(e);process.exitCode=1;});

// Run with Node 18+ from any directory.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const {Readable} = require("node:stream");
const path = require("node:path");

async function main() {
  const src = fs.readFileSync(path.join(__dirname, "app.js"), "utf8");
  const part = (a, b) => src.slice(src.indexOf("function " + a), src.indexOf("function " + b));
  const csv = path.join(__dirname, "moe-2token.pipeline.csv");
  const patterns = [];
  let complete = false;
  const worker = {postMessage(m) {
    if (m.type === "error") throw Error(m.message);
    if (m.type === "batch") patterns.push(...m.patterns);
    if (m.type === "done") complete = true;
  }};
  vm.runInNewContext(part("csvWorkerMain(", "createCsvWorker(") + "csvWorkerMain();",
    {self:worker, TextDecoder});
  await worker.onmessage({data:{file:{size:fs.statSync(csv).size,
    stream:()=>Readable.toWeb(fs.createReadStream(csv))}}});
  assert.ok(complete);
  const model = vm.runInNewContext(part("patternVisibleSegments(", "adjustInducedDetail(") +
    fs.readFileSync(path.join(__dirname, "native.js"), "utf8") + "\nNativePipeline;");
  assert.equal(model.build([]), null);
  const data = model.build(patterns);
  const {start, end} = data.invocations[0];
  const s = data.stats(start, end);
  assert.deepEqual([s.sampled,s.weight,s.load,s.wait,s.allWait],[36249,21174,6953,600,504]);
  assert.equal(s.mac.toFixed(6),"0.035863");
  assert.equal(s.vxm.toFixed(6),"2.311788");
  assert.equal(data.stats(14731,14953).mac.toFixed(6),"0.422297");
  assert.equal(data.stats(36305,36373),null);
  assert.equal(data.tasks.length,6);
  for (const task of data.tasks) {
    const rows = data.expand(task);
    const phases = rows.filter(r=>r.resource==="分析.阶段");
    assert.equal(phases.map(model.label).join(","),"Gate,Up,SwiGLU,Down");
    assert.equal(rows.filter(r=>r.resource==="分析.交接").map(r=>r.end-r.start).join(","),"95,118");
    assert.equal(data.stats(task.start,task.end).wait,96);
  }
  assert.ok(!data.expand({...data.tasks[0],end:14953}).some(r=>r.resource==="分析.阶段"));
  const layers = vm.runInNewContext(fs.readFileSync(path.join(__dirname,"layers.js"),"utf8") +
    "\nPipelineLevels;");
  const map = JSON.parse(fs.readFileSync(path.join(__dirname,"moe-2token.operators.json"),"utf8"));
  const mapped = layers.match(layers.parse(map), data, model.fields);
  console.log("Mapped tasks, windows",mapped.matchedTasks.size,mapped.events.length);
  assert.equal(mapped.matchedTasks.size,6);
  assert.equal(mapped.events.length,27);
  assert.equal(mapped.events.filter(e => e.resource === "Operator.Router").length,3);
  assert.match(mapped.owner({resource:"MXM.E0.Compute", start:14728}),/^Gate /);
  assert.match(mapped.owner({resource:"VXM.Command", start:14952}),/^SwiGLU /);
  assert.equal(mapped.owner({resource:"MXM.E0.MAC", start:14728}),"");
  assert.equal(mapped.events.find(e => e.resource === "Operator.Gate").end,14752);
  assert.throws(() => layers.parse({schema:"invalid"}));
  map.runs.find(r => r.op === "Up").start++;
  assert.equal(layers.match(layers.parse(map), data, model.fields).matchedTasks.size,0);
  assert.equal(mapped.skipped.join(","),"page/0");
  // Two standalone native blocks with a variable program-load gap.
  const blockMap = layers.parse({schema:map.schema,runs:[0,1].map(block => ({
    scope:"block",block,op:block ? "Down" : "Gate",panel:0,resource:"MXM.W0.Compute",
    run:0,start:112,count:2,interval:32,per_token:false}))});
  const starts = [201,233,999,1031];
  const sequence = {tasks:[],invocations:[{start:0,end:1100,detail:""}],
    runs:(name,a,b) => name !== "MXM.W0.Compute" ? [] : starts.filter(x => x >= a && x < b)
      .map(start => ({start,end:start+1}))};
  assert.equal(layers.match(blockMap,sequence,model.fields).events.length,2);
  const tiled = {schema:map.schema, runs:[0,1].flatMap(block => [0,1].map(panel => ({
    scope:"block",block,op:block ? "Down" : "Gate",panel,resource:"MXM.W0.Compute",
    run:0,start:112+32*panel,count:1,interval:1,per_token:false})))};
  assert.equal(layers.match(layers.parse(tiled),sequence,model.fields).events.length,4);
  for (const change of [{start:112},{resource:"MXM.W0.Load"},{per_token:true}]) {
    const invalid = structuredClone(tiled);
    Object.assign(invalid.runs[1],change);
    assert.throws(() => layers.parse(invalid));
  }
  starts.pop();
  assert.equal(layers.match(blockMap,sequence,model.fields).events.length,0);
  const all = patterns.concat(mapped.events, data.expand(data.tasks[0]));
  const counts = [0,0,0,0,0];
  for (const r of new Set(patterns.map(p => p.resource))) {
    const level = layers.level(r);
    if (level >= 0) ++counts[level];
  }
  assert.deepEqual(counts,[6,0,21,23,0]);
  assert.equal(layers.level("VXM.Command"),2);
  assert.equal(layers.level("VXM.Execute"),3);
  assert.equal(layers.level("SXM.W.Permute"),2);
  assert.equal(layers.level("分析.交接"),4);
  const {resources,headers} = layers.layout(all,new Set([1,2,3]),new Set([2]));
  assert.equal(headers.size,3);
  assert.ok(resources.includes("Operator.Gate") && resources.includes("VXM.Input"));
  assert.ok(!resources.includes("VXM.Command") && !resources.includes("MoE.Task"));
  assert.deepEqual([s.sampled,s.load],[36249,6953]);
  console.log("Native CSV, mapping, five levels, task signatures and handoffs passed");
}
main().catch(e=>{console.error(e);process.exitCode=1;});

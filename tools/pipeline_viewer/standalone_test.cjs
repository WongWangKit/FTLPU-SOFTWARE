// Exercise the same CSV worker for local files and embedded gzip streams.
// Run with Node 20 or newer. An optional argument checks a real trace too.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const {createHash} = require("node:crypto");
const {gzipSync} = require("node:zlib");
const source = fs.readFileSync(`${__dirname}/app.js`, "utf8");
const begin = source.indexOf("function csvWorkerMain()");
const end = source.indexOf("function createCsvWorker()", begin);
assert(begin >= 0 && end > begin);

async function parse(data) {
  const hash = createHash("sha256");
  let rows = 0, events = 0, last = 0, completed = false;
  const worker = {
    postMessage(message) {
      if (message.type === "error") throw new Error(message.message);
      if (message.type === "batch") {
        for (const r of message.patterns) {
          assert.equal(r.id, rows++);
          events += r.logicalCount;
          last = Math.max(last, r.patternEnd);
          hash.update(JSON.stringify(r));
        }
      }
      if (message.type === "done") {
        assert.equal(message.patternCount, rows);
        completed = true;
      }
    },
  };
  vm.runInNewContext(source.slice(begin, end) + "\ncsvWorkerMain();",
    {self: worker, TextDecoder, Response, DecompressionStream});
  await worker.onmessage({data});
  assert(completed);
  return {rows, events, last, digest: hash.digest("hex")};
}

async function compare(buf) {
  const plain = await parse({file:new Blob([buf])});
  const gzip = gzipSync(buf);
  const file = {name:"capture.csv", size:buf.byteLength};
  assert.deepEqual(await parse({file, gzip}), plain);
  assert(plain.rows > 0);
  return plain;
}

(async () => {
  const row = '100,110,MXM.E0.Compute,"测试, ""ok""",1,0\r\n';
  const buf = Buffer.from("start,end,resource,detail,inner_count,inner_interval\r\n" +
    row.repeat(50001) + "120,125,VXM.C0.Mul,rows,3,6");
  const {rows, events, last} = await compare(buf);
  assert.deepEqual([rows, events, last], [50002, 50004, 137]);
  await assert.rejects(parse({file:{size:buf.length}, gzip:gzipSync(buf).subarray(0, 15)}));
  if (process.argv[2]) console.log(await compare(fs.readFileSync(process.argv[2])));
  console.log("CSV worker verified plain and gzip data, multiple batches and truncation");
})().catch(error => {console.error(error); process.exitCode = 1;});

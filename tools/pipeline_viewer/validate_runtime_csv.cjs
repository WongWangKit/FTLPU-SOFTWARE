// Exercise the actual Viewer worker against an executed trace (not a rendering test).
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const crypto = require('node:crypto');
const {Readable} = require('node:stream');

async function main() {
  const directory = path.resolve(process.argv[2] || '.');
  const csv = path.join(directory, 'runtime.pipeline.csv');
  const summary = JSON.parse(fs.readFileSync(path.join(directory, 'summary.json'), 'utf8'));
  if (summary.status !== 'passed') throw new Error('Run must pass before validating its trace');
  const source = fs.readFileSync(path.join(__dirname, 'app.js'), 'utf8');
  const begin = source.indexOf('function csvWorkerMain()');
  const end = source.indexOf('function createCsvWorker()', begin);
  if (begin < 0 || end < begin) throw new Error('Viewer worker not found');
  const resources = new Set();
  let patterns = 0, endCycle = 0, complete = false;
  const worker = {postMessage(message) {
    if (message.type === 'error') throw new Error(message.message);
    if (message.type === 'batch') for (const p of message.patterns) {
      patterns++; resources.add(p.resource); endCycle = Math.max(endCycle, p.patternEnd);
    }
    if (message.type === 'done') {
      if (message.patternCount !== patterns) throw new Error('Pattern count mismatch');
      complete = true;
    }
  }};
  vm.runInNewContext(source.slice(begin, end)+'\ncsvWorkerMain();', {self: worker, TextDecoder});
  const hash = crypto.createHash('sha256');
  const stream = fs.createReadStream(csv);
  stream.on('data', bytes => hash.update(bytes));
  const bytes = fs.statSync(csv).size;
  await worker.onmessage({data: {file: {size: bytes, stream: () => Readable.toWeb(stream)}}});
  // Older model reports keep timing in a separate acceptance record. Allow
  // its independently collected end cycle without modifying the run summary.
  const expectedEnd = summary.timing?.trace_end_exclusive ?? Number(process.argv[3]);
  if (!Number.isSafeInteger(expectedEnd) || !complete || endCycle !== expectedEnd) throw new Error('Incomplete trace');
  const report = {status: 'passed', scope: 'Actual Pipeline Viewer CSV worker; no browser rendering assertion',
    csv, sha256: hash.digest('hex'), bytes, patterns, resources: [...resources].sort(),
    trace_end_exclusive: endCycle};
  fs.writeFileSync(path.join(directory, 'pipeline_parser_validation.json'), JSON.stringify(report, null, 2)+'\n');
  console.log(JSON.stringify({...report, resources: resources.size}));
}
main().catch(error => {console.error(error); process.exitCode = 1;});

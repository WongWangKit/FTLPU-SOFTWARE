"use strict";

// The runtime packs outer × inner spans. A span can be a continuous
// sequence of launches (MEM) or the duration of one launch (SXM).
const InstructionTrace = (() => {
  const fields = NativePipeline.fields;
  const cache = new WeakMap();
  function metadata(p) {
    if (cache.has(p)) return cache.get(p);
    const f = fields(p.detail);
    const runtime = f.source === "runtime";
    const total = runtime && Number.isSafeInteger(+f.issues) && +f.issues > 0 ? +f.issues : null;
    const count = total && total % p.logicalCount === 0 ? total / p.logicalCount : null;
    const duration = p.end - p.start;
    const data = p.issueData ? p.issueData.split("|") : null;
    const valid = !data || data.length === total;
    const continuous = /^(MEM\.|MXM\.[EW]\d+\.|VXM\.Command$|RCU\.Command$|ICU\.Control$|C2C\.[EW]\.)/.test(p.resource);
    const canExpand = valid && (count === 1 || (continuous && count === duration));
    const result = {f, total, count, valid, canExpand, data:valid ? data : null};
    cache.set(p, result);
    return result;
  }

  function decode(event, beat = 0) {
    const p = event.patternRef;
    const meta = metadata(p);
    const {count, data, canExpand} = meta;
    const index = canExpand && count > 1 ? Math.max(0, Math.min(count - 1, beat)) : 0;
    const offset = event.ordinal * count + index;
    const extra = data && canExpand ? fields(data[offset]) : {};
    const f = {...fields(event.detail), ...extra};
    delete f.issues;
    const cycle = f.issue_cycle === undefined ? event.start + index : +f.issue_cycle;
    const opcode = f.opcode || (/^[A-Za-z0-9_]+(?: |$)/.exec(event.detail)?.[0].trim())
      || event.resource.split(".").at(-1);
    return {...meta, event, index, offset, f, cycle, opcode};
  }

  function addressStep(row) {
    if (!row.canExpand || !row.data || row.count < 2 || row.f.addr === undefined) return null;
    const start = row.offset - row.index;
    let previous = +fields(row.data[start]).addr, step;
    for (let i = 1; i < row.count; ++i) {
      const addr = +fields(row.data[start+i]).addr;
      if (!Number.isSafeInteger(addr) || !Number.isSafeInteger(previous)) return null;
      if (i > 1 && step !== addr - previous) return "非等步长";
      step = addr - previous;
      previous = addr;
    }
    return step;
  }

  function onCycle(patterns, cycle) {
    const rows = [];
    for (const p of patterns) {
      if (p.start > cycle || p.patternEnd <= cycle || PipelineLevels.level(p.resource) !== 2) continue;
      const info = patternVisibleSegments(p, cycle, cycle);
      for (let i = 0; i < info.total; ++i) {
        const e = materializePatternInstance(info, i);
        if (e.start > cycle || cycle >= e.end) continue;
        const row = decode(e, cycle - e.start);
        if (row.canExpand && row.cycle === cycle) rows.push(row);
      }
    }
    return rows.sort((a,b) => a.event.resource.localeCompare(b.event.resource) ||
      +a.f.slice - +b.f.slice || +a.f.bank - +b.f.bank);
  }

  // Traverse repeated windows without expanding the full trace. PC is local
  // to a physical queue, so never jump between independent slices or banks.
  function adjacent(patterns, current, direction) {
    const {event, f} = current;
    if (f.pc == null) return null;
    if (current.index + direction >= 0 && current.index + direction < current.count)
      return decode(event, current.index + direction);
    let best = null;
    for (const p of patterns) {
      if (p.resource !== event.resource) continue;
      if (direction < 0 ? p.start >= current.cycle : p.patternEnd <= current.cycle + 1) continue;
      const m = metadata(p);
      if (!m.canExpand || ["pc","slice","bank","queue","index"].some(k => f[k] !== m.f[k])) continue;
      for (let outer = 0; outer < p.outerCount; ++outer) {
        const start = p.start + outer * p.outerInterval;
        const first = p.skipFirst && !outer ? 1 : 0;
        const stride = p.innerInterval || 1;
        const i = direction < 0 ? Math.min(p.innerCount - 1, Math.floor((current.cycle - 1 - start) / stride))
          : Math.max(first, Math.ceil((current.cycle + 1 - start - (m.count - 1)) / stride));
        if (i < first || i >= p.innerCount) continue;
        const e = materializePatternInstance({pattern:p,segments:[{outer,first:i,offset:0,count:1}]},0);
        const row = decode(e, current.cycle + direction - e.start);
        if ((row.cycle - current.cycle) * direction > 0 &&
            (!best || (best.cycle - row.cycle) * direction > 0)) best = row;
      }
    }
    return best;
  }
  return {metadata, decode, addressStep, onCycle, adjacent};
})();

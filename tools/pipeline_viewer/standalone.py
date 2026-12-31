"""Embed an actual runtime trace and all Pipeline Viewer dependencies in one HTML file.

No server or local-file fetch is needed. The same CSV worker handles imported
and embedded data. Pass an optional JSON object mapping names to [begin,end).
"""

import argparse
import base64
import gzip
import hashlib
import html
import json
from pathlib import Path
import re

VIEWER = Path(__file__).resolve().parent
LOADER = r"""
const embedded = document.querySelector("#embeddedTrace");
const ranges = document.querySelector("#traceRanges");
const embeddedName = document.title + " / runtime.pipeline.csv";
async function loadEmbedded() {
  dom.interactionState.textContent = "正在解压运行流水";
  const ascii = atob(embedded.textContent);
  const binary = new Uint8Array(ascii.length);
  for (let i = 0; i < ascii.length; ++i) binary[i] = ascii.charCodeAt(i);
  await loadFile({name:embeddedName, size:Number(embedded.dataset.bytes)}, binary);
  if (!state.allEvents.length || state.fileName !== embeddedName) {
    throw new Error(dom.interactionState.textContent);
  }
  // Start with the actual functional units visible. All events, including
  // the transport queues, stay available under the viewer's core toggle.
  if (diagnostic.data && !diagnostic.core) byId("coreToggle").click();
  if (diagnostic.data && diagnostic.highlight) byId("gapToggle").click();
  const summary = byId("traceWindowMetrics");
  if (summary) summary.hidden = false;
  const loadedEvents = state.allEvents;
  new MutationObserver(() => {
    if (state.allEvents !== loadedEvents) {
      if (summary) summary.hidden = true;
      ranges.disabled = true;
    }
  }).observe(dom.fileName, {childList:true});
  ranges.disabled = false;
  const measuredStage = byId("traceStageMetrics");
  ranges.onchange = () => {
    if (state.fileName !== embeddedName) return;
    const pair = JSON.parse(ranges.value);
    if (measuredStage) {
      for (const row of measuredStage.children) {
        row.hidden = !pair || row.dataset.range !== pair.join(",");
      }
    }
    diagnostic.scope = pair ? "view" : "full";
    diagnostic.key = "";
    if (!pair) { fitAll(); return; }
    const [a,b] = pair;
    state.viewStart = a;
    state.viewEnd = b;
    state.cursorA = a;
    state.cursorB = b;
    state.scrollY = 0;
    drawAll();
  };
  // Bookmarks can select only an interval embedded with this trace.
  const applyBookmark = () => {
    if (ranges.disabled || state.fileName !== embeddedName) return;
    const match = /^#range=([0-9]+)-([0-9]+)$/.exec(location.hash);
    if (!match && location.hash) return;
    const selected = match ? Array.from(ranges.options).find(option => {
      const bounds = JSON.parse(option.value);
      return bounds && bounds[0] === Number(match[1]) && bounds[1] === Number(match[2]);
    }) : ranges.options[0];
    if (selected && !selected.selected) {
      selected.selected = true;
      ranges.onchange();
    }
  };
  window.addEventListener("hashchange", applyBookmark);
  applyBookmark();
  document.querySelector("#traceExport").onclick = async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    try {
      const csv = new Response(binary).body.pipeThrough(new DecompressionStream("gzip"));
      if (window.showSaveFilePicker && window.isSecureContext) {
        const handle = await showSaveFilePicker({suggestedName:"runtime.pipeline.csv"});
        await csv.pipeTo(await handle.createWritable());
      } else {
        const link = document.createElement("a");
        link.download = "runtime.pipeline.csv";
        link.href = URL.createObjectURL(new Blob([await new Response(csv).arrayBuffer()], {type:"text/csv"}));
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 30000);
      }
    } catch (error) {
      if (error.name !== "AbortError") dom.interactionState.textContent = "CSV 导出失败 · " + error.message;
    } finally {
      button.disabled = false;
    }
  };
  document.querySelector("#traceExport").disabled = false;
  document.body.dataset.traceReady = "true";
}
loadEmbedded().catch(error => {
  const warning = document.createElement("div");
  warning.setAttribute("role", "alert");
  warning.style.cssText = "position:fixed;top:20%;left:8%;z-index:1000;padding:22px;background:white;color:#932f2f";
  warning.textContent = "无法加载运行流水，请用新版 Edge 或 Chrome 打开。" + error.message;
  document.body.append(warning);
  document.body.dataset.traceReady = "false";
});
"""


def utilization_panel(rows, trace_digest):
    """Display the audited two windows without conflating TileBusy and ALU activity."""
    if rows is None:
        return ""
    if rows.get("pipeline_sha256") != trace_digest:
        raise ValueError("metrics belong to a different trace")
    windows = [rows["total"], rows["net"]]
    if not 0 < windows[1]["cycles"] <= windows[0]["cycles"]:
        raise ValueError("invalid cycle totals")
    result = [
        '<section id="traceWindowMetrics" hidden><div class="diag-head">'
        "<h2>全程实测</h2><span>输出就绪为止</span></div>"
        "<table><thead><tr><th>指标</th><th>含外存</th><th>净窗口</th></tr></thead><tbody>"
    ]
    for key, label in (("cycles", "周期"), ("mxm", "MXM 计算"), ("vxm", "VXM 算术"), ("mac", "有效 MAC")):
        result.append(f"<tr><td>{label}</td>")
        for window in windows:
            value = window[key]
            if key == "cycles" and type(value) is int:
                result.append(f"<td>{value:,}</td>")
            elif key != "cycles" and 0 <= value <= 1:
                result.append(f"<td>{value:.3%}</td>")
            else:
                raise ValueError("invalid utilization data")
        result.append("</tr>")
    result.append("</tbody></table>")
    result.append(
        f'<p>纯等页 {rows["pure_wait"]:,} 拍 · 诊断回读另计 {rows["diagnostic_readback"]:,} 拍</p>'
    )
    # A segment's execution-only zoom can omit loads and include page waits.
    # Only label a complete package range with its recorded two denominators.
    if isinstance(rows.get("packages"), dict):
        result.append('<div id="traceStageMetrics">')
        for name, stage in rows["packages"].items():
            if not isinstance(stage, dict) or not {"begin", "total", "net"} <= stage.keys():
                continue
            start, total, net = stage["begin"], stage["total"], stage["net"]
            end = start + total["cycles"]
            result.append(
                f'<div hidden data-range="{start:d},{end:d}"><strong>{html.escape(name)} · 含外存 / 净窗口</strong>'
                f'<p>{total["cycles"]:,} / {net["cycles"]:,} 拍<br>'
                f'MXM {total["mxm"]:.3%} / {net["mxm"]:.3%}<br>'
                f'VXM {total["vxm"]:.3%} / {net["vxm"]:.3%}<br>'
                f'有效 MAC {total["mac"]:.3%} / {net["mac"]:.3%}</p></div>'
            )
        result.append("</div>")
    result.append("<p>下方按区间内采样周期统计，Tile 占用含等待和在途工作。</p></section>")
    return "".join(result)


SUMMARY_CSS = """
#traceWindowMetrics {font-size:12px; border-bottom:1px solid var(--line); margin-bottom:14px}
#traceWindowMetrics table {width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums}
#traceWindowMetrics th,#traceWindowMetrics td {text-align:right; padding:4px 6px; font-weight:500}
#traceWindowMetrics th:first-child,#traceWindowMetrics td:first-child {text-align:left}
#traceWindowMetrics th {background:#e3f1ef; color:#0e625d; font-weight:650}
#traceWindowMetrics tr+tr td {border-top:1px solid #e5ebee}
#traceWindowMetrics p {color:#475f6f; margin:8px 0 13px; line-height:1.5}
#traceRanges {max-width:180px}
"""


def render(trace, output, title, ranges=None, metrics=None):
    page = (VIEWER / "index.html").read_text(encoding="utf8")
    style = (VIEWER / "style.css").read_text(encoding="utf8")
    raw = trace.read_bytes()
    panel = utilization_panel(metrics, hashlib.sha256(raw).hexdigest())
    style += SUMMARY_CSS
    page = page.replace('<div id="diagnostics" hidden>', panel + '<div id="diagnostics" hidden>')
    name = html.escape(title)
    page = page.replace("<title>FTLPU Pipeline Viewer</title>", f"<title>{name} · Pipeline Viewer</title>")
    page = page.replace("<h1>FTLPU Pipeline Viewer</h1>", f"<h1>{name} · Pipeline Viewer</h1>")
    page = page.replace("内置示例 · 20 events", "正在读取实测流水").replace(
        ">sample_trace.csv<", ">runtime.pipeline.csv<"
    )
    page, count = re.subn(
        r'<link rel="stylesheet" href="style\.css[^"]*">', lambda _: f"<style>{style}</style>", page
    )
    if count != 1:
        raise RuntimeError("cannot locate Pipeline Viewer stylesheet")
    # Remove only the two links to adjacent applications. A local file
    # should never ask for a sibling server or another unbundled document.
    options = ['<option value="null">全程</option>']
    for key, pair in (ranges or {}).items():
        if len(pair) != 2 or not all(type(k) is int for k in pair) or not 0 <= pair[0] < pair[1]:
            raise ValueError(f"invalid range {key}")
        options.append(f'<option value="{json.dumps(pair)}">{html.escape(key)}</option>')
    controls = (
        '<select id="traceRanges" disabled aria-label="查看执行区间">'
        + "".join(options)
        + '</select><button type="button" disabled id="traceExport">导出实测 CSV</button>'
    )
    page, count = re.subn(r'<a class="viewer-link"[^>]+>[^<]+</a>', "", page)
    if page.count('<div class="cursor-control"') != 1:
        raise RuntimeError("cannot locate viewport controls")
    page = page.replace('<div class="cursor-control"', controls + '<div class="cursor-control"')
    payload = base64.b64encode(gzip.compress(raw, compresslevel=5, mtime=0)).decode("ascii")
    page = page.replace(
        "</head>",
        f'<script type="application/octet-stream" id="embeddedTrace" data-bytes="{len(raw)}">' + payload + "</script></head>",
    )
    names = []

    def inline(m):
        file = m[1]
        names.append(file)
        js = (VIEWER / file).read_text(encoding="utf8")
        if file == "app.js":
            head, sep, _ = js.partition('setTrace(parseCsv(SAMPLE_CSV), "sample_trace.csv");')
            if not sep:
                raise RuntimeError("viewer no longer has a recognizable sample initializer")
            js = head + LOADER
        return "<script>" + js.replace("</script", r"<\/script") + "</script>"

    page = re.sub(r'<script src="([a-zA-Z0-9_]+\.js)(?:\?[^"]*)?"></script>', inline, page)
    if "app.js" not in names or "native.js" not in names or "<script src=" in page:
        raise ValueError("missing a local script dependency")
    if panel and page.count('id="traceWindowMetrics"') != 1:
        raise ValueError("missing or ambiguous metric panel")
    output.write_text(page, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title", default="FTLPU")
    parser.add_argument("--ranges", type=Path)
    parser.add_argument(
        "--metrics", type=Path, help="Optional trace-digest-matched cycle and utilization report"
    )
    opt = parser.parse_args()
    render(
        opt.trace,
        opt.output,
        opt.title,
        json.loads(opt.ranges.read_bytes()) if opt.ranges else None,
        json.loads(opt.metrics.read_bytes()) if opt.metrics else None,
    )

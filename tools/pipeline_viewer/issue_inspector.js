"use strict";

// Keep the instruction inspector independent from the canvas sampling budget.
// Only the selected compact record is decoded until the all-queues view opens.
const IssueInspector = (() => {
  let selected = null, original = null, page = 0, mode = "run", cycle = 0;
  const pageSize = 48;
  const get = id => document.getElementById(id);
  const create = (tag, value, cls) => {
    const e = document.createElement(tag);
    if (value != null) e.textContent = String(value);
    if (cls) e.className = cls;
    return e;
  };
  const hex = value => /^\d+$/.test(value) ? "0x" + BigInt(value).toString(16).padStart(8,"0") : value;
  const labels = {
    queue:"队列",index:"队列索引",queue_index:"队列编号", slice:"Slice", bank:"Bank", pc:"PC", unit:"物理单元", sl:"SL",
    stage:"阶段", action:"ICU 动作", iq_before:"IQ 发射前", iq_after:"IQ 发射后",
    evidence:"采样依据", rule:"推导规则", params:"参数来源", source:"数据源",
    input_ports:"输入端口", output_ports:"输出端口", phase_accumulate:"阶段累加", slot:"槽位", assignment:"分派编号",
    buffer:"权重缓冲区", parameter_buffer:"参数缓冲区", activation_stream:"激活流",
    result_stream:"输出流", weight_stream:"权重流编号", parameter_streams:"参数流编号",
    operation:"操作方向", addr:"SRAM 行地址", stream:"Stream", preserve:"保留转发",
    map_stream:"映射流", column:"列选择", delay3:"Delay3", word:"指令字（重编码）",
    acc:"累加地址", acc_step:"地址步长", op:"后端操作", bf16:"BF16 输出",
    scale:"缩放模式", format:"权重格式", zero_mode:"零点模式", packet:"指令包（重编码）",
    src:"输入流", dst:"输出流", rotation:"旋转量", duration:"配置时长",
    global_word:"全局配置字", compute:"计算类型", chain:"链长", repeat:"驻留次数",
    interval:"驻留间隔", lhs:"左输入", rhs:"右输入", output:"输出", accumulate:"累加",
    direction:"传输方向", stride_bytes:"字节步长", ddr4:"DDR4 地址", base_row:"起始行",
    row_stride:"行步长", vectors:"向量数", sync_tag:"同步标记", descriptor:"描述符",
    instance:"完成标识", run:"模板 run", iteration:"迭代序号", run_count:"发射次数",
    run_interval:"发射间隔", template_start:"起始周期", template_inner:"内循环次数",
    template_interval:"内循环间隔", template_stride:"内循环步长", template_outer:"外循环次数",
    template_period:"外循环间隔", template_outer_stride:"外循环步长"
  };
  const values = {observed:"直接观测", derived:"推导", template:"程序模板匹配", unmatched:"模板未匹配",
    runtime:"运行时", combine:"Combine 控制器推导", macro_issue:"Macro 发射", repeat_issue:"重复发射", sync_issue:"同步发射"};
  function group(box, title, pairs) {
    if (!pairs.length) return;
    const list = create("dl");
    for (const [key,value] of pairs) {
      const dt = create("dt", labels[key] || key);
      dt.title = key;
      const dd = create("dd", value);
      list.append(dt,dd);
    }
    box.append(create("h3",title),list);
  }
  function describe(box, row) {
    const {f,opcode,cycle,event,count,total,valid} = row;
    const loc = [], decode = [["Opcode",opcode]], schedule = [], evidence = [], stages = [];
    for (const [key,value] of Object.entries(f)) {
      if (key === "opcode" || key === "issue_cycle") continue;
      const pair = [key, ["word","global_word"].includes(key) ? hex(value) : (values[value] ?? value)];
      if (/^(pc|bank|slice|sl|queue|index|queue_index|unit|target_slice)$/.test(key)) loc.push(pair);
      else if (/^(source|evidence|rule|params|stage)$/.test(key)) evidence.push(pair);
      else if (/^(template_|iq_|action$|run|iteration)/.test(key)) schedule.push(pair);
      else if (/^alu\d+$/.test(key)) {
        const [op,a,b,word] = value.split(",");
        stages.push([key.toUpperCase(),op + " · " + a + " / " + b + " · " + hex(word)]);
      } else decode.push(pair);
    }
    const stats = [];
    if (row.canExpand) stats.push(["发射周期",cycle]);
    if (total) {
      stats.push(["当前区间发射",count == null ? "无法确定" : count + " 次"],
        ["压缩记录合计",total + " 次"],["当前区间序号",(event.ordinal+1) + " / " + event.patternRef.logicalCount]);
    }
    const step = InstructionTrace.addressStep(row);
    if (step !== null) stats.push(["实测行步长",step]);
    group(box,"执行统计",stats);
    if (!valid) box.append(create("p","逐次参数数量与发射总数不符，已停用展开。","issue-warn"));
    else if (!row.data && total) box.append(create("p","摘要记录，未采集的逐次参数不可用。","issue-note"));
    else if (f.params === "unmatched") box.append(create("p","无法匹配模板，仅展示发射证据。","issue-warn"));
    group(box,"硬件位置",loc);
    group(box,"指令解码",decode);
    group(box,"ALU 配置 · 操作 / 左源 / 右源 / 编码",stages);
    group(box,"调度与队列",schedule);
    if ("template_inner" in f) box.append(create("p","模板循环为绑定前声明值，实际发射以采样为准。","issue-note"));
    group(box,"数据来源",evidence);
    const hit = linkView.graph?.lookup(event,cycle);
    const owner = hit?.g ? [hit.frame.title,hit.g.op+" #"+hit.g.panel,hit.b?.role,hit.evidence]
      .filter(Boolean).join(" · ") : tracks.mapping?.owner({...event,start:cycle});
    if (owner) group(box,"算子关联",[["归属",owner]]);
  }
  function inspect(event, at) {
    const box = get("instructionInfo");
    box.replaceChildren();
    original = selected = null;
    box.hidden = !event?.patternRef || PipelineLevels.level(event.resource) !== 2;
    if (box.hidden) return;
    original = selected = InstructionTrace.decode(event, Math.floor(at ?? event.start) - event.start);
    const row = selected;
    if (row.canExpand) {
      const button = create("button","展开逐次发射 · " + row.count + " 次");
      button.type = "button";
      button.id = "openIssues";
      button.onclick = () => open();
      box.append(button);
    }
    describe(box,row);
    const raw = create("details");
    raw.append(create("summary","原始记录"),create("p",event.detail));
    box.append(raw);
  }

  function focusRow(row) {
    if (linkView.selection && !linkView.related(row.event)) {
      const hit = linkView.graph.lookup(row.event,row.cycle);
      linkView.focus(hit || null);
    }
    state.selected = row.event;
    updateInspector(row.event,row.cycle);
    // This is a physical cycle focus, independent of the A and B cursors.
    const span = Math.min(256,Math.max(32,state.viewEnd-state.viewStart));
    state.viewStart = row.cycle - span / 2;
    state.viewEnd = row.cycle + span / 2;
    const track = state.rows.get(row.event.resource);
    if (track != null) state.scrollY = Math.min(maxScrollY(),Math.max(0,track*30-dom.canvasViewport.clientHeight/2));
    clampViewport();
    buildLabels();
    drawAll();
  }
  function choose(row) {
    cycle = row.cycle;
    selected = row;
    if (mode === "run") page = Math.floor(row.index/pageSize);
    render();
  }
  function render() {
    const current = selected;
    const all = mode === "cycle";
    const matches = all ? InstructionTrace.onCycle(state.allEvents,cycle) : null;
    const count = all ? matches.length : current.count;
    page = Math.max(0, Math.min(page, Math.ceil(count/pageSize)-1));
    const begin = page*pageSize, end = Math.min(count,begin+pageSize);
    const table = get("issueBody"), info = get("issueDecode");
    table.replaceChildren();
    info.replaceChildren();
    get("issueTitle").textContent = all ? "周期 " + cycle + " · 全部队列发射" : current.event.resource + " · 逐次发射";
    get("issueCycle").value = cycle;
    get("issueRunMode").setAttribute("aria-pressed",String(!all));
    get("issueCycleMode").setAttribute("aria-pressed",String(all));
    get("issuePage").textContent = count ? (begin+1) + "–" + end + " / " + count : "未记录可定位的发射";
    get("issuePrevPage").disabled = !page;
    get("issueNextPage").disabled = end >= count;
    const active = !all || matches.some(r => r.cycle === current.cycle && r.event.id === current.event.id);
    get("issueFocus").disabled = !active || !state.rows.has(current.event.resource);
    get("issueFocus").title = !state.rows.has(current.event.resource) ? "请先展开或取消筛选该轨道" : "移动窗口，保持 A、B 不变";
    if (active) describe(info,current);
    else info.append(create("p","该周期无可定位的队列发射。可用 ±1 或输入周期继续查看。","issue-note"));
    for (let i = begin; i < end; ++i) {
      const row = all ? matches[i] : InstructionTrace.decode(current.event,i);
      const {f,event} = row;
      const tr = create("tr");
      const action = create("button",row.cycle);
      action.type = "button";
      action.title = "查看本次发射详情";
      const cell = create("td");
      cell.append(action);
      tr.append(cell);
      const queue = f.slice != null ? "S" + f.slice + "/B" + f.bank : f.queue_index;
      for (const item of [event.resource,queue,f.pc,row.opcode,f.addr ?? f.acc ?? f.base_row,
        f.stream ?? f.activation_stream ?? f.src, f.word == null ? "—" : hex(f.word)])
        tr.append(create("td",item ?? "—"));
      tr.onclick = () => { choose(row); };
      if (event.id === current.event.id && row.cycle === current.cycle) tr.className = "current-issue";
      table.append(tr);
    }
    const highlight = table.querySelector(".current-issue");
    if (highlight) highlight.scrollIntoView({block:"nearest"});
    else table.closest(".issue-scroll").scrollTop = 0;
    for (const [id,dir] of [["issuePrevPC",-1],["issueNextPC",1]]) {
      const button = get(id);
      button.disabled = !active || current.f.pc == null;
      button.onclick = () => {
        const next = InstructionTrace.adjacent(state.allEvents,current,dir);
        if (next) choose(next);
        else button.disabled = true;
      };
    }
    get("issueMemLink").href = "mem.html?cycle=" + cycle;
    get("issueCycleLink").href = "cycles.html?cycle=" + cycle;
  }
  function open() {
    if (!selected?.canExpand) return;
    const dialog = get("issueDialog");
    mode = "run";
    choose(selected);
    if (!dialog.open) dialog.showModal();
    get("issueBody").querySelector(".current-issue")?.scrollIntoView({block:"center"});
  }
  function gotoCycle(next) {
    if (!Number.isSafeInteger(next)) return;
    cycle = Math.max(state.fullStart,Math.min(next,state.fullEnd-1));
    mode = "cycle";
    page = 0;
    if (cycle !== selected.cycle) {
      const rows = InstructionTrace.onCycle(state.allEvents,cycle);
      selected = rows.find(row => row.event.resource === selected.event.resource &&
        row.f.slice === selected.f.slice && row.f.bank === selected.f.bank) || rows[0] || selected;
    }
    render();
  }
  function setup() {
    get("issueDialog").onclose = () => { selected = original; };
    get("issueClose").onclick = () => get("issueDialog").close();
    get("issueFocus").onclick = () => {
      get("issueDialog").close();
      focusRow(selected);
    };
    get("issueRunMode").onclick = () => { mode = "run"; choose(selected); };
    get("issueCycleMode").onclick = () => gotoCycle(cycle);
    get("issueCycle").onchange = e => gotoCycle(e.target.valueAsNumber);
    get("issueBefore").onclick = () => gotoCycle(cycle-1);
    get("issueAfter").onclick = () => gotoCycle(cycle+1);
    get("issuePrevPage").onclick = () => { --page; render(); };
    get("issueNextPage").onclick = () => { ++page; render(); };
  }
  return {inspect,setup,open};
})();

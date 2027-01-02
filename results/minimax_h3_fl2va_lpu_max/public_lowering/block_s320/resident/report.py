"""Render the public S320 summary from the reviewed raw-macro records."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent


def read(name):
    return json.loads((root / name).read_bytes())


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def perf(row):
    return " | ".join(f"{row[key] * 100:.4f}%" for key in ("mxm", "vxm", "mac"))


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines.extend("| " + " | ".join(map(str, cells)) + " |" for cells in rows)
    return "\n".join(lines)


def report():
    ledger = read("ledger.json")
    data = ledger["variants"]
    chosen = ledger["selected"]
    a, base = data[chosen], data["0"]
    meta = read("summary.json")
    launch = read("launch.json")
    check(a["total"] == meta["total"] and a["net"] == meta["net"], "selected timing")
    check(a["execution"]["manifest"] == hashlib.sha256((root / "launch.json").read_bytes()).hexdigest(),
          "manifest")
    check(a["transport"] == "sram" and not a["all_ddr_load"] and not a["handoff_store"], "SRAM")
    check(not a["native_bit_differences"] and not meta["end_to_end_threshold_pass"]["native_vs_bf16"],
          "recheck accuracy status")
    aliases = sum(len(stage["bindings"]) for stage in launch["parts"])
    reused = sum(len(stage.get("input_reuse", [])) for stage in launch["parts"])
    sections = []
    add = sections.append
    add("# MiniMax-H3 FL2VA 第 0 层 · S320 实测")
    total, net = a["total"], a["net"]
    delta = base["total"]["cycles"] - total["cycles"]
    cut = base["net"]["cycles"] - net["cycles"]
    add(f'正式计时取方案 {chosen}。从首个输入装载至最后一个输出就绪共 **{total["cycles"]:,} 拍**，'
        f'相对原六包 DDR 交接节约 {delta:,} 拍（{100 * delta / base["total"]["cycles"]:.2f}%）。'
        f'净窗口节约 {cut:,} 拍。相同原生 W8 顺序下六个阶段的输出逐位一致。**相对官方 BF16 的精度未通过**。')
    add("[离线 Pipeline Viewer](pipeline.html) · [实发 ICU 索引](icu-index.csv) · "
        "[命令和环境](REPRO.md) · [回归与原始归档摘要](ledger.json) · [原 DDR 记录](../README.md)")
    add("这一层在 MAX FIFO32、NVX2、BANKED CModel 上用 raw-macro 执行。BF16 输入与输出均为 "
        "`[320,5376]`，文本 32、音频 32、视频 256。hidden 为固定种子 20261126 的合成输入。"
        "W8 为官方 BF16 权重在本地按投影块量化的结果。条件与位置在层外预处理，输入装载计入总时间。"
        "不含上游模型、其他层或去噪步骤，不保留跨层调用状态。")
    add("## 两种计时窗口")
    detail = []
    for name, x in (("DDR 对照", base), ("本次", a)):
        for k, window in (("total", "含外存"), ("net", "净")):
            r = x[k]
            detail.append([name, window, f'{r["cycles"]:,}', *perf(r).split(" | ")])
    add(table(["方案", "窗口", "拍数", "4 MXM Compute", "16 VXM 有效槽", "有效 MAC"], detail))
    add(f'含外存取 [0, {total["cycles"]})。六次装载共 {a["all_host_input"]:,} 拍，其中首次 {a["first_input"]:,}。'
        f'从实际调用区间并集中仅扣除有运行时等待标记、且 MXM 和 VXM 都没有有效算术的 {a["pure_wait"]:,} 拍。'
        f'片上搬运和交接仍计入。最终诊断回读另计 {a["diagnostic_readback"]:,} 拍。'
        f'两类算术同拍 {a["simultaneous"]:,}，净双空闲 {a["net_idle"]:,}。')
    add(f'分子来自实际流水。MXM 占 {a["mxm_slots"]:,} 个单元拍，VXM 占 {a["vxm_slots"]:,} 个有效槽拍。'
        f'有效 MAC 使用逻辑矩阵乘总量 {a["logical_mac"]:,}，分母为 4 × 320 × 320 × 窗口拍数。'
        '合并层的利用率按槽拍总和计算。')
    with (root / "phases.csv").open(encoding="utf-8-sig", newline="") as f:
        stages = list(csv.DictReader(f))
    check(sum(int(s["net"]) for s in stages) == net["cycles"], "phases")
    check(sum(int(s["total_cycles"]) for s in stages) == total["cycles"], "phase walltime")
    add("## 同一条数据流")
    add(f'同一 ModelSession 的六个程序保留 {aliases} 个跨段输出绑定，另有 {reused} 个输入复用绑定。'
        'Attention 的 56 个头经 O 投影、第一处门控残差、第二次 RMSNorm 和 AdaLN 得到本次 FFN 输入。'
        '45 个 SwiGLU 块仍单遍执行，保持两处 BF16 RNE。第二处残差从设备侧保留的第一处结果读取。'
        '诊断运行逐段取值验证，计时运行只读回最终结果。')
    names = ["Norm1 + AdaLN", "Joint Attention 至 O", "门控残差 1", "Norm2 + AdaLN",
             "Up / Gate 至 W2", "门控残差 2"]
    rows = [[n, *(f'{int(s[k]):,}' for k in ("total_cycles", "host_input", "pure_wait", "net",
                                              "simultaneous", "net_idle"))]
            for n, s in zip(names, stages, strict=True)]
    add(table(["阶段", "含外存", "装载", "纯等页", "净拍", "实际同算", "净双空闲"], rows))
    add("[逐段利用率](phases.csv) · [逐页停点和等待](pages.csv) · [交接](links.csv) · "
        "[物理读写核对](mem.json) · [误差明细](check.json) · [权重和输入](import-audit.json)")
    if (root / "focus.json").exists():
        focus = read("focus.json")
        check(focus["pipeline_sha256"] == meta["pipeline_sha256"], "different focus trace")
        sections.append("## 在 Pipeline Viewer 查看两处衔接")
        rows = []
        for key, r in focus["windows"].items():
            start, end = r["start"], r["end"]
            check(r["net"] + r["pure_wait"] == end - start, "subwindow length")
            rows.append([f'[{r["label"]}](pipeline.html#range={start}-{end})', f'[{start}, {end})',
                         f'{end-start:,}', f'{r["pure_wait"]:,}', f'{r["net"]:,}',
                         f'{r["mxm_total"]:.2%} / {r["mxm_net"]:.2%}',
                         f'{r["vxm_total"]:.2%} / {r["vxm_net"]:.2%}'])
        add(table(["区间", "实际起止拍", "原始拍", "纯等页", "净拍",
                   "MXM 原始 / 净", "VXM 原始 / 净"], rows))
        add("两个选区使用整层流水的实际拍号。QKV → O 从最后一次 QKV 计算结束到首次 O 计算开始，"
            "W1 ↔ W2 从首次 W2 计算开始到最后一次 W1 计算结束。"
            "保留区间内的等待，未包含其他阶段的输入装载。"
            "如果本地阅读器忽略链接片段，在 Viewer 的区间下拉菜单选择同名条目。"
            "可用[逐拍核对结果](focus.json)对照。")
    add("## 逐项归因")
    def part(old, new, k):
        return data[old][k] - data[new][k]
    def saved(old, new, k="total"):
        return data[old][k]["cycles"] - data[new][k]["cycles"]
    add(f'方案 0 到 11 在同一运行时累计节约 {saved("0","11"):,} 拍。'
        f'其中五处中间写回少 {base["handoff_store"]:,}，中间重载少 {base["all_ddr_load"]:,}，'
        f'其余装载少 {part("0","11","all_host_input"):,}，纯等页少 {part("0","11","pure_wait"):,}，'
        f'净执行少 {saved("0","11","net"):,}。'
        '向量侧将按行归一化的归约与分通道仿射分开排程，复用同一行因子，调制和门控残差共享列执行路径。'
        '每个输入仍按原始精度、广播范围和舍入顺序消费。详见 [对照](comparison.json)。')
    add(f'方案 12 到 13 逐段核实 C2C 接收端口，方案 13 到 14 错开独立权重接收窗口，分别减少 '
        f'{saved("12","13"):,} 与 {saved("13","14"):,} 个含外存周期。'
        '净执行不变。详见 [逐页接收](leases.csv)、[调度验证](stagger.json)。')
    add(f'连续保留原始 hidden 降低了第一处残差的装载，但原批量装载路径无法处理分散的 bank。'
        f'方案 17 比方案 15 多 { -saved("15","17"):,} 个含外存周期。'
        '保留这个[反例](skip.json)用于识别仅改善净窗口的方案。')
    if "19" in data:
        add(f'方案 19 以相同程序复核双向 SR 使用，在 17 基础上节省 {saved("17","19"):,} 拍。'
            '只有方向、时刻、路径和相关读者均可验证时，才允许与反向收数并行。详见[端口核对](direction.json)。')
    if {"19", "24", "25", "23"} <= data.keys():
        add(f'方案 24 在两组 bank 的入口绑定经过验证时合并输入装载，和 19 的实际程序相同，含外存节约 '
            f'{saved("19","24"):,} 拍。方案 25 用相同 runner 复测原入口。'
            '方案 23 从逐行调制表改用经校验的三个模态段，每段按 32、32、256 行广播。'
            f'相对 24，含外存节约 {saved("24","23"):,} 拍。')
    if "26" in data:
        add(f'方案 26 保留检查点中的原始 BF16 增益并明确扩展为 FP32。共享相同因子的列可以并发，'
            f'与 23 相比净拍变化为 {-saved("23","26","net"):+,}，含外存变化为 {-saved("23","26"):+,}。')
    if (root / "further.md").exists():
        add((root / "further.md").read_text(encoding="utf-8").strip())
    add("## 所有计时对照")
    add("表中三项百分比依次为四颗 MXM、十六列 VXM 和逻辑有效 MAC。单独核对同运行时的组间差异。"
        "服务器计时包含仿真开销，不能将服务器的秒数当成芯片延迟。")
    rows = [[k, x["name"], x["server"], x["execution"]["runner"][:8], x["timing_run"]["seconds"],
             f'{x["total"]["cycles"]:,}', perf(x["total"]).replace(" | ", " / "),
             f'{x["net"]["cycles"]:,}', perf(x["net"]).replace(" | ", " / "),
             f'{x["pure_wait"]:,}', f'{x["diagnostic_readback"]:,}'] for k, x in data.items()]
    add(table(["编号", "改动", "主机", "runner", "秒", "含外存拍", "含外存利用率", "净拍", "净利用率",
               "纯等页", "回读"], rows))
    add("## 精度边界")
    add("两处残差各 1,720,320 项均与原生 W8 参考逐位相同。使用同一版官方 BF16 前向作独立对照，"
        "逐项阈值为 `2e-5 + 0.008 × |参考值|`，整体相对 L2 上限为 0.001。")
    add(table(["输出", "相对 L2", "逐项超限", "判定"],
              [[s, f'{t["relative_l2"]:.9f}', f'{t["outside"]:,}', '通过' if t["pass"] else '超限']
               for s, t in (("第一处残差", a["bf16"]["res1"]), ("整层", a["bf16"]["res2"]))]))
    add("只更换 CPU 参照中的 W8 反量化权重也会超出原门槛。量化误差与计算路径误差需分别跟踪。"
        "本次保留原门槛和原错误对照，仅主张相对原生参考的调度等价。")
    return "\n\n".join(sections) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = root / "README.md"
    lines = report()
    if args.check:
        check(source.read_text(encoding="utf-8") == lines, str(source))
    else:
        source.write_text(lines, encoding="utf-8", newline="\n")

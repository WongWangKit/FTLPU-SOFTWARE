"""Offline readiness, isolated regression runs and dashboard snapshots."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import model_evidence as proof
import run_model_tests as runner

OUT = ROOT/"out/model-regression"
PLAN = ROOT/"model_status/test_plan.json"
TESTS = ROOT/"compiler/tests"
RESULTS = ROOT/"results"
L14 = RESULTS/"deepseek_v41_flash_layer14_attn_prefill"
CONFIG14 = L14/"connected/entry/target_config.json"
CONFIG_DS = RESULTS/"deepseek_v41_flash_assessment/official_config.json"
WEIGHTS0 = RESULTS/"deepseek_v41_flash_layer0_pre_moe_prefill/weights"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


PROFILES = ("LPU32", "LPU-MAX")
FAMILIES = {"Qwen4": ("extra/qwen4/", PROFILES), "DS": ("deepseek41/", PROFILES),
            "H3": ("minimax_h3/", ("LPU-MAX",))}
ALIASES = {("DS-P-L0", "LPU32"): "R05", ("DS-D-L14", "LPU32"): "R06",
           ("H3-BLOCK", "LPU-MAX"): "R07"}


def hardware(path):
    target = read(path)
    t = target["topology"]
    signature = (t["hemispheres"], t["tiles_per_slice"], t["lanes_per_tile"],
                 target["throughput"]["mxms_per_hemisphere"])
    profiles = {(2, 4, 8, 1): "LPU32", (2, 20, 16, 2): "LPU-MAX"}
    proof.require(signature in profiles, f"未登记的硬件拓扑 {signature}")
    return profiles[signature]


def fifo_target(path):
    return read(path).get("sxm", {}).get("transpose_architecture") == "fifo"


def default_fifo_build():
    candidates = [ROOT/"build-lpu32-fifo", runner.default_build(), *sorted(ROOT.glob("build-*fifo*"))]
    for build in candidates:
        config = runner.read_cache(build)
        if "FTLPU_HARDWARE_CONFIG" not in config:
            continue
        path = Path(config["FTLPU_HARDWARE_CONFIG"])
        if path.is_file() and fifo_target(path) and hardware(path) == "LPU32":
            return build
    return candidates[0]


def compatible_l14(fixture, target):
    # Reuse logical reference tensors only. Restrict the change to the
    # transpose architecture, preserving all other target constraints.
    if not fixture.is_file() or not target.is_file():
        return False
    a,b=read(fixture),read(target)
    for config in (a,b):
        config.setdefault("sxm", {}).pop("transpose_architecture", None)
    return a == b and fifo_target(target)


def catalog(cases=None):
    plan = read(PLAN)
    proof.require(plan["version"] == 2 and [s["id"] for s in plan["levels"]] == [f"L{i}" for i in range(5)],
                  "测试计划必须按 L0 到 L4 排列")
    records = {c["key"]: c for c in cases or []}
    core, codes, keys, coverage = [], set(), set(), {}
    for spec in plan["matrix"]:
        family, code, level = spec["family"], spec["code"], spec["level"]
        prefix, targets = FAMILIES[family]
        proof.require(set(spec["keys"]) == set(targets), f"{code} 目标配置不完整或超出范围")
        proof.require(re.fullmatch("[A-Z0-9-]+", code) and code not in codes and
                      level in ("L1","L2","L3","L4") and spec["priority"] in ("P0","P1","P2")
                      and all(spec.get(k) for k in ("contract","precision","shape","name")), f"场景定义错误 {code}")
        codes.add(code)
        if "probe" in spec:
            proof.require(level=="L1" and len(spec["probe"])==3 and
                          all(type(v) is int and v>0 for v in spec["probe"]), "点积形状错误")
        for profile, key in spec["keys"].items():
            proof.require(key.startswith(prefix) and key not in keys, f"重复或跨模型的用例 {key}")
            keys.add(key)
            if cases is not None:
                proof.require(key in records, f"测试计划引用丢失 {key}")
                proof.require(records[key]["data"]["target"].startswith(profile), f"档案硬件与计划不符 {key}")
            ident = ALIASES.get((code,profile),code+("-32" if profile=="LPU32" else "-MAX"))
            row = dict(spec, id=ident, key=key, profile=profile)
            if "probe" in spec:
                row["script"] = "score_probe.py"
            elif code == "DS-P-L0":
                row["script"] = "deepseek_v41_layer0_pre_moe_test.py"
            elif ident == "R06":
                row["gap"] = ("L14 的压缩 KV、索引与 Engram 尚无统一 FX 入口。"
                              "旧分段构图只保留为诊断，不能计为正式回归。")
            elif ident == "R07":
                row["gap"] = "S320 整层实测见用例档案。统一回归尚未接入这条多包执行路径。"
            else:
                row["gap"] = ("现有解码入口依赖 LPU32 专用夹具，需独立 MAX 夹具。" if code=="DS-D-L14" else
                              "缺少符合该范围的统一回归入口，已有分段结果保留在档案。")
            core.append(row)
            coverage.setdefault((family,level),[]).append(key)
    proof.require(len({r["id"] for r in core})==len(core) and
                  set(coverage)=={(f,"L"+str(i)) for f in FAMILIES for i in range(1,5)},
                  "回归 ID 重复或模型缺少 L1–L4 层级")
    plan.update(core=core, coverage=[dict(name=fam,level=l,keys=ks,need=plan["levels"][int(l[1])]["contract"])
                                    for (fam,l),ks in sorted(coverage.items())])
    return plan


def revision(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL,
                                       timeout=60).decode("utf8", "replace").strip()
    try:
        head = git("rev-parse", "HEAD")
        files = git("status", "--porcelain", "--untracked-files=normal")
        conflicts = len(git("diff", "--name-only", "--diff-filter=U").splitlines())
        return dict(head=head, dirty=bool(files), conflicts=conflicts)
    except (OSError, subprocess.SubprocessError):
        return dict(head="", dirty=True, conflicts=None)


def versions(build):
    cache = runner.read_cache(build)
    cmodel = Path(cache.get("FTLPU_CMODEL_DIR", ROOT.parent/"FTLPU-CMODEL")).resolve()
    return {"software": revision(ROOT), "cmodel": revision(cmodel)}


def blockers(repos):
    issues = []
    for name, ref in repos.items():
        if not ref["head"]:
            issues.append(f"{name} 版本不可核实")
        elif ref["conflicts"]:
            issues.append(f"{name} 有 {ref['conflicts']} 个未解决冲突")
    return issues


def clean(repos):
    return not blockers(repos) and not any(x["dirty"] for x in repos.values())


def default_target(build):
    cache = runner.read_cache(build)
    return Path(cache.get("FTLPU_HARDWARE_CONFIG",
                          ROOT.parent/"FTLPU-CMODEL/config/ftlpu-lpu32.json")).resolve()


def setup(item, build, target, checkpoint, layer3, out):
    """Construct only known argv lists, without executing commands from a manifest."""
    ident = item["id"]
    if "gap" in item:
        return [], [item["gap"]], target
    if ident == "R06":
        return [], ["L14 缺少包含 Engram 和压缩 KV 的统一 FX 捕获"], target
    if item.get("profile") and hardware(target) != item["profile"]:
        return [], ["构建与用例硬件不符"], target
    entry = item.get("entry")
    model, suite = entry or (None, "special")
    args = SimpleNamespace(build_dir=build, target_config=target, suite=suite, config="Release",
                           no_pipeline=False, download=False, checkpoint_root=ROOT/"models/official_dense",
                           checkpoint=checkpoint if ident == "R03" else None)
    issues = runner.check_environment(args, [model] if entry else [])
    prefix = [sys.executable, "-B"]
    if entry:
        cmd = prefix + [str(ROOT/"tools/run_model_tests.py"), "run", "--model", model, "--suite", suite,
                        "--build-dir", build, "--target-config", target, "--output-root", out]
        if args.checkpoint:
            cmd += ["--checkpoint", args.checkpoint]
        if ident == "R03" and not any("checkpoint missing" in i for i in issues):
            try:
                runner.validate_checkpoint(args, model)
            except (OSError, ValueError, KeyError) as e:
                issues.append(f"无法核验权重 {e}")
    else:
        script = (HERE if "probe" in item else TESTS)/item["script"]
        cmd = prefix + [script, "--build-dir", build]
        needs = [script]
        tools = ("compile","stage","export") + (("opt",) if "probe" in item or ident in ("R05", "DS-P-L0-MAX") else ())
        issues += runner.check_runtime_target(args, [], required_tools=tools)
        for key in tools:
            part, name = runner.TOOL_NAMES[key]
            required = build/part/(name+(".exe" if os.name=="nt" else ""))
            needs.append(required)
            if required.is_file() and required != runner.executable(build, "Release", key):
                issues.append(f"专项脚本与硬件校验路径不同，请使用独立构建目录 {required}")
        if "probe" in item:
            needs.extend([ROOT/"compiler/tools/ftlpu_frontend/importer.py", ROOT/"tools/run_fx_device.py"])
            cmd += ["--target-config",target,"--out",out,"--shape",*item["probe"]]
        elif ident == "R04":
            needs += [layer3/f for f in ("config.json", "provenance.json", "model.safetensors")]
            cmd += ["--target-config", target, "--layer", "3", "--seq-len", "32",
                    "--model-dir", layer3, "--output-dir", out]
        elif ident in ("R05","DS-P-L0-MAX"):
            needs += [WEIGHTS0/"provenance.json", CONFIG_DS]
            cmd += ["--target-config", target, "--weights", WEIGHTS0, "--model-config", CONFIG_DS,
                    "--output-dir", out]
        else:
            raise ValueError(f"缺少适配器 {ident}")
        issues.extend(f"缺少 {p}" for p in needs if not p.exists())
    return list(map(str, cmd)), issues, target


def verify_special(ident, out):
    if ident == "R06":
        out = out/"deepseek_v41_flash_layer14_pre_moe_decode_b32/step1"
    d = read(out/"summary.json")
    proof.require(d.get("status") == "passed", "专项脚本未报告通过")
    metrics = d["metrics"]
    proof.validate_numbers(metrics)
    stages = [out]
    if ident == "R04":
        required = {"hidden", "key_cache", "value_cache"}
        measured = {m["output"] for m in metrics if proof.measured(m)}
        proof.require(required <= measured and d["includes_ffn"] and d["layer"] == 3
                      and d["seq_len"] == 32 and not d["synthetic_weights"], "缺少完整层或 KV")
    else:
        proof.require(d.get("raw_macro") and proof.measured(metrics.get("moe_input")), "缺少 MoE 输入")
        if ident in ("R05","DS-P-L0-MAX"):
            proof.require(d["layer"] == 0 and d["sequence"] == 32 and
                          proof.measured(metrics.get("kv_state")), "缺少 S32 KV 状态")
        else:
            proof.require((d["layer"],d["batch"],d["position"],d["next_position"]) == (14,32,32,33)
                          and d["window_cache_bits_exact"] is True and d["device_indices_match_requests"] == 32,
                          "窗口 KV 或请求索引不完整")
            names = {"engram","entry","norm","qkv","global","indexer","core","tail"}
            proof.require(names == set(d["icu"]), "L14 分段证据不完整")
            stages = [out/n for n in sorted(names)]
    if ident == "R04":
        rows = {m["output"]: m for m in metrics}
        proof.require(len(rows) == len(metrics), "duplicate result")
        proof.check_comparisons(rows, required, error="nrmse", limit=.05, cosine=.999, inclusive=True)
        proof.check_device(d.get("execution_stats", {}))
    elif ident in ("R05", "DS-P-L0-MAX"):
        proof.check_pre_moe(metrics)
        proof.check_device(d.get("runtime", {}))
        frontend = out / "frontend"
        for name in ("capture.pt2", "capture_signature.json", "model.kernel.mlir", "bindings.json"):
            proof.checked_file(frontend / name)
        abi = read(frontend / "bindings.json")
        proof.require(abi.get("boundary") == "forward" and len(abi["outputs"]) == 18,
                      "L0 prefill must return all 18 captured outputs")
    elif ident == "R06":
        proof.check_comparisons(metrics, {"moe_input"}, error="relative_l2", limit=.01, cosine=.9999)
        requests = d.get("request_moe_input", [])
        proof.require(len(requests) == 32, "missing per-request comparisons")
        proof.check_comparisons(dict(enumerate(requests)), set(range(32)),
                                error="relative_l2", limit=.01, cosine=.9999)
        for stage in stages:
            proof.check_device(read(stage/"summary.json").get("runtime", {}))
        proof.require(not (d.get("engram") or {}).get("host_hash"), "host hash: partial execution only")
    else:
        raise ValueError(f"unknown model contract: {ident}")
    proof.trace(out/"runtime.pipeline.csv")
    for stage in stages:
        proof.trace(stage/"runtime.pipeline.csv")
        proof.checked_file(stage/"actual.runtime.ftlpu")
        proof.icu(stage/"runtime_icu_programs/index.csv")
    return dict(status="passed", checks=dict(numeric="passed", state="passed",
                pipeline="passed", icu="passed", performance="not_evaluated"),
                metrics=metrics, results=str(out))


def verify_probe(out, build, target, shape):
    """Recheck the actual execution files independently of the probe's pass flag."""
    execution = read(out/"execution.json")
    proof.require(execution["source"] == "torch.export" and execution["target"] == runner.digest(target),
                  "unexpected capture or target")
    for key in ("opt", "compile", "stage", "export"):
        tool = runner.executable(build, "Release", key)
        proof.require(execution["tools"][key] == runner.digest(tool), f"changed executable: {tool}")
    for f in ("capture.pt2", "capture_signature.json", "bindings.json", "model.kernel.mlir",
              "program.ftlpu", "actual.runtime.ftlpu", "runtime.pipeline.csv", "actual.0.bin"):
        proof.require(runner.digest(proof.checked_file(out/f)) == execution["artifacts"][f],
                      f"changed execution evidence: {f}")
    for i, name in enumerate(("x.bin", "w.bin")):
        proof.require(runner.digest(out/name) == execution["inputs"][i] == runner.digest(out/f"runtime_arg{i}.bin"),
                      f"changed input: {name}")
    m, k, n = shape
    proof.require((out/"actual.0.bin").stat().st_size == m*n*4 and (out/"x.bin").stat().st_size == m*k*2
                  and (out/"w.bin").stat().st_size == n*k*2, "wrong QK tensor size")
    proof.trace(out/"runtime.pipeline.csv")
    proof.icu(out/"runtime_icu_programs/index.csv", target=read(target)["target"]["name"])


def run_one(item, folder, command, target):
    work = folder/item["id"]
    work.mkdir()
    env = runner.clean_environment(work)
    env.pop("PYTHONOPTIMIZE", None)
    log = work/"execution.log"
    # The script's own output log lives under data/, separate from this launcher.
    with log.open("wb") as stream:
        completed = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env=env)
    if "entry" in item:
        report = work.joinpath("data", *item["entry"], "runner.json")
        if report.exists():
            d = read(report)
            proof.require(d["target_sha256"] == runner.digest(target), "运行目标已变化")
            if d["status"] == "passed":
                proof.require(completed.returncode == 0 and d["numeric_passed"] and
                              all(d["checks"][k] == "passed" for k in ("numeric","state","pipeline","icu")),
                              "执行退出码与验收结果不一致")
            return d
    if completed.returncode:
        return dict(status="failed", error=f"退出码 {completed.returncode}，见 {log}")
    proof.require("entry" not in item, "统一入口缺 runner.json")
    if "probe" in item:
        out = work/"data"
        d = read(out/"summary.json")
        m, k, n = item["probe"]
        proof.require(d["shape"]==[m,k,n] and d["exact_fp32"]==m*n and d["host_operations"]==0
                      and d["target_hash"]==runner.digest(target), "点积结果范围不符")
        build = Path(command[command.index("--build-dir") + 1])
        verify_probe(out, build, target, item["probe"])
        return dict(status="passed",checks=dict(numeric="passed",state="not_required",
                    pipeline="passed",icu="passed",performance="not_evaluated"),metrics=d,results=str(out))
    return verify_special(item["id"], work/"data")


def check_small(build, spec, run, folder, blocked):
    """Require every named CTest to exist and to execute, including negative hardware tests."""
    names = spec["checks"]
    config = runner.read_cache(build)
    exe = config.get("CMAKE_CTEST_COMMAND") or "ctest"
    pattern = "^(" + "|".join(re.escape(n) for n in names) + ")$"
    cmd = [exe, "--test-dir", str(build), "-C", "Release", "-R", pattern, "--output-on-failure"]
    files = [build/d/"CTestTestfile.cmake" for d in ("compiler", "runtime")]
    registry = "\n".join(f.read_text(encoding="utf8",errors="replace") for f in files if f.exists())
    missing = [n for n in names if not re.search(r"add_test\([^\n]*?\b"+re.escape(n)+r"\b",registry)]
    problems = []
    header = build/"generated/include/ftlpu/core/hardware_config.hpp"
    cmodel = Path(config.get("FTLPU_CMODEL_DIR", ROOT.parent/"FTLPU-CMODEL"))
    contracts = [header, cmodel/"include/ftlpu/core/hardware_params.hpp",
                 ROOT/"runtime/include/ftlpu/software/runtime/target_abi.hpp"]
    for name in names:
        paths = re.findall(r'add_test\([^\n]*?\b'+re.escape(name)+r'\b\S*\s+"([^"]+)"', registry)
        binaries = [Path(path) for path in paths if Path(path).is_file()]
        if not binaries:
            problems.append(f"{name} 缺可验证的可执行文件")
        elif not header.is_file() or any(p.is_file() and p.stat().st_mtime_ns > binaries[0].stat().st_mtime_ns
                                          for p in contracts):
            problems.append(f"{name} 构建未核实或已过期")
    status = "blocked" if blocked or missing or problems else "ready"
    if run and status == "ready":
        p = subprocess.run(cmd, capture_output=True, cwd=folder)
        text = (p.stdout+p.stderr).decode("utf8","replace")
        (folder/(spec["id"]+".log")).write_text(text,encoding="utf8")
        status = "passed" if not p.returncode and all(
            re.search(r":\s+"+re.escape(n)+r"\s+.*Passed",text) for n in names) else "failed"
    return dict(id=spec["id"],status=status,missing=missing,issues=problems,command=cmd)


def execute(args):
    plan = catalog()
    build = args.build_dir.resolve()
    target = (args.target_config or default_target(build)).resolve()
    profile = hardware(target)
    proof.require(fifo_target(target), "当前模型回归仅接收 FIFO 目标。请指定匹配的 FIFO 构建目录。")
    proof.require(not args.profile or args.profile==profile, f"所选目标实际属于 {profile}")
    selected = [r for r in plan["core"] if r["profile"]==profile]
    if args.case:
        if profile == "LPU32":
            selected += plan["legacy"]
        unknown = set(args.case)-{"L0","L1"}-{r["id"] for r in selected}
        proof.require(not unknown, f"用例不适用于 {profile} {sorted(unknown)}")
    if not args.case or set(args.case) & {"L0","L1"}:
        configured = default_target(build)
        proof.require(configured.is_file() and read(configured)==read(target),
                      "L0/L1 必须使用构建目录中的硬件配置")
    folder = OUT/stamp()
    folder.mkdir(parents=True)
    repos = versions(build)
    reasons = blockers(repos)
    run = args.action == "run"
    snapshot = dict(created=folder.name, profile=profile, target_hash=runner.digest(target), repositories=repos, build=str(build), target=str(target),
                    plan_hash=runner.digest(PLAN), issues=reasons, mode=args.action, core=[], lower=[])
    for level in plan["levels"][:2]:
        if not args.case or level["id"] in args.case:
            snapshot["lower"].append(check_small(build, level, run, folder, reasons))
    for item in selected:
        ident = item["id"]
        if args.case and ident not in args.case:
            continue
        row = dict(id=ident, status="blocked", checks={}, issues=[], target=str(target),
                   target_hash="", attempted=False)
        snapshot["core"].append(row)
        try:
            cmd, issues, used = setup(item, build, target, args.checkpoint, args.layer3, folder/ident/"data")
            row.update(command=cmd, issues=issues, target=str(used),
                       target_hash=runner.digest(used) if used.is_file() else "")
            if "gap" in item:
                row["status"] = "gap"
            elif not (issues or reasons):
                row["status"] = "ready"
                if run:
                    row["attempted"] = True
                    report = run_one(item, folder, cmd, used)
                    row.update({k:report[k] for k in ("status","checks","error","metrics","state_metrics","results")
                                if k in report})
                    if row["status"] == "passed":
                        trace = Path(row["results"])/("pipeline.csv" if ident == "R02" else "runtime.pipeline.csv")
                        row["trace_sha256"] = runner.digest(trace)
                    proof.require(row["target_hash"] == runner.digest(used), "运行中目标配置变更")
        except (ValueError, OSError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
            row.update(status="incomplete",error=str(exc))
            if not row["attempted"]:
                row["issues"].append(str(exc))
        print(ident, row["status"], " / ".join(row["issues"])[:280])
    if run and versions(build) != repos:
        snapshot["issues"].append("运行中版本或合并状态变化，请重新验证")
    runner.write_json(folder/"snapshot.json", snapshot)
    if run and not snapshot["issues"]:
        probes={r["id"] for r in selected if "probe" in r}
        for row in snapshot["core"]:
            if row["id"] in probes and row["status"]=="passed":
                score_performance(folder,row)
    print(folder)
    if snapshot["issues"]:
        print(*snapshot["issues"],sep="\n")
    good = "passed" if run else "ready"
    return int(bool(snapshot["issues"]) or any(r["status"] != good for r in snapshot["core"]+snapshot["lower"]))


def same_revision(snapshot, repos):
    return (not snapshot["issues"] and snapshot["repositories"] == repos and clean(repos)
            and snapshot["plan_hash"] == runner.digest(PLAN))


def attempt_summary(folder, snapshot, row):
    """The last attempt on each hardware profile is diagnostic, never an acceptance gate."""
    target = Path(row.get("target", ""))
    info = dict(run=folder.name, build=Path(snapshot["build"]).name,
                hash=row.get("target_hash", ""), config=target.name,
                state=row["status"], reason="", stage="")
    if row["status"] != "failed":
        return info
    log = folder/row["id"]/"execution.log"
    if log.is_file() and log.resolve().is_relative_to(OUT.resolve()):
        with log.open("rb") as f:
            f.seek(max(0,log.stat().st_size-65536))
            text = f.read().decode("utf8", "replace")
        for marker, message in (
                ("only FIFO transpose supports packed SXM macros", "SXM 转置宏要求 FIFO"),
                ("native MXM requires NMX2 images", "未生成原生 NMX2 矩阵程序")):
            if marker in text:
                info.update(reason=message, stage="编译失败")
                break
    return info


def dashboard(cases):
    """Historical case rows never serve as current run evidence."""
    plan = catalog()
    plan.pop("legacy")
    available = {c["key"] for c in cases}
    if any(c["key"] not in available for c in plan["core"]):
        return None  # stand-alone historical workbook / migration preview
    recent = sorted(OUT.glob("*/snapshot.json"), reverse=True)
    latest, lower, execution, profiles = {}, {}, {}, {}
    last = None
    expected = {r["id"]:r["profile"] for r in plan["core"]}
    builds = {}
    for path in recent:
        snap = read(path)
        profile = snap.get("profile")
        if profile not in PROFILES:
            continue
        builds.setdefault(profile,snap["build"])
        if not snap["lower"] and not any(r["id"] in expected for r in snap["core"]):
            continue
        if last is None:
            last = snap
        for row in snap["core"]:
            if expected.get(row["id"]) != profile:
                continue
            latest.setdefault(row["id"], (snap, row))
            if snap["mode"] == "run" and row.get("attempted",row["status"] not in ("blocked","gap")):
                execution.setdefault(row["id"], (snap,row))
                by_target = profiles.setdefault(row["id"], {})
                key = row.get("target_hash")
                if key and key not in by_target and len(by_target) < 6:
                    by_target[key] = attempt_summary(path.parent,snap,row)
        for row in snap["lower"]:
            lower.setdefault((profile,row["id"]), (snap,row))
    build = Path(last["build"]) if last else runner.default_build()
    repos = versions(build)
    plan.update(repositories=repos, blockers=blockers(repos), clean=clean(repos),
                last=last["created"] if last else "", build=build.name)
    plan["builds"] = {p:Path(b).name for p,b in builds.items()}
    for item in plan["core"]:
        build = Path(builds.get(item["profile"],""))
        ident = item["id"]
        item.update(result="unrun", readiness="unchecked", issues=[], checks={})
        item["profiles"] = list(profiles.get(ident,{}).values())
        if ident in latest:
            snap,row = latest[ident]
            item["issues"] = row["issues"]
            item["config"] = row.get("target","")
            item["build_dir"] = snap["build"]
            changed = (row.get("target_hash") and
                       (not Path(row["target"]).is_file() or runner.digest(Path(row["target"]))!=row["target_hash"]
                        or not fifo_target(Path(row["target"]))))
            item["readiness"] = ("stale" if snap["repositories"] != repos or
                                 snap["plan_hash"] != runner.digest(PLAN) or Path(snap["build"])!=build or changed else
                                 "blocked" if blockers(repos) or row["issues"] or row["status"] == "blocked" else "ready")
        if "gap" in item:
            item.update(readiness="gap", issues=[item["gap"]])
        elif ident in execution:
            snap,row = execution[ident]
            state = row["status"]
            current = same_revision(snap, repos) and Path(snap["build"]) == build
            target = Path(row["target"])
            current = (current and target.is_file() and runner.digest(target) == row["target_hash"]
                       and latest[ident][1].get("target_hash") == row["target_hash"])
            current = current and item["readiness"] == "ready"
            if state == "passed" and not current:
                state = "historical"
            item.update(result=state, checks=row["checks"], run=snap["created"], current=current,
                        error=row.get("error",""), target=row["target_hash"])
            if row.get("results"):
                trace = Path(row["results"])/("pipeline.csv" if ident=="R02" else "runtime.pipeline.csv")
                if trace.is_file() and trace.resolve().is_relative_to(OUT.resolve()):
                    item["trace"] = str(trace.resolve())
            if state in ("passed", "historical"):
                item["metrics"] = {k:row[k] for k in ("metrics","state_metrics") if k in row}
            perf = OUT/snap["created"]/ident/"performance.json"
            if perf.exists():
                performance = read(perf)
                if (performance.get("id")==ident and performance.get("contract")==snap["plan_hash"]
                        and performance.get("target_hash")==row["target_hash"]
                        and performance.get("trace_sha256")==row.get("trace_sha256")):
                    item["performance"] = performance
                else:
                    item["issues"] = [*item["issues"], "性能文件与本次执行不匹配"]
    for level in plan["levels"]:
        level["targets"] = {}
        for profile in PROFILES:
            if (profile,level["id"]) not in lower:
                continue
            snap,row = lower[profile,level["id"]]
            build = Path(builds[profile])
            status = row["status"]
            if (snap["repositories"] != repos or Path(snap["build"]) != build or snap["plan_hash"] != runner.digest(PLAN)
                or not Path(snap["target"]).is_file() or runner.digest(Path(snap["target"])) != snap.get("target_hash")
                or not fifo_target(Path(snap["target"]))):
                status = "stale"
            elif status == "passed" and not same_revision(snap,repos):
                status = "historical"
            level["targets"][profile]=dict(result=status,missing=row["missing"],issues=row.get("issues",[]))
    for row in plan["coverage"]:
        row["registered"] = sum(key in available for key in row["keys"])
    return plan


def measured_run(folder, ident, metadata):
    """Measure only a verified trace, using explicit boundaries, topology and logical MACs."""
    from lpu32_trace_utilization import measure_trace
    snapshot = read(folder/"snapshot.json")
    row = next((r for r in snapshot["core"] if r["id"] == ident), None)
    proof.require(snapshot["mode"] == "run" and row and row["status"] == "passed"
                  and not snapshot["issues"], "需要已通过数值、状态、流水与 ICU 核验的运行")
    directory = Path(row["results"]).resolve()
    proof.require(directory.is_relative_to(folder.resolve()), "结果不属于指定运行")
    trace = directory/("pipeline.csv" if ident == "R02" else "runtime.pipeline.csv")
    proof.require(runner.digest(trace) == row["trace_sha256"], "流水图在运行后发生变化")
    for field in ("mxm_per_side","vxm_slots","mac_per_mxm_cycle","ready_exclusive","logical_macs"):
        proof.require(type(metadata.get(field)) is int and metadata[field] > 0, f"缺少正整数 {field}")
    proof.require(type(metadata.get("readback_cycles")) is int and metadata["readback_cycles"] >= 0,
                  "需单列末次回读")
    proof.require(re.fullmatch(r"[a-f0-9]{64}", metadata.get("inputs_sha256","")), "需输入及权重指纹")
    proof.require(str(metadata.get("source","")).strip(), "请提供边界与算量依据")
    side, vxm = metadata["mxm_per_side"],metadata["vxm_slots"]
    measured = measure_trace(directory,metadata["ready_exclusive"],mxms_per_hemisphere=side,
                             vxm_slots=vxm, sfu_slots=metadata.get("sfu_slots",0), trace_name=trace.name)
    wall,net = measured["input_to_output_ready"],measured["compute_window"]
    proof.require(0 < net["cycles"] <= wall["cycles"], "无有效设备调用或窗口无效")
    for w in (wall,net):
        w["mac"] = metadata["logical_macs"]/(2*side*metadata["mac_per_mxm_cycle"]*w["cycles"])
        proof.require(0 <= w["mac"] <= w["mxm"]+1e-10 and 0 <= w["mxm"] <= 1 and
                      0 <= w["vxm"] <= 1, "资源占用不符合容量，请核对时间和算量")
    return dict(id=ident, target_hash=row["target_hash"], trace_sha256=row["trace_sha256"],
                contract=snapshot["plan_hash"], meta=metadata, total=wall, net=net)


def score_performance(folder, row):
    """Single-call score probes have an explicit final C2C readback."""
    import csv
    import hashlib
    out = Path(row["results"])
    target = Path(row["target"])
    proof.require(runner.digest(target)==row["target_hash"], "硬件文件已变更")
    config = read(target)
    t = config["topology"]
    m,k,n = row["metrics"]["shape"]
    with (out/"runtime.pipeline.csv").open(encoding="utf-8-sig", newline="") as src:
        events = [r for r in csv.DictReader(src) if r["resource"] in
                  ("Session.Invocation","C2C.HostOutput","C2C.HostInput")]
    [call] = [r for r in events if r["resource"]=="Session.Invocation"]
    [readback] = [r for r in events if r["resource"]=="C2C.HostOutput"]
    proof.require(int(call["end"])==int(readback["start"]) and
                  min(int(r["start"]) for r in events if r["resource"]=="C2C.HostInput")==0 and
                  all(int(r["inner_count"])==int(r["outer_count"])==1 for r in (call, readback)),
                  "点积测试要求单次设备调用并单列诊断回读")
    sha = hashlib.sha256((out/"x.bin").read_bytes()+(out/"w.bin").read_bytes()).hexdigest()
    meta = dict(mxm_per_side=config["throughput"]["mxms_per_hemisphere"],
                vxm_slots=config["vxm"]["alus"] + config["vxm"].get("sfus",0),
                sfu_slots=config["vxm"].get("sfus",0),
                mac_per_mxm_cycle=(t["tiles_per_slice"]*t["lanes_per_tile"])**2,
                logical_macs=m*k*n, ready_exclusive=int(call["end"]),
                readback_cycles=int(readback["end"])-int(readback["start"]), inputs_sha256=sha,
                source=f"QKᵀ {m}×{k}×{n}，输入 x.bin、w.bin。按硬件拓扑和实际流水，调用 [{call['start']},{call['end']})。")
    perf = measured_run(folder,row["id"],meta)
    with (folder/row["id"]/"performance.json").open("x",encoding="utf8") as f:
        json.dump(perf,f,ensure_ascii=False,indent=2,allow_nan=False)
    return perf


def compare(now, base):
    for key in ("id","target_hash","contract"):
        proof.require(now[key]==base[key], f"对照条件不同 {key}")
    for key in ("mxm_per_side","vxm_slots","mac_per_mxm_cycle","logical_macs","inputs_sha256"):
        proof.require(now["meta"][key] == base["meta"][key], f"对照条件不同 {key}")
    return {k:now["total"][k]-base["total"][k] for k in ("cycles","mxm","vxm","mac")}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    p = cli.add_subparsers(dest="action",required=True)
    plan = catalog()
    choices = [x["id"] for x in plan["core"]+plan["legacy"]]
    for cmd in ("check","run"):
        sub = p.add_parser(cmd)
        sub.add_argument("--case",action="append", choices=["L0","L1"]+choices)
        sub.add_argument("--build-dir",type=Path)
        sub.add_argument("--target-config",type=Path,help="仅支持 FIFO，配置必须与运行时构建一致")
        sub.add_argument("--profile", choices=PROFILES, help="限制实际硬件，默认从 JSON 识别")
        sub.add_argument("--checkpoint",type=Path,help="verified Qwen3.5 layer 0")
        sub.add_argument("--layer3",type=Path,default=ROOT/"tmp/models/Qwen3.5-0.8B-layer3")
    measure = p.add_parser("measure")
    measure.add_argument("run")
    measure.add_argument("case",choices=choices)
    measure.add_argument("metadata",type=Path)
    measure.add_argument("--baseline")
    args=cli.parse_args()
    if args.action != "measure":
        if args.checkpoint:
            args.checkpoint=args.checkpoint.resolve()
        args.layer3=args.layer3.resolve()
        if args.build_dir is None:
            args.build_dir=ROOT/"build-max" if args.profile=="LPU-MAX" else default_fifo_build()
        return execute(args)
    for stamp_id in (args.run,args.baseline):
        if stamp_id is not None:
            proof.require(re.fullmatch(r"\d{8}T\d{12}Z",stamp_id),"无效运行 ID")
    base = OUT/args.run
    result = measured_run(base,args.case,read(args.metadata))
    if args.baseline:
        result["delta"] = compare(result,read(OUT/args.baseline/args.case/"performance.json"))
        result["baseline"] = args.baseline
    with (base/args.case/"performance.json").open("x", encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError,ValueError,KeyError,RuntimeError,subprocess.SubprocessError) as exc:
        sys.exit(str(exc))

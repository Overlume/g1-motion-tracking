#!/usr/bin/env python3
"""LAB33：误差预算完成度（QC）重算。

读已有 rollout 的逐帧 metrics.csv，计算：
  QC@X   = 在 20 s 片段内、处于「MPKPE <= X 且 root_err <= X」的时间比例
  TTFB@X = 首次越界时间（秒）；若一直未越界，等于该 rollout 的存活时长
默认 X = 20 cm；另报 15 / 25 cm 作上下文。

用法：
  python scripts/lab33_quality.py [--spec spec.json] [--out runs/YYYYMMDD-NNN-lab33-quality]
spec 缺省用内置 ARM/ SELF 列表（相对仓库根目录）。
"""
import argparse
import csv
import json
import os
import sys
from statistics import mean, median

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_SPEC = {
    "budgets_cm": [15, 20, 25],
    "primary_cm": 20,
    "arms": [
        {"name": "M4", "note": "1 段 / 999 帧", "eval": "runs/20261126-001-lab28-window-curve/eval/m4/w040"},
        {"name": "LAB27", "note": "2 段 / 1999 帧", "eval": "runs/20261126-001-lab28-window-curve/eval/lab27/w040"},
        {"name": "near", "note": "3 段 / 2999 帧", "eval": "runs/20261129-002-lab31-nearfar/eval/near/w040"},
        {"name": "far", "note": "3 段 / 2999 帧", "eval": "runs/20261129-002-lab31-nearfar/eval/far/w040"},
        {"name": "LAB30", "note": "5 段 / 4999 帧", "eval": "runs/20261129-001-lab30-loo/eval/lab30/w040"},
        {"name": "two", "note": "2 段 / 2999 帧", "eval": "runs/20261130-001-lab32-twoseg/eval/two/w040"},
    ],
    "self": [
        {"name": "two@s80_120", "note": "in-sample 自检", "eval": "runs/20261130-001-lab32-twoseg/eval/two/s80_120"},
        {"name": "near@w020", "note": "in-sample 自检", "eval": "runs/20261129-002-lab31-nearfar/eval/near/w020"},
    ],
}


def find_runs(eval_dir):
    """返回 [(seed, metrics_csv_path)]，按种子排序。"""
    out = []
    if not os.path.isdir(eval_dir):
        return out
    for name in sorted(os.listdir(eval_dir)):
        if not name.startswith("seed"):
            continue
        p = os.path.join(eval_dir, name, "metrics.csv")
        if os.path.isfile(p):
            try:
                seed = int(name[4:])
            except ValueError:
                continue
            out.append((seed, p))
    return out


def read_rollout(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def first_done(rows):
    for i, r in enumerate(rows):
        if str(r.get("done", "")).strip().lower() in ("true", "1"):
            return i
    return None


def qc_rollout(rows, budget_cm):
    """返回 dict：qc（占整段 20 s 的比例）、ttfb（秒）、episode（秒）、budget_frac_ep。"""
    dt = 0.02
    end = first_done(rows)
    episode = rows if end is None else rows[:end]
    ep_s = len(episode) * dt
    if not episode:
        return {"qc": 0.0, "ttfb": 0.0, "episode_s": 0.0, "budget_frac_ep": 0.0, "steps": len(rows)}
    good = 0
    ttfb = None
    for i, r in enumerate(episode):
        mp = float(r["mpkpe_cm"])
        rt = float(r["root_err_cm"])
        if mp <= budget_cm and rt <= budget_cm:
            good += 1
        elif ttfb is None:
            ttfb = (i + 1) * dt
    total_s = len(rows) * dt
    return {
        "qc": good / len(rows),
        "ttfb": ep_s if ttfb is None else ttfb,
        "episode_s": ep_s,
        "budget_frac_ep": good / len(episode),
        "steps": len(rows),
        "died": end is not None,
    }


def aggregate(arm, spec):
    eval_dir = os.path.join(REPO, arm["eval"])
    runs = find_runs(eval_dir)
    if not runs:
        return {"name": arm["name"], "note": arm["note"], "error": "no seed*/metrics.csv under " + arm["eval"]}
    per_seed = []
    completion = []
    for seed, path in runs:
        rows = read_rollout(path)
        rec = {"seed": seed}
        for b in spec["budgets_cm"]:
            rec["qc%d" % b] = qc_rollout(rows, b)["qc"]
        d = qc_rollout(rows, spec["primary_cm"])
        rec.update({"qc": d["qc"], "ttfb": d["ttfb"], "episode_s": d["episode_s"], "died": d["died"]})
        # summary.json 里的完成度（若存在）
        sp = os.path.join(os.path.dirname(path), "summary.json")
        if os.path.isfile(sp):
            try:
                s = json.load(open(sp, encoding="utf-8"))
                completion.append(float(s.get("track_completion", 1.0)))
            except Exception:
                pass
        per_seed.append(rec)
    b0 = "qc%d" % spec["primary_cm"]
    return {
        "name": arm["name"],
        "note": arm["note"],
        "n": len(per_seed),
        "completion": round(mean(completion), 3) if completion else None,
        "qc": round(mean(x["qc"] for x in per_seed), 3),
        "qc1560": round(mean(x["qc15"] for x in per_seed), 3),
        "qc2560": round(mean(x["qc25"] for x in per_seed), 3),
        "ttfb": round(mean(x["ttfb"] for x in per_seed), 2),
        "ttfb_med": round(median(x["ttfb"] for x in per_seed), 2),
        "episode_s": round(mean(x["episode_s"] for x in per_seed), 2),
        "died_frac": round(sum(1 for x in per_seed if x["died"]) / len(per_seed), 3),
        "per_seed": per_seed,
    }


def verdict(arms, selfs, spec):
    if any("error" in a for a in arms + selfs):
        return "(X)", "有 eval 目录缺数据（见 json 的 error 字段），先修路径再判"
    gate = [s for s in selfs if s["qc"] < 0.95]
    if gate:
        return "(X)", "自检窗 QC%s < 0.95：%s -> 脚本或数据有问题，先查（预期 in-sample 几乎全在预算内）" % (
            spec["primary_cm"], ", ".join("%s=%.3f" % (s["name"], s["qc"]) for s in gate))
    by = {a["name"]: a for a in arms}
    if not all(k in by for k in ("near", "far")):
        return "(X)", "缺 near / far 臂，无法按预注册判据判"
    lo = min(by["near"]["qc"], by["far"]["qc"])
    hi = max(by["near"]["qc"], by["far"]["qc"])
    if lo >= 0.90:
        return "(A)", "3 段臂 QC%s 均 >= 0.90（%.2f / %.2f）：精度损失小，旧完成度可继续当主指标" % (
            spec["primary_cm"], by["near"]["qc"], by["far"]["qc"])
    if lo >= 0.60:
        return "(B)", "3 段臂 QC%s 在 0.60-0.90（%.2f / %.2f）：完成度虚高 1-4 成，必须换尺（QC 为主指标）" % (
            spec["primary_cm"], by["near"]["qc"], by["far"]["qc"])
    return "(C)", "3 段臂 QC%s 有臂 < 0.60（%.2f / %.2f）：精度严重虚高，方法侧应优先修精度" % (
        spec["primary_cm"], by["near"]["qc"], by["far"]["qc"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    spec = DEFAULT_SPEC
    if args.spec:
        spec = json.load(open(args.spec, encoding="utf-8"))
    os.makedirs(args.out, exist_ok=True)
    arms = [aggregate(a, spec) for a in spec["arms"]]
    selfs = [aggregate(a, spec) for a in spec["self"]]
    tag, reason = verdict(arms, selfs, spec)
    obj = {"primary_cm": spec["primary_cm"], "budgets_cm": spec["budgets_cm"], "verdict_tag": tag,
           "verdict_reason": reason, "arms": arms, "self": selfs}
    with open(os.path.join(args.out, "lab33_quality.json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

    lines = ["# LAB33 误差预算完成度（QC@%d cm）" % spec["primary_cm"], "",
             "定义：在 20 s 片段内，MPKPE 与 root_err 同时 <= %d cm 的步数 / 1000 步；TTFB 为首次越界时间。" % spec["primary_cm"],
             "", "## 1. 主表（w040，种子 101-110）", "",
             "| 臂 | 说明 | n | 旧完成度 | QC@15 | **QC@20** | QC@25 | TTFB@20 (s) | 存活 (s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        if "error" in a:
            lines.append("| %s | %s | - | - | - | - | - | - | ERROR: %s |" % (a["name"], a["note"], a["error"]))
            continue
        lines.append("| %s | %s | %d | %s | %.3f | **%.3f** | %.3f | %.2f | %.2f |" % (
            a["name"], a["note"], a["n"], "-" if a["completion"] is None else "%.3f" % a["completion"],
            a["qc1560"], a["qc"], a["qc2560"], a["ttfb"], a["episode_s"]))
    lines += ["", "## 2. 自检门（in-sample 窗应几乎全在预算内）", "",
              "| 窗 | 说明 | n | QC@20 | TTFB@20 (s) |", "|---|---|---|---|---|"]
    for s in selfs:
        if "error" in s:
            lines.append("| %s | %s | - | ERROR | - |" % (s["name"], s["note"]))
        else:
            lines.append("| %s | %s | %d | %.3f | %.2f |" % (s["name"], s["note"], s["n"], s["qc"], s["ttfb"]))
    lines += ["", "## 3. 判定", "", "**%s** %s" % (tag, reason), ""]
    lines += ["## 4. 逐种子（QC@%d）" % spec["primary_cm"], ""]
    seeds = sorted({x["seed"] for a in arms if "per_seed" in a for x in a["per_seed"]})
    if seeds:
        hdr = "| 臂 | " + " | ".join("s%d" % s for s in seeds) + " |"
        lines += [hdr, "|" + "---|" * (len(seeds) + 1)]
        for a in arms:
            if "per_seed" not in a:
                continue
            m = {x["seed"]: x for x in a["per_seed"]}
            row = " | ".join(("%.2f" % m[s]["qc"]) if s in m else "-" for s in seeds)
            lines.append("| %s | %s |" % (a["name"], row))
    with open(os.path.join(args.out, "lab33_quality.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\n[json] %s" % os.path.join(args.out, "lab33_quality.json"))


if __name__ == "__main__":
    main()


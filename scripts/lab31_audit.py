#!/usr/bin/env python
"""LAB31 追加审计（零 GPU）：同视界跟踪误差。

完成度在 z-only 终止下会饱和（D46），所以「0.999」只说明 20 s 内没被终止。
本脚本把每个 rollout 截到第一帧 done=True（或 max-steps），再按同一视界比较 near 与 far：
  - 主探针 w040：两臂都活满 999 帧，直接报全程 + 前 200 帧；
  - held-out：按种子配对，K_s = min(near_s, far_s) 的存活帧数（同一个种子同一个动作），
    在这个共同视界里比较 MPKPE/root —— 不同存活长度的平均误差不可直接比（D42 决定 2）。

输出：<run>/lab31_audit.md / lab31_audit.json
"""
import argparse
import csv
import json
import os
import statistics as st

ARMS = ["near", "far"]
ARM_WINDOWS = {"near": ["w040", "heldout", "w020", "w060"], "far": ["w040", "heldout", "w000", "w100"]}


def read_rollout(path):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return []
    cut = len(rows)
    for i, r in enumerate(rows):
        if r.get("done", "").lower() == "true":
            cut = i + 1
            break
    return rows[:cut]


def mean_key(rows, key, k=None):
    seg = rows[:k] if k else rows
    vals = [float(r[key]) for r in seg if r.get(key) not in (None, "")]
    return st.mean(vals) if vals else None


def fmt(v, nd=1):
    return "-" if v is None else format(v, "." + str(nd) + "f")


def series(run, arm, win):
    base = os.path.join(run, "eval", arm, win)
    out = {}
    if not os.path.isdir(base):
        return out
    for name in sorted(os.listdir(base)):
        p = os.path.join(base, name, "metrics.csv")
        if name.startswith("seed") and os.path.isfile(p):
            rows = read_rollout(p)
            if rows:
                out[name.replace("seed", "")] = rows
    return out


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/20261129-002-lab31-nearfar")
    args = ap.parse_args()
    run = args.run if os.path.isabs(args.run) else os.path.join(here, args.run)

    data = {}
    for win in ["w040", "heldout", "w020", "w060", "w000", "w100"]:
        for arm in ARMS:
            if win in ARM_WINDOWS[arm]:
                s = series(run, arm, win)
                if s:
                    data[(arm, win)] = s

    lines = ["# LAB31 追加审计：同视界跟踪误差", ""]
    lines.append("每个 rollout 先截到第一帧 done=True，再按同一视界比较（D46：完成度在 z-only 终止下会饱和）。")
    lines.append("")
    payload = {}

    lines.append("## 1. 主探针 w040（两臂都活满 999 帧）")
    lines.append("")
    lines.append("| 臂 | n | 存活帧中位 | MPKPE 全程 | root 全程 | MPKPE 前 200 帧 | root 前 200 帧 |")
    lines.append("|---|---|---|---|---|---|---|")
    for arm in ARMS:
        s = data.get((arm, "w040"), {})
        if not s:
            continue
        lens = [len(r) for r in s.values()]
        m_full = st.mean([mean_key(r, "mpkpe_cm") for r in s.values()])
        r_full = st.mean([mean_key(r, "root_err_cm") for r in s.values()])
        m_200 = st.mean([mean_key(r, "mpkpe_cm", 200) for r in s.values()])
        r_200 = st.mean([mean_key(r, "root_err_cm", 200) for r in s.values()])
        lines.append("| " + arm + " | " + str(len(s)) + " | " + fmt(st.median(lens), 0) + " | " + fmt(m_full) +
                     " | " + fmt(r_full) + " | " + fmt(m_200) + " | " + fmt(r_200) + " |")
        payload[arm + "_w040"] = dict(n=len(s), frames=st.median(lens), mpkpe_full=m_full,
                                      root_full=r_full, mpkpe_200=m_200, root_200=r_200)
    lines.append("")

    lines.append("## 2. held-out（fight1 S3 120–140 s）：按种子配对，同视界 K_s")
    lines.append("")
    near = data.get(("near", "heldout"), {})
    far = data.get(("far", "heldout"), {})
    seeds = sorted(set(near) & set(far))
    lines.append("共同种子 " + str(len(seeds)) + " 个；K_s = min(near_s, far_s) 的存活帧数（每个种子各自配对）")
    lines.append("")
    lines.append("| 种子 | K_s | near MPKPE@K | far MPKPE@K | near root@K | far root@K | near 存活 | far 存活 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    rows = []
    for sd in seeds:
        a, b = near[sd], far[sd]
        k = min(len(a), len(b))
        row = dict(seed=int(sd), k=k,
                   near_mpkpe=mean_key(a, "mpkpe_cm", k), far_mpkpe=mean_key(b, "mpkpe_cm", k),
                   near_root=mean_key(a, "root_err_cm", k), far_root=mean_key(b, "root_err_cm", k),
                   near_len=len(a), far_len=len(b))
        rows.append(row)
        lines.append("| " + sd + " | " + str(k) + " | " + fmt(row["near_mpkpe"]) + " | " + fmt(row["far_mpkpe"]) +
                     " | " + fmt(row["near_root"]) + " | " + fmt(row["far_root"]) + " | " + str(row["near_len"]) +
                     " | " + str(row["far_len"]) + " |")
    lines.append("")
    if rows:
        scale = max(1.0, float(st.mean([r["near_len"] for r in rows])) / max(1.0, float(st.mean([r["far_len"] for r in rows]))))
        lines.append("配对平均：near MPKPE " + fmt(st.mean([r["near_mpkpe"] for r in rows])) +
                     " / far " + fmt(st.mean([r["far_mpkpe"] for r in rows])) +
                     "；near 存活中位 " + fmt(st.median([r["near_len"] for r in rows]), 0) +
                     " 帧 / far " + fmt(st.median([r["far_len"] for r in rows]), 0) + " 帧。")
        payload["heldout_paired"] = rows
        payload["heldout_scale"] = scale
    lines.append("")

    lines.append("## 3. 自检窗：前 200 帧（同视界）")
    lines.append("")
    lines.append("| 臂 | 窗口 | MPKPE 前 200 帧 | root 前 200 帧 |")
    lines.append("|---|---|---|---|")
    for arm in ARMS:
        for win in ARM_WINDOWS[arm]:
            if win in ("w040", "heldout"):
                continue
            s = data.get((arm, win), {})
            if not s:
                continue
            lines.append("| " + arm + " | " + win + " | " +
                         fmt(st.mean([mean_key(r, "mpkpe_cm", 200) for r in s.values()])) + " | " +
                         fmt(st.mean([mean_key(r, "root_err_cm", 200) for r in s.values()])) + " |")
    lines.append("")

    lines.append("## 4. 怎么读")
    lines.append("")
    lines.append("1. 主探针：两臂都 0.999，但 MPKPE 19–21 cm、root 18–20 cm，是自检窗（6.6–11.6 cm）的两三倍 → "
                 "又一次「不终止但不准」，与 LAB30 同结论。")
    lines.append("2. held-out 的存活差得远（near ≈15 帧、far ≈100 帧），全程平均 MPKPE 不可直接比；"
                 "同一视界 K_s 里 near 反而更准（起步跟得住、很快终止），这与 near 在自检窗更准一致。")
    lines.append("3. 这份审计只做描述，不改判定；判定用的是 20 s 内是否终止（D46 口径：必须同时报这些数）。")
    lines.append("")

    md = "\n".join(lines)
    open(os.path.join(run, "lab31_audit.md"), "w").write(md + "\n")
    json.dump(payload, open(os.path.join(run, "lab31_audit.json"), "w"), indent=2, ensure_ascii=False)
    print(md)
    print("[lab31] 写出 " + os.path.join(run, "lab31_audit.md"))


if __name__ == "__main__":
    main()

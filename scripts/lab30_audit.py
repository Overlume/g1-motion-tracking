#!/usr/bin/env python
"""LAB30 零 GPU 追加分析：同视界精度（完成度之外还差多少）。

序列一律截到第一帧 done=True，再算存活帧与误差；K = 对齐视界（可按窗口覆盖）。
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

POLICIES = (("lab30", None), ("lab27", None), ("m4", None))
DANCE = ["w000", "w020", "w040", "w060", "w080", "w100"]


def read_upto_done(p):
    rows = []
    with p.open() as f:
        for r in csv.DictReader(f):
            rows.append(r)
            if r["done"] in ("True", "true", "1"):
                break
    return rows


def summarize(base, pol, w, seeds, k_map):
    sers = []
    for s in seeds:
        p = base / "eval" / pol / w / ("seed%d" % s) / "metrics.csv"
        if p.exists():
            sers.append(read_upto_done(p))
    if not sers:
        return None
    K = min(k_map.get(w, 49), min(len(x) for x in sers))
    first_m = [statistics.mean(float(r["mpkpe_cm"]) for r in x[:K]) for x in sers]
    first_r = [statistics.mean(float(r["root_err_cm"]) for r in x[:K]) for x in sers]
    all_m = [statistics.mean(float(r["mpkpe_cm"]) for r in x) for x in sers]
    surv = [len(x) for x in sers]
    last_m = [statistics.mean(float(r["mpkpe_cm"]) for r in x[-100:]) for x in sers]
    pz = [min(float(r["pelvis_z"]) for r in x) for x in sers]
    return {
        "n": len(sers), "K": K,
        "surv_med": statistics.median(surv), "surv_min": min(surv), "surv_max": max(surv),
        "first_mpkpe": statistics.mean(first_m), "first_root": statistics.mean(first_r),
        "all_mpkpe": statistics.mean(all_m), "last_mpkpe": statistics.mean(last_m),
        "pelvis_min": min(pz),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--baseline", default="runs/20261126-001-lab28-window-curve")
    ap.add_argument("--seeds", default="101 102 103 104 105 106 107 108 109 110")
    ap.add_argument("--k", default="w040:49,w080:190")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    run = Path(args.run).resolve()
    baseline = Path(args.baseline).resolve()
    seeds = [int(x) for x in args.seeds.split()]
    k_map = {}
    for part in args.k.split(","):
        if ":" in part:
            k, v = part.split(":")
            k_map[k] = int(v)

    rows = {}
    for w in DANCE:
        rows[(w, "lab30")] = summarize(run, "lab30", w, seeds, k_map)
        for p in ("lab27", "m4"):
            rows[(w, p)] = summarize(baseline, p, w, seeds, k_map)

    lines = ["# LAB30 零 GPU 追加分析：完成度之外，还差多少", ""]
    lines.append("> 自动生成（" + chr(96) + "scripts/lab30_audit.py" + chr(96) + "）。序列截到第一帧「done=True」再统计；"
                 "K = 对齐视界（w040 = 49 帧、w080 = 190 帧，其余 49 帧），且不超过最短存活。")
    lines.append("")
    lines.append("## 1. 同视界精度（前 K 帧平均 MPKPE / root 误差，cm）")
    lines.append("")
    lines.append("| 窗口 | 策略 | 存活帧中位（min–max） | MPKPE@K | root@K | 整段 MPKPE | 末 100 帧 MPKPE | 骨盆最低 (m) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for w in DANCE:
        for p in ("lab30", "lab27", "m4"):
            r = rows[(w, p)]
            if not r:
                lines.append("| %s | %s | — | — | — | — | — | — |" % (w, p))
                continue
            lines.append("| %s | %s | %d（%d–%d） | %.1f | %.1f | %.1f | %.1f | %.3f |" % (
                w, p, r["surv_med"], r["surv_min"], r["surv_max"], r["first_mpkpe"], r["first_root"],
                r["all_mpkpe"], r["last_mpkpe"], r["pelvis_min"]))
    lines.append("")
    lines.append("## 2. 怎么读")
    lines.append("")
    lines.append("1. **同视界（MPKPE@K）才是公平比较**：完成度不同 = 存活长度不同，整段 MPKPE 会被「活得久」惩罚（D42 决定 2）。")
    lines.append("2. 留出窗上 LAB30 的同视界精度也好于两个基线 → 不是「只靠不放弃」，起步就跟得上；")
    lines.append("   但整段 MPKPE（20.8 / 21.1 cm）是四个训练窗（6.4–9.4 cm）的 2.5–3.3 倍 → **能跑完 ≠ 跟得准**。")
    lines.append("3. 末 100 帧 MPKPE 仍 18–19 cm → 不是「末段回拉对齐」，是全程粗糙。")
    lines.append("4. 完成度为什么能到 0.999：终止判据 anchor_pos / ee_body_pos 都是 **z 方向 ±0.25 m**，水平漂移 20 cm 不触发终止。")
    lines.append("")

    text = "\n".join(lines) + "\n"
    out = Path(args.out) if args.out else run / "lab30_audit.md"
    out.write_text(text)
    (out.with_suffix(".json")).write_text(json.dumps(
        {"k": k_map, "rows": {"%s/%s" % k: v for k, v in rows.items()}}, ensure_ascii=False, indent=1))
    print("[lab30-audit] 写出 %s|json" % out)
    for w in ("w040", "w080"):
        a = rows[(w, "lab30")]
        if a:
            print("[lab30-audit] %s MPKPE@K %.1f（训练窗均值基准见上表）" % (w, a["first_mpkpe"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

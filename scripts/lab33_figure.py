#!/usr/bin/env python3
"""LAB33 图：完成度 vs QC@20；以及 near/far 逐种子 QC@20 配对。

只读 runs/20261130-002-lab33-quality/lab33_quality.json，不重算、不训练。
用法：environment/.venv/bin/python scripts/lab33_figure.py
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C_REF = "#9e9e9e"
C_BAD = "#d1372b"
C_OK = "#2b6cb0"
C_PUR = "#6a3d9a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="runs/20261130-002-lab33-quality/lab33_quality.json")
    ap.add_argument("--out", default="outputs/figures/lab33_quality.png")
    args = ap.parse_args()

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = args.json if os.path.isabs(args.json) else os.path.join(here, args.json)
    with open(src, encoding="utf-8") as f:
        spec = json.load(f)

    arms = {a["name"]: a for a in spec["arms"]}
    order = ["M4", "LAB27", "near", "far", "LAB30", "two"]
    notes = {
        "M4": "M4\n1 seg / 999 f",
        "LAB27": "LAB27\n2 seg / 1999 f",
        "near": "near\n3 seg / 2999 f",
        "far": "far\n3 seg / 2999 f",
        "LAB30": "LAB30\n5 seg / 4999 f",
        "two": "two\n2 seg / 2999 f",
    }
    cols = [C_REF, C_REF, C_OK, C_BAD, C_PUR, "#e08a1e"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    ax = axes[0]
    xs = list(range(len(order)))
    w = 0.38
    comp = [arms[k]["completion"] for k in order]
    qc = [arms[k]["qc"] for k in order]
    b1 = ax.bar([x - w / 2 for x in xs], comp, width=w, color="#cfcfcf", edgecolor="#8a8a8a", label="track completion")
    b2 = ax.bar([x + w / 2 for x in xs], qc, width=w, color=cols, label="QC@20 cm")
    for b, v in list(zip(b1, comp)) + list(zip(b2, qc)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, format(v, ".3f"), ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([notes[k] for k in order], fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("fraction of the 20 s clip")
    ax.set_title("same rollouts, two rulers: completion saturates, QC@20 does not", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color="#cfcfcf", edgecolor="#8a8a8a"), plt.Rectangle((0, 0), 1, 1, color=C_OK)]
    ax.legend(handles, ["track completion (z-only termination)", "QC@20: mpkpe and root both <= 20 cm"], fontsize=8, loc="upper left")

    ax = axes[1]
    seeds = [s["seed"] for s in arms["near"]["per_seed"]]
    for k, c, m, lab in (("near", C_OK, "o", "near (3 seg)"), ("far", C_BAD, "s", "far (3 seg)"), ("LAB30", C_PUR, "^", "LAB30 (5 seg)")):
        ys = [s["qc"] for s in arms[k]["per_seed"]]
        ax.plot(range(len(seeds)), ys, marker=m, color=c, lw=1.2, ms=7, label="%s  mean %.3f" % (lab, arms[k]["qc"]))
    diffs = [n - f for n, f in zip([s["qc"] for s in arms["near"]["per_seed"]], [s["qc"] for s in arms["far"]["per_seed"]])]
    ax.axhline(0.60, color="#555555", ls="--", lw=1)
    ax.text(0.02, 0.605, "pre-registered (B) floor 0.60", fontsize=8, color="#555555", transform=ax.get_yaxis_transform())
    ax.set_xticks(range(len(seeds)))
    ax.set_xticklabels([str(s) for s in seeds], fontsize=8)
    ax.set_xlabel("eval seed")
    ax.set_ylabel("QC@20 cm")
    ax.set_ylim(0.35, 0.75)
    ax.set_title("completion delta 0.000, QC delta %+.3f (near > far in %d/10 seeds, min %+.3f)"
                 % (sum(diffs) / len(diffs), sum(1 for d in diffs if d > 0), min(diffs)), fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("LAB33: error-budget completion (QC@20) on dance1 40-60 s, seeds 101-110", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = args.out if os.path.isabs(args.out) else os.path.join(here, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print("[lab33] wrote " + out)


if __name__ == "__main__":
    main()

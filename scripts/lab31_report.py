#!/usr/bin/env python
"""LAB31 报告：near vs far 等数量对照。

读 <run>/eval/<arm>/<window>/seed*/summary.json：
  arm  = near（fight1 + dance1 20–40 + 60–80）或 far（fight1 + dance1 0–20 + 100–120）
  主探针 = w040（两臂都没训过的 dance1 40–60 s，10 种子）
  自检    = 该臂训过的两个 dance 窗（5 种子）+ fight1 held-out S3 120 s（5 种子）

参考点（同协议、同种子、同探针窗口）：
  LAB28 的 M4（1 段）与 LAB27（2 段）在 w040 上；LAB30（5 段，留 w040）在 w040 上。
"""
import argparse
import json
import os
import statistics as st

ARMS = ["near", "far"]
ARM_CN = {
    "near": "near (fight1 + w020 + w060)",
    "far": "far (fight1 + w000 + w100)",
}
INSAMPLE = {"near": ["w020", "w060"], "far": ["w000", "w100"]}

C_NEAR = "#c0392b"
C_FAR = "#2c7fb8"
C_REF = "#8c8c8c"


def load(d):
    p = os.path.join(d, "summary.json")
    if not os.path.isfile(p):
        return None
    with open(p) as f:
        return json.load(f)


def series(run, arm, win):
    base = os.path.join(run, "eval", arm, win)
    out = []
    if not os.path.isdir(base):
        return out
    for name in sorted(os.listdir(base)):
        if name.startswith("seed"):
            s = load(os.path.join(base, name))
            if s is not None:
                out.append(s)
    return out


def ref_series(root, pol, win):
    if not root or not os.path.isdir(root):
        return []
    return series(root, pol, win)


def agg(docs, key):
    vals = [float(d[key]) for d in docs if key in d]
    if not vals:
        return None, None
    m = st.mean(vals)
    sd = st.stdev(vals) if len(vals) > 1 else 0.0
    return m, sd


def fmt(v, nd=3):
    return "-" if v is None else format(v, "." + str(nd) + "f")


def verdict(near_c, far_c, near_ok, far_ok, sane_ok):
    if not sane_ok:
        return "(无效)", "自检没过：某个臂在它自己训过的窗口上 < 0.95，先查训练/评估再解读主探针。"
    d = (near_c - far_c) if (near_c is not None and far_c is not None) else None
    if d is None:
        return "(数据不全)", "主探针缺格，无法判定。"
    if near_c >= 0.95 and far_c <= 0.60 and d >= 0.20:
        return ("(N) 邻接成立",
                "同片段数、同协议，只把两段从「紧贴留出窗」换成「远离留出窗」，完成度塌了 → "
                "外溢靠的是**内容邻居**，不是片段数量。")
    if near_c >= 0.95 and far_c >= 0.95 and abs(d) < 0.10:
        return ("(F) 片段数/多样性",
                "两臂都 ≈0.999，Δ 不到 0.10 → 只要片段数到 3（含 fight1 的多样性），"
                "邻不邻接无所谓；LAB27 的 0.055 是「2 段太少」，不是「离得远」。")
    if near_c < 0.60 and far_c < 0.60:
        return ("(X) 3 段不够",
                "两臂在主探针上都塌 → 3 段（4999 帧）不足以覆盖 dance1 的相位，"
                "LAB30 的 0.999 需要 5 段/更多帧数。")
    return ("(M) 中间态",
            "Δ = " + fmt(d) + "，落在判据之间 → 邻接与片段数各占一部分；"
            "先看两臂在自检窗口的精度（root/MPKPE），再决定是否加第三臂（fight1 + w020 + w100）。")


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/20261129-002-lab31-nearfar")
    ap.add_argument("--b28", default="runs/20261126-001-lab28-window-curve")
    ap.add_argument("--b30", default="runs/20261129-001-lab30-loo")
    ap.add_argument("--figure", action="store_true")
    ap.add_argument("--figure-out", default="outputs/figures/lab31_nearfar.png")
    ap.add_argument("--title", default="LAB31 near vs far")
    args = ap.parse_args()

    run = args.run if os.path.isabs(args.run) else os.path.join(here, args.run)
    b28 = args.b28 if os.path.isabs(args.b28) else os.path.join(here, args.b28)
    b30 = args.b30 if os.path.isabs(args.b30) else os.path.join(here, args.b30)

    probe = {}
    for arm in ARMS:
        docs = series(run, arm, "w040")
        c, _ = agg(docs, "track_completion")
        m, _ = agg(docs, "mpkpe_mean_cm")
        r, _ = agg(docs, "root_err_mean_cm")
        fw, _ = agg(docs, "motion_frame_furthest")
        probe[arm] = dict(n=len(docs), c=c, mpkpe=m, root=r, frames=fw)

    refs = {}
    for pol in ["m4", "lab27"]:
        docs = ref_series(b28, pol, "w040")
        c, _ = agg(docs, "track_completion")
        m, _ = agg(docs, "mpkpe_mean_cm")
        refs[pol] = dict(n=len(docs), c=c, mpkpe=m)
    docs = ref_series(b30, "lab30", "w040")
    c, _ = agg(docs, "track_completion")
    m, _ = agg(docs, "mpkpe_mean_cm")
    refs["lab30"] = dict(n=len(docs), c=c, mpkpe=m)

    sane = {}
    sane_ok = True
    for arm in ARMS:
        rows = []
        for win in INSAMPLE[arm]:
            docs = series(run, arm, win)
            c, _ = agg(docs, "track_completion")
            m, _ = agg(docs, "mpkpe_mean_cm")
            r, _ = agg(docs, "root_err_mean_cm")
            rows.append(dict(win=win, n=len(docs), c=c, mpkpe=m, root=r))
            if c is not None and c < 0.95:
                sane_ok = False
        docs = series(run, arm, "heldout")
        c, _ = agg(docs, "track_completion")
        m, _ = agg(docs, "mpkpe_mean_cm")
        hold = dict(n=len(docs), c=c, mpkpe=m)
        sane[arm] = dict(rows=rows, heldout=hold)

    vtag, vtext = verdict(probe["near"]["c"], probe["far"]["c"], None, None, sane_ok)
    d = None
    if probe["near"]["c"] is not None and probe["far"]["c"] is not None:
        d = probe["near"]["c"] - probe["far"]["c"]

    lines = []
    lines.append("# " + args.title)
    lines.append("")
    lines.append("主探针：**dance1 40–60 s（w040）**——两个臂都没训过这一段。")
    lines.append("")
    lines.append("## 1. 主探针：同片段数（3 段）只改距离")
    lines.append("")
    lines.append("| 策略 | 训练片段 | w040 完成度 | n | MPKPE (cm) |")
    lines.append("|---|---|---|---|---|")
    lines.append("| M4（1 段） | fight1 | " + fmt(refs["m4"]["c"]) + " | " + str(refs["m4"]["n"]) + " | " + fmt(refs["m4"]["mpkpe"], 1) + " |")
    lines.append("| LAB27（2 段） | fight1 + w000 | " + fmt(refs["lab27"]["c"]) + " | " + str(refs["lab27"]["n"]) + " | " + fmt(refs["lab27"]["mpkpe"], 1) + " |")
    lines.append("| **near（3 段）** | fight1 + w020 + w060 | **" + fmt(probe["near"]["c"]) + "** | " + str(probe["near"]["n"]) + " | " + fmt(probe["near"]["mpkpe"], 1) + " |")
    lines.append("| **far（3 段）** | fight1 + w000 + w100 | **" + fmt(probe["far"]["c"]) + "** | " + str(probe["far"]["n"]) + " | " + fmt(probe["far"]["mpkpe"], 1) + " |")
    lines.append("| LAB30（5 段） | fight1 + w000/020/060/100 | " + fmt(refs["lab30"]["c"]) + " | " + str(refs["lab30"]["n"]) + " | " + fmt(refs["lab30"]["mpkpe"], 1) + " |")
    lines.append("")
    lines.append("Δ（near − far）= **" + fmt(d) + "**；near − LAB27 = " +
                 fmt((probe["near"]["c"] - refs["lab27"]["c"]) if (probe["near"]["c"] is not None and refs["lab27"]["c"] is not None) else None))
    lines.append("")

    lines.append("## 2. 自检：该臂自己训过的窗口 + fight1 held-out")
    lines.append("")
    lines.append("| 臂 | 窗口 | 完成度 | n | MPKPE (cm) | root (cm) |")
    lines.append("|---|---|---|---|---|---|")
    for arm in ARMS:
        for row in sane[arm]["rows"]:
            lines.append("| " + arm + " | " + row["win"] + " | " + fmt(row["c"]) + " | " + str(row["n"]) + " | " +
                         fmt(row["mpkpe"], 1) + " | " + fmt(row["root"], 1) + " |")
        h = sane[arm]["heldout"]
        lines.append("| " + arm + " | fight1 S3 120 s | " + fmt(h["c"]) + " | " + str(h["n"]) + " | " + fmt(h["mpkpe"], 1) + " | - |")
    lines.append("")
    lines.append("自检门（该臂两个训练窗都 ≥ 0.95）：**" + ("PASS" if sane_ok else "FAIL") + "**")
    lines.append("")

    lines.append("## 3. 判定：" + vtag)
    lines.append("")
    lines.append(vtext)
    lines.append("")
    lines.append("判据（跑之前写定）：")
    lines.append("")
    lines.append("- (N) near ≥ 0.95 且 far ≤ 0.60 且 Δ ≥ +0.20 → 外溢靠内容邻居。")
    lines.append("- (F) 两臂都 ≥ 0.95 且 |Δ| < 0.10 → 只要片段数够（3 段），邻接无关。")
    lines.append("- (X) 两臂都 < 0.60 → 3 段不够。")
    lines.append("- (M) 其余 → 中间态，邻接与片段数各占一部分。")
    lines.append("")

    lines.append("## 4. 必须写进结论的两条限制")
    lines.append("")
    lines.append("1. 完成度只反映「20 s 内没被终止」；本项目的终止判据只约束 z 方向（anchor/ee 的 ±0.25 m），"
                 "水平漂移不会触发 → 必须同时报 MPKPE/root。")
    lines.append("2. 每臂只有 1 个训练 seed（seed 0）；档间差异要按 D39 的口径写「这个 ckpt」，"
                 "推广到「near 臂」需要第二个训练 seed。")
    lines.append("")

    md = "\n".join(lines)
    with open(os.path.join(run, "lab31_nearfar.md"), "w") as f:
        f.write(md + "\n")
    payload = dict(
        probe=probe, refs=refs, sane=sane, sane_ok=sane_ok, delta=d,
        verdict=vtag, verdict_text=vtext,
    )
    with open(os.path.join(run, "lab31_nearfar.json"), "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(md)
    print("[lab31] 写出 " + os.path.join(run, "lab31_nearfar.md"))

    if args.figure:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as e:  # noqa: BLE001
            print("[lab31] 跳过画图：" + repr(e))
            return
        labels = ["M4\n1 clip", "LAB27\n2 clips", "near\n3 clips", "far\n3 clips", "LAB30\n5 clips"]
        vals = [refs["m4"]["c"], refs["lab27"]["c"], probe["near"]["c"], probe["far"]["c"], refs["lab30"]["c"]]
        cols = [C_REF, C_REF, C_NEAR, C_FAR, "#6a3d9a"]
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        ax = axes[0]
        xs = range(len(vals))
        bars = ax.bar(xs, [v if v is not None else 0 for v in vals], color=cols, width=0.6)
        for b, v in zip(bars, vals):
            if v is not None:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.02, format(v, ".3f"),
                        ha="center", va="bottom", fontsize=10)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("track completion on dance1 40-60 s (never trained)")
        ax.set_title("probe window: same protocol, same 10 seeds")
        ax.grid(axis="y", alpha=0.3)

        ax = axes[1]
        pts = [
            ("near in-sample", [row["mpkpe"] for row in sane["near"]["rows"]], [row["c"] for row in sane["near"]["rows"]], C_NEAR, "o"),
            ("far in-sample", [row["mpkpe"] for row in sane["far"]["rows"]], [row["c"] for row in sane["far"]["rows"]], C_FAR, "o"),
            ("near w040", [probe["near"]["mpkpe"]], [probe["near"]["c"]], C_NEAR, "^"),
            ("far w040", [probe["far"]["mpkpe"]], [probe["far"]["c"]], C_FAR, "^"),
        ]
        for name, xsv, ysv, c, mk in pts:
            xs2 = [v for v in xsv if v is not None]
            ys2 = [v for v in ysv if v is not None]
            if xs2 and ys2:
                ax.scatter(xs2, ys2, s=110, marker=mk, color=c, label=name, zorder=3)
        ax.set_xlabel("MPKPE (cm)")
        ax.set_ylabel("track completion")
        ax.set_ylim(-0.05, 1.1)
        ax.set_title("completion vs tracking error (circles = in-sample, triangles = probe)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")

        fig.suptitle("LAB31 near vs far: 3 clips each, only the distance to the held-out window changes", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        out = args.figure_out if os.path.isabs(args.figure_out) else os.path.join(here, args.figure_out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, dpi=150)
        print("[lab31] 写出 " + out)


if __name__ == "__main__":
    main()

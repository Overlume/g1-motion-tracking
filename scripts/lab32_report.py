#!/usr/bin/env python
"""LAB32 报告：2 段 / 2999 帧 vs 3 段 / 2999 帧——阈值是「帧数」还是「段数」？

读 <run>/eval/two/<window>/seed*/summary.json：
  w040       主探针（dance1 40–60 s，10 种子 101–110）
  s80_120    自检（训过的 dance1 80–120 s，5 种子 101–105）
  fight1_000 自检（训过的 fight1 S3 0–20 s，5 种子）
  heldout    旁证（fight1 S3 120–140 s，5 种子，只观察）

参考点（同协议、同种子、同探针）：
  LAB28 的 M4（1 段 / 999 帧）与 LAB27（2 段 / 1999 帧）
  LAB31 的 near / far（3 段 / 2999 帧）
  LAB30 的 5 段 / 4999 帧

判定（跑之前写定，见讲义 0.3）：
  (T) 帧数就够：w040 完成度 >= 0.95（自检门 PASS）
  (S) 段数不够：w040 完成度 <= 0.60（自检门 PASS）
  (M) 中间态：0.60 到 0.95 之间
  (X) 无效：自检窗 < 0.95
"""
import argparse
import csv
import json
import os
import statistics as st

C_TWO = "#c0392b"
C_OK = "#2c7fb8"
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


def agg(docs, key):
    vals = [float(d[key]) for d in docs if key in d]
    if not vals:
        return None, None
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)


def cp_lower(k, n):
    if n <= 0:
        return None
    if k <= 0:
        return 0.0
    try:
        from scipy.stats import beta
        return float(beta.ppf(0.025, k, n - k + 1))
    except Exception:  # noqa: BLE001
        return None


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


def window_stats(run, arm, win):
    """逐种子截到 done 帧，返回存活帧中位 / 全程 / 前 200 帧的 MPKPE 与 root。"""
    base = os.path.join(run, "eval", arm, win)
    out = {"n": 0, "frames": None, "mpkpe": None, "root": None, "mpkpe200": None, "root200": None,
           "completion": None}
    if not os.path.isdir(base):
        return out
    docs, lens, mp, rt, m200, r200 = [], [], [], [], [], []
    for name in sorted(os.listdir(base)):
        if not name.startswith("seed"):
            continue
        s = load(os.path.join(base, name))
        if s is not None:
            docs.append(s)
        p = os.path.join(base, name, "metrics.csv")
        if os.path.isfile(p):
            rows = read_rollout(p)
            if rows:
                lens.append(len(rows))
                mp.append(mean_key(rows, "mpkpe_cm"))
                rt.append(mean_key(rows, "root_err_cm"))
                m200.append(mean_key(rows, "mpkpe_cm", 200))
                r200.append(mean_key(rows, "root_err_cm", 200))
    if docs:
        out["n"] = len(docs)
        out["completion"], _ = agg(docs, "track_completion")
    if lens:
        out["frames"] = st.median(lens)
        out["mpkpe"] = st.mean([v for v in mp if v is not None])
        out["root"] = st.mean([v for v in rt if v is not None])
        out["mpkpe200"] = st.mean([v for v in m200 if v is not None])
        out["root200"] = st.mean([v for v in r200 if v is not None])
    return out


def fmt(v, nd=3):
    return "-" if v is None else format(v, "." + str(nd) + "f")


def verdict(c, sane_ok, k, n):
    if not sane_ok:
        return ("(X) 无效",
                "自检窗（训过的 dance1 80–120 s 或 fight1 0–20 s）有格子低于 0.95 → 训练或评估有问题，"
                "本轮主探针不作数；先查 ckpt / params / 评估命令。")
    if c is None:
        return ("(数据不全)", "主探针缺格，无法判定。")
    if c >= 0.95:
        return ("(T) 帧数就够",
                "3000 帧分成 2 段也能到 0.95 以上 → 阈值是**帧数（约 3000 帧，或段内总时长）**，"
                "不是段数。D47 决定 1 的「3 段就够」要改写成「约 3000 帧就够，2 段也行」；"
                "LAB27 的 0.054 是 1999 帧不够，不是「2 段」不够。引用时必须同时报 w040 的 MPKPE/root。")
    if c <= 0.60:
        return ("(S) 段数不够",
                "3000 帧分成 2 段不够（小于等于 0.60），而同样 2999 帧的 3 段臂是 0.999 → "
                "阈值是**段数 / 段内多样性（至少 3 段）**，不是总帧数。D47 的「2 → 3 段是阈值」"
                "升级为「约 3000 帧还必须至少 3 段」。要再分「段数」与「每段多样性」，"
                "下一臂可试 4 段 × 15 s（3000 帧）。")
    return ("(M) 中间态",
            "w040 完成度落在 0.60 与 0.95 之间 → 帧数与段数各占一部分；先看自检窗精度与逐种子分布，"
            "再决定是否加 4 段 × 15 s 的对照臂。")


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/20261130-001-lab32-twoseg")
    ap.add_argument("--b28", default="runs/20261126-001-lab28-window-curve")
    ap.add_argument("--b30", default="runs/20261129-001-lab30-loo")
    ap.add_argument("--b31", default="runs/20261129-002-lab31-nearfar")
    ap.add_argument("--figure", action="store_true")
    ap.add_argument("--figure-out", default="outputs/figures/lab32_twoseg.png")
    ap.add_argument("--title", default="LAB32 two segments vs three segments")
    args = ap.parse_args()

    run = args.run if os.path.isabs(args.run) else os.path.join(here, args.run)
    b28 = args.b28 if os.path.isabs(args.b28) else os.path.join(here, args.b28)
    b30 = args.b30 if os.path.isabs(args.b30) else os.path.join(here, args.b30)
    b31 = args.b31 if os.path.isabs(args.b31) else os.path.join(here, args.b31)

    probe = window_stats(run, "two", "w040")
    self_dance = window_stats(run, "two", "s80_120")
    self_fight = window_stats(run, "two", "fight1_000")
    heldout = window_stats(run, "two", "heldout")

    refs = {}
    for name, root, arm in [("m4", b28, "m4"), ("lab27", b28, "lab27"),
                            ("lab30", b30, "lab30"),
                            ("near", b31, "near"), ("far", b31, "far")]:
        docs = series(root, arm, "w040")
        c, _ = agg(docs, "track_completion")
        m, _ = agg(docs, "mpkpe_mean_cm")
        r, _ = agg(docs, "root_err_mean_cm")
        refs[name] = dict(n=len(docs), c=c, mpkpe=m, root=r)

    sane_ok = True
    for win in (self_dance, self_fight):
        if win["completion"] is not None and win["completion"] < 0.95:
            sane_ok = False

    k = 0
    docs = series(run, "two", "w040")
    for d in docs:
        if float(d.get("track_completion", 0.0)) >= 0.95:
            k += 1
    n = len(docs)
    cp = cp_lower(k, n)
    d_31 = None
    if probe["completion"] is not None and refs["near"]["c"] is not None and refs["far"]["c"] is not None:
        d_31 = probe["completion"] - st.mean([refs["near"]["c"], refs["far"]["c"]])
    d_27 = None
    if probe["completion"] is not None and refs["lab27"]["c"] is not None:
        d_27 = probe["completion"] - refs["lab27"]["c"]

    vtag, vtext = verdict(probe["completion"], sane_ok, k, n)

    L = []
    L.append("# " + args.title)
    L.append("")
    L.append("主探针：**dance1 40–60 s（w040）**——本轮 two 臂没有训过这一段。")
    L.append("")
    L.append("## 1. 主探针：帧数相同（2999），只改段数（2 vs 3）")
    L.append("")
    L.append("| 策略 | 训练片段 | 帧数 | w040 完成度 | n | MPKPE (cm) | root (cm) |")
    L.append("|---|---|---|---|---|---|---|")
    L.append("| M4（1 段） | fight1 | 999 | " + fmt(refs["m4"]["c"]) + " | " + str(refs["m4"]["n"]) + " | " + fmt(refs["m4"]["mpkpe"], 1) + " | " + fmt(refs["m4"]["root"], 1) + " |")
    L.append("| LAB27（2 段） | fight1 + w000 | 1999 | " + fmt(refs["lab27"]["c"]) + " | " + str(refs["lab27"]["n"]) + " | " + fmt(refs["lab27"]["mpkpe"], 1) + " | " + fmt(refs["lab27"]["root"], 1) + " |")
    L.append("| LAB31 near（3 段） | fight1 + w020 + w060 | 2999 | " + fmt(refs["near"]["c"]) + " | " + str(refs["near"]["n"]) + " | " + fmt(refs["near"]["mpkpe"], 1) + " | " + fmt(refs["near"]["root"], 1) + " |")
    L.append("| LAB31 far（3 段） | fight1 + w000 + w100 | 2999 | " + fmt(refs["far"]["c"]) + " | " + str(refs["far"]["n"]) + " | " + fmt(refs["far"]["mpkpe"], 1) + " | " + fmt(refs["far"]["root"], 1) + " |")
    L.append("| LAB30（5 段） | fight1 + w000/020/060/100 | 4999 | " + fmt(refs["lab30"]["c"]) + " | " + str(refs["lab30"]["n"]) + " | " + fmt(refs["lab30"]["mpkpe"], 1) + " | - |")
    L.append("| **LAB32 two（2 段）** | fight1 + dance1 80–120 s | **2999** | **" + fmt(probe["completion"]) + "** | " + str(probe["n"]) + " | **" + fmt(probe["mpkpe"], 1) + "** | **" + fmt(probe["root"], 1) + "** |")
    L.append("")
    L.append("Δ（two − 3 段均值）= **" + fmt(d_31) + "**；Δ（two − LAB27）= " + fmt(d_27) + "；"
             "two 的 k = " + str(k) + "/" + str(n) + " 个种子完成度 >= 0.95，CP 95% 下界 " + fmt(cp) + "。")
    L.append("")

    L.append("## 2. 自检门：训过的窗口")
    L.append("")
    L.append("| 窗口 | 类型 | 完成度 | n | MPKPE (cm) | root (cm) | 存活帧中位 |")
    L.append("|---|---|---|---|---|---|---|")
    L.append("| dance1 80–120 s | in-sample | " + fmt(self_dance["completion"]) + " | " + str(self_dance["n"]) + " | " + fmt(self_dance["mpkpe"], 1) + " | " + fmt(self_dance["root"], 1) + " | " + fmt(self_dance["frames"], 0) + " |")
    L.append("| fight1 S3 0–20 s | in-sample | " + fmt(self_fight["completion"]) + " | " + str(self_fight["n"]) + " | " + fmt(self_fight["mpkpe"], 1) + " | " + fmt(self_fight["root"], 1) + " | " + fmt(self_fight["frames"], 0) + " |")
    L.append("| fight1 S3 120–140 s | held-out（只观察） | " + fmt(heldout["completion"]) + " | " + str(heldout["n"]) + " | " + fmt(heldout["mpkpe"], 1) + " | " + fmt(heldout["root"], 1) + " | " + fmt(heldout["frames"], 0) + " |")
    L.append("")
    L.append("自检门（两个 in-sample 窗口都 >= 0.95）：**" + ("PASS" if sane_ok else "FAIL") + "**")
    L.append("")

    L.append("## 3. 判定：" + vtag)
    L.append("")
    L.append(vtext)
    L.append("")
    L.append("判据（跑之前写定）：")
    L.append("")
    L.append("- (T) w040 完成度 >= 0.95 且自检门 PASS → 阈值是帧数（约 3000 帧）。")
    L.append("- (S) w040 完成度 <= 0.60 且自检门 PASS → 3000 帧必须至少 3 段。")
    L.append("- (M) 0.60 与 0.95 之间 → 中间态。")
    L.append("- (X) 自检窗 < 0.95 → 无效，先查训练/评估。")
    L.append("")

    L.append("## 4. 精度与同视界（每个 rollout 先截到第一帧 done）")
    L.append("")
    L.append("| 窗口 | MPKPE 全程 | root 全程 | MPKPE 前 200 帧 | root 前 200 帧 | 存活帧中位 |")
    L.append("|---|---|---|---|---|---|")
    for label, w in [("w040 主探针", probe), ("dance1 80–120 s 自检", self_dance),
                     ("fight1 0–20 s 自检", self_fight), ("fight1 120–140 s held-out", heldout)]:
        L.append("| " + label + " | " + fmt(w["mpkpe"], 1) + " | " + fmt(w["root"], 1) + " | " +
                 fmt(w["mpkpe200"], 1) + " | " + fmt(w["root200"], 1) + " | " + fmt(w["frames"], 0) + " |")
    L.append("")

    L.append("## 5. 必须写进结论的限制")
    L.append("")
    L.append("1. 完成度只反映「20 s 内没被终止」；终止判据只约束 z 方向（anchor/ee 的 ±0.25 m），"
             "水平漂移不触发 → 必须同时报 MPKPE/root 与同视界值（D46 口径）。")
    L.append("2. 只有 1 个训练 seed（seed 0）；结论写「这个 ckpt」，推广到「2 段臂」需要第二个训练 seed。")
    L.append("3. near / far / LAB27 的数字直接复用历史 run（同协议同种子），本轮没有重跑。")
    L.append("")

    md = "\n".join(L)
    with open(os.path.join(run, "lab32_twoseg.md"), "w") as f:
        f.write(md + "\n")
    payload = dict(probe=probe, self_dance=self_dance, self_fight=self_fight, heldout=heldout,
                   refs=refs, sane_ok=sane_ok, k=k, n=n, cp_lower=cp,
                   delta_vs_3seg=d_31, delta_vs_lab27=d_27, verdict=vtag, verdict_text=vtext)
    with open(os.path.join(run, "lab32_twoseg.json"), "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(md)
    print("[lab32] 写出 " + os.path.join(run, "lab32_twoseg.md"))

    if args.figure:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as e:  # noqa: BLE001
            print("[lab32] 跳过画图：" + repr(e))
            return
        labels = ["M4\n1 seg\n999 f", "LAB27\n2 seg\n1999 f", "near\n3 seg\n2999 f",
                  "far\n3 seg\n2999 f", "LAB30\n5 seg\n4999 f", "two\n2 seg\n2999 f"]
        vals = [refs["m4"]["c"], refs["lab27"]["c"], refs["near"]["c"], refs["far"]["c"],
                refs["lab30"]["c"], probe["completion"]]
        cols = [C_REF, C_REF, C_OK, C_OK, "#6a3d9a", C_TWO]
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        ax = axes[0]
        xs = range(len(vals))
        bars = ax.bar(xs, [v if v is not None else 0 for v in vals], color=cols, width=0.6)
        for b, v in zip(bars, vals):
            if v is not None:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.02, format(v, ".3f"),
                        ha="center", va="bottom", fontsize=10)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("track completion on dance1 40-60 s (never trained)")
        ax.set_title("probe window: frame count matched at 2999 for 2 vs 3 segments")
        ax.grid(axis="y", alpha=0.3)

        ax = axes[1]
        names = ["w040\nprobe", "dance 80-120\nin-sample", "fight1 0-20\nin-sample", "fight1 120-140\nheld-out"]
        ws = [probe, self_dance, self_fight, heldout]
        mvals = [w["mpkpe"] for w in ws]
        xs2 = range(len(ws))
        ax.bar(xs2, [v if v is not None else 0 for v in mvals], color=[C_TWO, C_OK, C_OK, C_REF], width=0.6)
        for i, v in enumerate(mvals):
            if v is not None:
                ax.text(i, v + 0.3, format(v, ".1f"), ha="center", va="bottom", fontsize=10)
        ax.set_xticks(list(xs2))
        ax.set_xticklabels(names, fontsize=8)
        ax.set_ylabel("MPKPE (cm, full rollout)")
        ax.set_title("tracking error: completion does not mean accuracy")
        ax.grid(axis="y", alpha=0.3)

        fig.suptitle("LAB32: 2 segments / 2999 frames vs 3 segments / 2999 frames", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        out = args.figure_out if os.path.isabs(args.figure_out) else os.path.join(here, args.figure_out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, dpi=150)
        print("[lab32] 写出 " + out)


if __name__ == "__main__":
    main()

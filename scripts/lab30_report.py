#!/usr/bin/env python
"""LAB30 报告：留两窗训练（5 段，丢掉 dance1 40–60 s 与 80–100 s）。

三策略对比：M4（1 段）/ LAB27（2 段）/ LAB30（5 段，缺两窗）。
被丢的两窗 = 真正的 held-out；其余四窗 = in-sample 自检。
"""

import argparse
import json
import math
from pathlib import Path

BT = chr(96)
POLICIES = ("m4", "lab27", "lab30")
POLICY_EN = {"m4": "M4 (1 clip)", "lab27": "LAB27 (2 clips)", "lab30": "LAB30 (5 clips, 2 dropped)"}
WINDOWS = ["train", "heldout", "unseen", "w000", "w020", "w040", "w060", "w080", "w100"]
WIN_CN = {
    "train": "fight1 S3 0 s（训练窗口）",
    "heldout": "fight1 S3 120 s（同片段未见）",
    "unseen": "fight1 S2 134 s（换片段）",
    "w000": "dance1 0–20 s（训练）",
    "w020": "dance1 20–40 s（训练）",
    "w040": "dance1 40–60 s（★留出）",
    "w060": "dance1 60–80 s（训练）",
    "w080": "dance1 80–100 s（★留出）",
    "w100": "dance1 100–120 s（训练）",
}
DANCE = ["w000", "w020", "w040", "w060", "w080", "w100"]
THRESH = 0.02


def load_cell(d):
    f = d / "summary.json"
    if not f.exists():
        return None
    try:
        s = json.loads(f.read_text())
    except Exception:
        return None
    return {
        "completion": float(s.get("track_completion", 0.0)),
        "surv": int(s.get("motion_frame_furthest", 0) or 0),
        "resets": int(s.get("reset_count", 0) or 0),
        "fall": bool(s.get("fall_detected", False)),
        "mpkpe": float(s.get("mpkpe_mean_cm", 0.0) or 0.0),
        "root": float(s.get("root_err_mean_cm", 0.0) or 0.0),
    }


def collect_dir(d):
    cells = {}
    if not d.is_dir():
        return cells
    for sd in sorted(d.glob("seed*")):
        try:
            seed = int(sd.name.replace("seed", ""))
        except ValueError:
            continue
        c = load_cell(sd)
        if c is not None:
            cells[seed] = c
    return cells


def collect(run, b28, b27):
    data = {p: {} for p in POLICIES}
    for w in WINDOWS:
        data["lab30"][w] = collect_dir(run / "eval" / "lab30" / w)
        for p in ("m4", "lab27"):
            base = b28 if w.startswith("w") else b27
            data[p][w] = collect_dir(base / "eval" / p / w)
    return data


def stats(vals):
    vals = list(vals)
    n = len(vals)
    if n == 0:
        return None
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
    return {"n": n, "mean": m, "sd": sd, "min": min(vals), "max": max(vals)}


def mean_of(cells, key):
    if not cells:
        return None
    return sum(c[key] for c in cells.values()) / len(cells)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--b28", default="runs/20261126-001-lab28-window-curve")
    ap.add_argument("--b27", default="runs/20261125-004-lab27-multiclip")
    ap.add_argument("--dropped", default="40 80")
    ap.add_argument("--figure", action="store_true")
    ap.add_argument("--figure-out", default="outputs/figures/lab30_loo.png")
    ap.add_argument("--title", default="LAB30 leave-two-windows-out vs M4 / LAB27")
    args = ap.parse_args()

    run = Path(args.run).resolve()
    b28 = Path(args.b28).resolve()
    b27 = Path(args.b27).resolve()
    dropped = ["w%03d" % int(x) for x in args.dropped.split()]
    kept = [w for w in DANCE if w not in dropped]
    data = collect(run, b28, b27)

    st = {p: {w: stats([c["completion"] for c in data[p][w].values()]) for w in WINDOWS} for p in POLICIES}
    sv = {p: {w: stats([c["surv"] for c in data[p][w].values()]) for w in WINDOWS} for p in POLICIES}

    # 与「两个基线里较好的那个」逐窗比较
    best = {}
    delta = {}
    for w in WINDOWS:
        ms = [st[p][w]["mean"] for p in ("m4", "lab27") if st[p][w] is not None]
        ls = st["lab30"][w]["mean"] if st["lab30"][w] is not None else None
        best[w] = max(ms) if ms else None
        delta[w] = (ls - best[w]) if (ls is not None and best[w] is not None) else None

    paired = {}
    for w in dropped:
        common = sorted(set(data["lab30"][w]) & set(data["m4"][w]) & set(data["lab27"][w]))
        rows = []
        for s in common:
            b = max(data["m4"][w][s]["completion"], data["lab27"][w][s]["completion"])
            rows.append({
                "seed": s,
                "m4": data["m4"][w][s]["completion"],
                "lab27": data["lab27"][w][s]["completion"],
                "lab30": data["lab30"][w][s]["completion"],
                "delta": data["lab30"][w][s]["completion"] - b,
            })
        paired[w] = rows

    hit = [w for w in dropped if delta[w] is not None and delta[w] >= THRESH]
    in_sample_ok = [w for w in kept if st["lab30"][w] is not None and st["lab30"][w]["mean"] >= 0.95]
    if len(hit) == len(dropped):
        verdict = "(A) 覆盖可外溢：两个没训练过的窗口都显著高于两个基线 → 「练相邻窗口」真的能带来该窗口的能力"
    elif len(hit) == 0:
        verdict = "(B) 精确窗口级记忆：两个没训练过的窗口都停在基线附近 → LAB28 的「内容相似」只是同窗巧合，数据侧覆盖路线到此为止"
    else:
        verdict = "(C) 部分外溢：一个留出窗口被拉起、另一个没有 → 逐窗口看窗口内动作组成，别下统一结论"

    def wrap(p):
        return BT + str(p) + BT

    def cell(txt):
        return "—" if txt is None else txt

    lines = []
    add = lines.append
    dropped_txt = "、".join("%d–%d s" % (int(w[1:]), int(w[1:]) + 20) for w in dropped)
    add("# LAB30 留两窗训练：练 5 段（丢掉 dance1 " + dropped_txt + "）")
    add("")
    add("- run：" + wrap(run))
    add("- 基线：dance1 六窗口取自 " + wrap(b28) + "，fight1 三窗口取自 " + wrap(b27))
    add("- 训练片段：fight1 S3 0–20 s + dance1 " + "、".join(w.replace("w", "") + " s" for w in kept) + "（**刻意不练** " + "、".join(w.replace("w", "") + " s" for w in dropped) + "）")
    add("- 其余训练设置与 M4 / LAB27 / LAB29 完全相同：3000 iter、4096 envs、seed 0、热启动 model_49999、终点 iter 52998。")
    add("")
    add("## 1. 完成度（track_completion，均值 ± 标准差）")
    add("")
    add("| 窗口 | M4（1 段） | LAB27（2 段） | LAB30（5 段） | LAB30 − 较好基线 |")
    add("|---|---|---|---|---|")
    for w in WINDOWS:
        a_, b_, c_ = st["m4"][w], st["lab27"][w], st["lab30"][w]
        d = delta[w]
        add("| %s | %s | %s | %s | %s |" % (
            WIN_CN[w],
            cell(None if a_ is None else "%.3f ± %.3f (n=%d)" % (a_["mean"], a_["sd"], a_["n"])),
            cell(None if b_ is None else "%.3f ± %.3f (n=%d)" % (b_["mean"], b_["sd"], b_["n"])),
            cell(None if c_ is None else "%.3f ± %.3f (n=%d)" % (c_["mean"], c_["sd"], c_["n"])),
            cell(None if d is None else "%+.3f" % d),
        ))
    add("")
    add("## 2. 存活帧（motion_frame_furthest；999 = 跑完）")
    add("")
    add("| 窗口 | M4 | LAB27 | LAB30 |")
    add("|---|---|---|---|")
    for w in WINDOWS:
        row = []
        for p in POLICIES:
            s = sv[p][w]
            row.append("—" if s is None else "%.0f（%.0f–%.0f）" % (s["mean"], s["min"], s["max"]))
        add("| %s | %s |" % (WIN_CN[w], " | ".join(row)))
    add("")
    add("## 3. 精度（MPKPE / root 误差，cm）")
    add("")
    add("> 完成度饱和时（四个训练窗应当回到 0.999），只有误差能区分「跑完」和「跟准」。")
    add("")
    add("| 窗口 | M4 | LAB27 | LAB30 |")
    add("|---|---|---|---|")
    for w in WINDOWS:
        row = []
        for p in POLICIES:
            mp = mean_of(data[p][w], "mpkpe")
            rt = mean_of(data[p][w], "root")
            row.append("—" if mp is None else "%.1f / %.1f" % (mp, rt))
        add("| %s | %s |" % (WIN_CN[w], " | ".join(row)))
    add("")
    add("## 4. 逐种子配对（只列被留出的两窗）")
    add("")
    for w in dropped:
        add("### " + WIN_CN[w])
        add("")
        add("| 种子 | M4 | LAB27 | LAB30 | LAB30 − 较好基线 |")
        add("|---|---|---|---|---|")
        for r in paired[w]:
            add("| %d | %.3f | %.3f | %.3f | %+.3f |" % (r["seed"], r["m4"], r["lab27"], r["lab30"], r["delta"]))
        add("")
    add("## 5. 判读")
    add("")
    add("- **判据（写预测时定死）**：两个留出窗口上 LAB30 都比「M4 与 LAB27 中较好的那个」高 ≥ +%.2f → (A)；两个都低于该门槛 → (B)；一高一低 → (C)。" % THRESH)
    add("- **实测**：达到门槛的留出窗口 %d / %d 个 → **%s**" % (len(hit), len(dropped), verdict))
    add("- 留出窗口 Δ：" + "，".join("%s %s" % (w, "—" if delta[w] is None else "%+.3f" % delta[w]) for w in dropped))
    add("- in-sample 自检（四个训练窗）：" + "，".join("%s %s" % (w, "—" if st["lab30"][w] is None else "%.3f" % st["lab30"][w]["mean"]) for w in kept))
    if len(in_sample_ok) < len(kept):
        add("- ⚠ 有训练窗没回到 ≥0.95 → **先查训练有没有跑完/跑错 ckpt**，再解读留出窗口（否则 (B) 可能只是训练不足）。")
    mp_hd = [mean_of(data["lab30"][w], "mpkpe") for w in dropped]
    mp_hd = [x for x in mp_hd if x is not None]
    mp_tr = [mean_of(data["lab30"][w], "mpkpe") for w in kept]
    mp_tr = [x for x in mp_tr if x is not None]
    if mp_hd and mp_tr:
        msg = ("- 留出窗 MPKPE 均值 %.1f cm = 四个训练窗（%.1f cm）的 %.1f–%.1f 倍；"
               "终止判据 anchor_pos / ee_body_pos 只约束 **z 方向 ±0.25 m**，水平漂移 20 cm 不触发终止 → "
               "(A) 只说明「20 s 内不终止」，不说明「跟得准」；同视界精度见 %s。" % (
                   sum(mp_hd) / len(mp_hd), sum(mp_tr) / len(mp_tr),
                   min(mp_hd) / (sum(mp_tr) / len(mp_tr)), max(mp_hd) / (sum(mp_tr) / len(mp_tr)),
                   wrap("lab30_audit.md")))
        add(msg)
    surv_line = []
    for w in dropped:
        row = []
        for pol in ("lab30", "lab27", "m4"):
            sv_ = sv[pol][w]
            row.append("—" if sv_ is None else "%.0f" % sv_["mean"])
        surv_line.append("%s LAB30/LAB27/M4 = %s" % (w, "/".join(row)))
    add("- 存活帧：" + "，".join(surv_line) + " → 完成度差异主要来自「会不会提前终止」。")
    add("- fight1 三窗口：train 应仍 0.999；heldout / unseen 与 LAB29（0.094 / 0.065）比，用来判断「把 dance1 的两窗拿掉」有没有伤到别的动作。")
    add("")
    add("## 6. 怎么读这张表（顺序）")
    add("")
    add("1. 先看四个训练窗是否回到 0.999（in-sample 自检）。没回去 → 训练有问题，后面全部作废。")
    add("2. 再看两个 ★留出窗的 Δ：都 ≥ +0.02 → (A)；都 < +0.02 → (B)；一高一低 → (C)。")
    add("3. 再看精度：即便完成度没起来，MPKPE/root 有没有朝基线靠（部分学习的迹象）？")
    add("4. 最后看 fight1 三窗口，确认「少练两段 dance1」没有把别的动作拖坏。")
    add("")
    add("## 7. 自检")
    add("")
    add("- 本表 LAB30 的格子数应为 9 窗口 × 10 种子 = 90；" + wrap("lab30_loo.sh eval") + " 会按 summary.json 跳过已完成的。")
    add("- 训练片段数应为 5：motion_ends 长度 = 5（" + wrap("motion_packed/motion_ends.npy") + "）。")
    add("- 若 w060 的 M4 值与 LAB28 的 0.061 差 >0.05，先查基线路径与 summary.json 的 checkpoint 字段。")

    text = "\n".join(lines) + "\n"
    (run / "lab30_loo.md").write_text(text)

    payload = {
        "run": str(run),
        "dropped": dropped,
        "kept": kept,
        "verdict": verdict,
        "hit": hit,
        "threshold": THRESH,
        "completion": {p: {w: st[p][w] for w in WINDOWS} for p in POLICIES},
        "survival": {p: {w: sv[p][w] for w in WINDOWS} for p in POLICIES},
        "delta_vs_best_baseline": delta,
        "paired": paired,
        "precision": {p: {w: {
            "mpkpe_mean_cm": mean_of(data[p][w], "mpkpe"),
            "root_err_mean_cm": mean_of(data[p][w], "root"),
        } for w in WINDOWS} for p in POLICIES},
    }
    (run / "lab30_loo.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    print("[lab30] 写出 %s/lab30_loo.md|json" % run)
    print("[lab30] 自检：lab30 格子 %d 个（应 90）" % sum(len(data["lab30"][w]) for w in WINDOWS))
    print("[lab30] 判读：" + verdict)

    if args.figure:
        plot(st, dropped, kept, args.figure_out, args.title)
    return 0


def plot(st, dropped, kept, out, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))

    ax = axes[0]
    xs = list(range(len(DANCE)))
    for p, color, mk in (("m4", "#7f7f7f", "o"), ("lab27", "#1f77b4", "s"), ("lab30", "#d62728", "^")):
        ys = [(st[p][w]["mean"] if st[p][w] else float("nan")) for w in DANCE]
        ax.plot(xs, ys, mk + "-", color=color, label=POLICY_EN[p], linewidth=2, markersize=6)
    for i, w in enumerate(DANCE):
        if w in dropped:
            ax.axvspan(i - 0.42, i + 0.42, color="#ffd9d9", zorder=0)
            ax.text(i, 1.03, "held out", ha="center", va="bottom", fontsize=9, color="#a00000")
    ax.set_xticks(xs)
    ax.set_xticklabels([w.replace("w", "") + "s" for w in DANCE])
    ax.set_xlabel("dance1 window start (s)")
    ax.set_ylabel("track completion")
    ax.set_ylim(-0.03, 1.12)
    ax.set_title("completion per dance1 window (pink = dropped from training)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[1]
    width = 0.26
    idx = list(range(len(dropped)))
    for j, (p, color) in enumerate((("m4", "#7f7f7f"), ("lab27", "#1f77b4"), ("lab30", "#d62728"))):
        ys = [(st[p][w]["mean"] if st[p][w] else 0.0) for w in dropped]
        ax.bar([i + (j - 1) * width for i in idx], ys, width, color=color, label=POLICY_EN[p])
    for i, w in enumerate(dropped):
        vals = [st[p][w]["mean"] if st[p][w] else 0.0 for p in POLICIES]
        for j, v in enumerate(vals):
            ax.text(i + (j - 1) * width, v + 0.012, "%.3f" % v, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(idx)
    ax.set_xticklabels(["dance1 " + w.replace("w", "") + "–" + str(int(w.replace("w", "")) + 20) + " s" for w in dropped])
    ax.set_ylabel("track completion")
    ax.set_ylim(0, 1.12)
    ax.set_title("the two windows never trained")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print("[lab30] 图 → %s" % out)


if __name__ == "__main__":
    raise SystemExit(main())

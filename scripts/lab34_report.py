#!/usr/bin/env python3
"""LAB34 判分：误差预算终止 vs LAB31 far（同数据、同评估协议）。

读 `$RUN/eval/budget/<win>/seed*/{metrics.csv,summary.json}`，与 far 基线
（runs/20261129-002-lab31-nearfar/eval/far）对照，输出：
  - 完成度 / QC@15,20,25 / TTFB@20 / MPKPE / root（均值 + 逐种子）
  - 「虚拟预算终止」次数：eval 里的终止项不含误差预算，因此这里在 metrics.csv 上重放
    「连续 25 步越界」的窗口，作为训练期终止频率的代理（诊断，不参与判分）
  - 预注册判据 (A)/(B)/(C)/(X)

用法：
  environment/.venv/bin/python scripts/lab34_report.py --run runs/YYYYMMDD-NNN-lab34-budget --figure
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab33_quality import find_runs, first_done, qc_rollout, read_rollout  # noqa: E402

FAR_DIR = "runs/20261129-002-lab31-nearfar/eval/far"
ARM = "budget"
WINS = ("w040", "w000", "w100", "heldout")
SANE_WINS = ("w000", "w100")   # 训练窗（in-sample 自检门）
PRIMARY = 20
BUDGETS = (15, 20, 25)
WINDOW_STEPS = 25              # 与训练终止项一致：0.5 s @ 50 Hz


def load_summary(p: Path):
  f = p / "summary.json"
  if not f.is_file():
    return None
  return json.loads(f.read_text(encoding="utf-8"))


def burst_windows(rows, th=PRIMARY, min_steps=WINDOW_STEPS):
  """在终止前的 rollout 上找「连续越界 >= min_steps 步」的窗口，返回 [(start_s, dur_s)]。"""
  end = first_done(rows)
  ep = rows if end is None else rows[:end]
  out, run, start = [], 0, 0
  for i, r in enumerate(ep):
    bad = float(r["mpkpe_cm"]) > th or float(r["root_err_cm"]) > th
    if bad:
      if run == 0:
        start = i
      run += 1
    else:
      if run >= min_steps:
        out.append((float(ep[start]["time_s"]), run * 0.02))
      run = 0
  if run >= min_steps:
    out.append((float(ep[start]["time_s"]), run * 0.02))
  return out


def arm_stats(eval_dir: Path):
  """返回 (逐种子列表, 聚合 dict)。"""
  seeds = []
  for seed, csv_path in find_runs(str(eval_dir)):
    rows = read_rollout(csv_path)
    if not rows:
      continue
    d = {b: qc_rollout(rows, b) for b in BUDGETS}
    summ = load_summary(Path(csv_path).parent) or {}
    seeds.append({
      "seed": seed,
      "qc": {b: d[b]["qc"] for b in BUDGETS},
      "ttfb": d[PRIMARY]["ttfb"],
      "episode_s": d[PRIMARY]["episode_s"],
      "completion": float(summ.get("track_completion", 0.0)),
      "mpkpe": float(summ.get("mpkpe_mean_cm", 0.0)),
      "root": float(summ.get("root_err_mean_cm", 0.0)),
      "bursts": burst_windows(rows),
    })
  if not seeds:
    return [], None
  agg = {
    "n": len(seeds),
    "completion": float(np.mean([s["completion"] for s in seeds])),
    "qc": {b: float(np.mean([s["qc"][b] for s in seeds])) for b in BUDGETS},
    "ttfb_median": float(np.median([s["ttfb"] for s in seeds])),
    "episode_s": float(np.mean([s["episode_s"] for s in seeds])),
    "mpkpe": float(np.mean([s["mpkpe"] for s in seeds])),
    "root": float(np.mean([s["root"] for s in seeds])),
    "bursts_per_rollout": float(np.mean([len(s["bursts"]) for s in seeds])),
    "burst_s_per_rollout": float(np.mean([sum(d for _, d in s["bursts"]) for s in seeds])),
  }
  return seeds, agg


def paired(a_seeds, b_seeds, b_key):
  """按 seed 配对差（a - b），返回 (mean, n_pos, n)。"""
  bmap = {s["seed"]: s for s in b_seeds}
  diffs = []
  for s in a_seeds:
    o = bmap.get(s["seed"])
    if o is None:
      continue
    diffs.append(s["qc"][b_key] - o["qc"][b_key])
  if not diffs:
    return None, 0, 0
  return float(np.mean(diffs)), sum(1 for d in diffs if d > 0), len(diffs)


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", required=True)
  ap.add_argument("--figure", action="store_true")
  ap.add_argument("--title", default="LAB34 error-budget termination vs LAB31 far")
  args = ap.parse_args()
  run = Path(args.run).resolve()
  repo = Path(__file__).resolve().parent.parent

  res = {}
  for name, base in ((ARM, run / "eval" / ARM), ("far", repo / FAR_DIR)):
    for w in WINS:
      seeds, agg = arm_stats(base / w)
      res["%s@%s" % (name, w)] = {"seeds": seeds, "agg": agg}
      if agg is None:
        print("[warn] %s@%s 没有 rollout" % (name, w))
  a = res["%s@w040" % ARM]["agg"]
  f = res["far@w040"]["agg"]
  sane = [res["%s@%s" % (ARM, w)]["agg"] for w in SANE_WINS]
  sane_ok = all(s is not None for s in sane)

  # 判定
  if a is None:
    tag, why = "(X)", "本臂还没有 w040 rollout"
  elif not sane_ok:
    tag, why = "(X)", "训练窗自检缺失"
  elif (bad := [(w, k, v) for w, g in zip(SANE_WINS, sane) for k, v in
                (("QC@20", g["qc"][PRIMARY]), ("完成度", g["completion"])) if v < 0.95]):
    tag, why = "(X)", "训练窗自检门未过：" + "、".join("%s %s %.3f < 0.95" % t for t in bad)
  elif a["completion"] < 0.30:
    tag, why = "(X)", "主探针完成度 %.3f < 0.30：终止过狠或没学会" % a["completion"]
  elif a["qc"][PRIMARY] >= 0.75 and a["completion"] >= 0.90:
    tag, why = "(A)", "QC@20 %.3f ≥ 0.75 且完成度 %.3f ≥ 0.90：修终止有效" % (a["qc"][PRIMARY], a["completion"])
  elif a["qc"][PRIMARY] >= 0.60 or a["completion"] >= 0.60:
    tag, why = "(B)", "QC@20 %.3f、完成度 %.3f：部分有效或付了代价" % (a["qc"][PRIMARY], a["completion"])
  else:
    tag, why = "(C)", "QC@20 %.3f ≤ 0.60：终止不够，转奖励侧" % a["qc"][PRIMARY]

  m, npos, n = paired(res["%s@w040" % ARM]["seeds"], res["far@w040"]["seeds"], PRIMARY)
  obj = {"arm": ARM, "windows": WINS, "primary_cm": PRIMARY, "budgets_cm": list(BUDGETS),
         "window_steps": WINDOW_STEPS, "verdict_tag": tag, "verdict_reason": why,
         "paired_qc_delta_vs_far": None if m is None else {
           "mean": round(m, 4), "n_pos": npos, "n": n},
         "results": {k: {"agg": v["agg"], "seeds": v["seeds"]} for k, v in res.items()}}
  (run / "lab34_quality.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

  def fmt(x, nd=3):
    return "-" if x is None else ("%.*f" % (nd, x))

  L = ["# LAB34 误差预算终止（%s）" % run.name, "",
       "定义：mpkpe（14 body 世界坐标平均位置误差）或 root_xy（pelvis 水平误差）> %d cm，连续 25 步（0.5 s @50 fps）→ 终止；"
       "启动豁免 25 步。评估协议与 LAB33 相同（w040 × 种子 101–110；训练窗 w000/w100 × 101–105；held-out fight1 120–140 s × 101–105）。" % PRIMARY, "",
       "## 1. 主探针 w040（10 种子）", "",
       "| 臂 | 完成度 | QC@15 | **QC@20** | QC@25 | TTFB@20 中位 (s) | MPKPE (cm) | root (cm) | 虚拟预算终止 / rollout |",
       "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
  for name, key in (("far（基线）", "far@w040"), (ARM, "budget@w040")):
    g = res[key]["agg"]
    if g is None:
      L.append("| %s | - | - | - | - | - | - | - | - |" % name)
      continue
    L.append("| %s | %s | %s | **%s** | %s | %s | %s | %s | %s |" % (
      name, fmt(g["completion"]), fmt(g["qc"][15]), fmt(g["qc"][20]), fmt(g["qc"][25]),
      fmt(g["ttfb_median"], 2), fmt(g["mpkpe"], 1), fmt(g["root"], 1), fmt(g["bursts_per_rollout"], 2)))
  L += ["", "## 2. 训练窗与 held-out（各 5 种子，旁观）", "",
        "| 窗口 | 完成度 | QC@20 | MPKPE (cm) | root (cm) |", "| --- | --- | --- | --- | --- |"]
  for w in ("w000", "w100", "heldout"):
    g = res["%s@%s" % (ARM, w)]["agg"]
    L.append("| %s | %s | %s | %s | %s |" % (w, fmt(g and g["completion"]), fmt(g and g["qc"][20]),
                                             fmt(g and g["mpkpe"], 1), fmt(g and g["root"], 1)))
  L += ["", "## 3. 逐种子 QC@20（w040）", "",
        "| seed | far | budget | Δ |", "| --- | --- | --- | --- |"]
  bmap = {s["seed"]: s for s in res["far@w040"]["seeds"]}
  for s in res["%s@w040" % ARM]["seeds"]:
    o = bmap.get(s["seed"])
    L.append("| %d | %s | %s | %s |" % (s["seed"],
             fmt(o and o["qc"][20]), fmt(s["qc"][20]),
             fmt(o and (s["qc"][20] - o["qc"][20]), 3)))
  if m is not None:
    L += ["", "配对差（budget − far）：均值 **%+0.3f**，%d/%d 为正。" % (m, npos, n)]
  if a is not None and a["n"] < 10:
    L += ["", "> 注意：w040 只有 %d 个种子（协议要求 10 个），本次判定不完整。" % a["n"]]
  L += ["", "## 4. 判定", "",
        "**(%s)** %s" % (tag[1], why), "",
        "判据（先注册）：(A) QC@20 ≥ 0.75 且完成度 ≥ 0.90；(B) QC@20 0.60–0.75 或完成度 0.60–0.90；"
        "(C) QC@20 ≤ 0.60；(X) 自检门不过或主探针完成度 < 0.30。"]
  (run / "lab34_quality.md").write_text("\n".join(L) + "\n", encoding="utf-8")
  print("\n".join(L[:40]))
  print("\n[lab34] 判定 %s：%s" % (tag, why))

  if args.figure:
    fig_path = run / "lab34_quality.png"
    try:
      make_figure(res, fig_path, args.title)
      print("[lab34] 图：%s" % fig_path)
    except Exception as e:  # 图失败不影响判分
      print("[warn] 出图失败：%s" % e)
  return 0


def make_figure(res, out, title):
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  fig, axes = plt.subplots(1, 2, figsize=(15, 6))
  ax = axes[0]
  labels = ["far\n(3 seg, no budget)", "budget\n(3 seg, +budget term)"]
  keys = ["far@w040", "budget@w040"]
  comp = [res[k]["agg"]["completion"] if res[k]["agg"] else 0 for k in keys]
  qc20 = [res[k]["agg"]["qc"][20] if res[k]["agg"] else 0 for k in keys]
  x = np.arange(2)
  ax.bar(x - 0.2, comp, 0.4, color="#b0b0b0", label="track completion (z-only termination)")
  ax.bar(x + 0.2, qc20, 0.4, color="#2f7ec4", label="QC@20 (mpkpe & root both ≤ 20 cm)")
  for i, (c, q) in enumerate(zip(comp, qc20)):
    ax.text(i - 0.2, c + 0.01, "%.3f" % c, ha="center", fontsize=10)
    ax.text(i + 0.2, q + 0.01, "%.3f" % q, ha="center", fontsize=10)
  ax.axhline(0.75, ls="--", lw=1, color="#2f7ec4")
  ax.set_xticks(x, labels)
  ax.set_ylim(0, 1.1)
  ax.set_ylabel("fraction of the 20 s clip")
  ax.set_title("same rollouts, two rulers")
  ax.legend(loc="lower right", fontsize=9)

  ax = axes[1]
  far = {s["seed"]: s for s in res["far@w040"]["seeds"]}
  bud = {s["seed"]: s for s in res["budget@w040"]["seeds"]}
  seeds = sorted(set(far) | set(bud))
  ax.plot(seeds, [far.get(s, {}).get("qc", {}).get(20, np.nan) for s in seeds], "o-", color="#d1495b", label="far (baseline)")
  ax.plot(seeds, [bud.get(s, {}).get("qc", {}).get(20, np.nan) for s in seeds], "s-", color="#2f7ec4", label="budget (new term)")
  ax.axhline(0.60, ls=":", color="#888")
  ax.axhline(0.75, ls="--", color="#2f7ec4")
  ax.set_xlabel("eval seed")
  ax.set_ylabel("QC@20 cm")
  ax.set_title("per-seed QC@20 on dance1 40-60 s")
  ax.legend(loc="lower right", fontsize=9)
  fig.suptitle(title)
  fig.tight_layout()
  fig.savefig(out, dpi=150)
  plt.close(fig)


if __name__ == "__main__":
  raise SystemExit(main())

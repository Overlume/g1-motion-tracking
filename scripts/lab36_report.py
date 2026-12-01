#!/usr/bin/env python3
"""LAB36 判分：ee-z max 奖励（+ LAB35 mpkpe 奖励）vs LAB35 reward 与 LAB31 far。

读 `$RUN/eval/eez/<win>/seed*/{metrics.csv,summary.json}`，对照：
  - far    = runs/20261129-002-lab31-nearfar/eval/far（3 段、无奖励项）
  - reward = runs/20261201-002-lab35-reward/eval/reward（3 段 + mpkpe l1）
输出：
  - 完成度 / QC@15,20,25 / TTFB@20 / MPKPE / root / 末段存活 s（均值 + 逐种子）
  - 奖励项核验：arms/eez/logs/g1_tracking/*/params/env.yaml 里
      rewards.motion_mpkpe_l1.weight == 1.0 且 params.scale_cm == 20.0
      rewards.motion_ee_z_l1.weight == 1.0 且 params.scale_m  == 0.25
    以及 terminations 里不应出现 error_budget（协议核对，不参与判分）
  - 预注册判据 (A)/(B)/(C)/(X)（D51 决定 3）

用法：
  environment/.venv/bin/python scripts/lab36_report.py --run runs/YYYYMMDD-NNN-lab36-eez --figure
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab33_quality import find_runs, qc_rollout, read_rollout  # noqa: E402

FAR_DIR = "runs/20261129-002-lab31-nearfar/eval/far"
REWARD_DIR = "runs/20261201-002-lab35-reward/eval/reward"
ARM = "eez"
WINS = ("w040", "w000", "w100", "heldout")
SANE_WINS = ("w000", "w100")
PRIMARY = 20
BUDGETS = (15, 20, 25)
REWARD_KEYS = {
  "motion_mpkpe_l1": ("scale_cm: 20.0",),
  "motion_ee_z_l1": ("scale_m: 0.25",),
}


def load_summary(p: Path):
  f = p / "summary.json"
  if not f.is_file():
    return None
  return json.loads(f.read_text(encoding="utf-8"))


def _yaml_block(txt, key):
  out, on = [], False
  for ln in txt.splitlines():
    if ln.startswith("  " + key + ":"):
      on = True
      out.append(ln)
      continue
    if on:
      if (ln[:1] not in (" ", "")) or (ln.startswith("  ") and not ln.startswith("   ")):
        break
      out.append(ln)
  return "\n".join(out)


def check_reward_cfg(run: Path):
  """核对 env.yaml 里两个奖励项与终止项。返回 (ok, note)。"""
  pats = sorted(run.glob("arms/%s/logs/g1_tracking/*/params/env.yaml" % ARM))
  if not pats:
    return None, "找不到 arms/%s/logs/g1_tracking/*/params/env.yaml" % ARM
  p = pats[-1]
  txt = p.read_text(encoding="utf-8")
  parts, ok = [], True
  for key, extras in REWARD_KEYS.items():
    blk = _yaml_block(txt, key)
    if not blk:
      ok = False
      parts.append("%s 缺失" % key)
      continue
    w = "weight: 1.0" in blk
    ex = all(e in blk for e in extras)
    ok = ok and w and ex
    parts.append("%s weight 1.0=%s、%s=%s" % (key, w, "、".join(extras), ex))
  term = _yaml_block(txt, "terminations")
  no_budget = "error_budget" not in term
  ok = ok and no_budget
  parts.append("terminations 无 error_budget=%s" % no_budget)
  return ok, "；".join(parts) + "（%s）" % p.name


def arm_stats(eval_dir: Path):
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
  }
  return seeds, agg


def paired(a_seeds, b_seeds, key=PRIMARY):
  bmap = {s["seed"]: s for s in b_seeds}
  diffs = []
  for s in a_seeds:
    o = bmap.get(s["seed"])
    if o is None:
      continue
    diffs.append(s["qc"][key] - o["qc"][key])
  if not diffs:
    return None, 0, 0
  return float(np.mean(diffs)), sum(1 for d in diffs if d > 0), len(diffs)


def fmt(x, nd=3):
  return "-" if x is None else ("%.*f" % (nd, x))


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", required=True)
  ap.add_argument("--figure", action="store_true")
  ap.add_argument("--title", default="LAB36 ee-z max reward vs LAB35 reward and LAB31 far")
  args = ap.parse_args()
  run = Path(args.run).resolve()
  repo = Path(__file__).resolve().parent.parent

  res = {}
  for name, base in ((ARM, run / "eval" / ARM), ("reward", repo / REWARD_DIR), ("far", repo / FAR_DIR)):
    for w in WINS:
      seeds, agg = arm_stats(base / w)
      res["%s@%s" % (name, w)] = {"seeds": seeds, "agg": agg}
      if agg is None:
        print("[warn] %s@%s 没有 rollout" % (name, w))
  a = res["%s@w040" % ARM]["agg"]
  sane = [res["%s@%s" % (ARM, w)]["agg"] for w in SANE_WINS]
  sane_ok = all(s is not None for s in sane)
  cfg_ok, cfg_note = check_reward_cfg(run)
  print("[lab36] 奖励项核验：%s — %s" % ("PASS" if cfg_ok else ("FAIL" if cfg_ok is False else "未知"), cfg_note))

  # 判定（D51 决定 3）
  if a is None:
    tag, why = "(X)", "本臂还没有 w040 rollout"
  elif not sane_ok:
    tag, why = "(X)", "训练窗自检缺失"
  elif (bad := [(w, "完成度", g["completion"]) for w, g in zip(SANE_WINS, sane) if g["completion"] < 0.95] +
              [("w100", "QC@20", sane[1]["qc"][PRIMARY])] if sane[1]["qc"][PRIMARY] < 0.60 else []):
    tag, why = "(X)", "训练窗自检门未过：" + "、".join("%s %s %.3f 低于门槛" % t for t in bad)
  elif a["completion"] < 0.30:
    tag, why = "(X)", "主探针完成度 %.3f < 0.30：奖励把策略带崩了" % a["completion"]
  elif a["completion"] >= 0.90 and a["qc"][PRIMARY] >= 0.60:
    tag, why = "(A)", "完成度 %.3f ≥ 0.90 且 QC@20 %.3f ≥ 0.60：奖励与终止对齐成功" % (a["completion"], a["qc"][PRIMARY])
  elif a["completion"] >= 0.90:
    tag, why = "(B)", "完成度 %.3f ≥ 0.90 但 QC@20 %.3f < 0.60：保住了完成度，精度没抬起来" % (a["completion"], a["qc"][PRIMARY])
  else:
    tag, why = "(C)", "完成度 %.3f 在 0.30–0.90：只解决了一半（ee 线仍在砍、或砍得更早）" % a["completion"]

  m_rw, npos_rw, n_rw = paired(res["%s@w040" % ARM]["seeds"], res["reward@w040"]["seeds"])
  m_far, npos_far, n_far = paired(res["%s@w040" % ARM]["seeds"], res["far@w040"]["seeds"])
  obj = {"arm": ARM, "windows": WINS, "primary_cm": PRIMARY, "budgets_cm": list(BUDGETS),
         "reward_keys": sorted(REWARD_KEYS), "reward_cfg_ok": cfg_ok, "reward_cfg_note": cfg_note,
         "verdict_tag": tag, "verdict_reason": why,
         "paired_qc_delta_vs_reward": None if m_rw is None else {"mean": round(m_rw, 4), "n_pos": npos_rw, "n": n_rw},
         "paired_qc_delta_vs_far": None if m_far is None else {"mean": round(m_far, 4), "n_pos": npos_far, "n": n_far},
         "results": {k: {"agg": v["agg"], "seeds": v["seeds"]} for k, v in res.items()}}
  (run / "lab36_quality.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

  L = ["# LAB36 奖励对齐终止（%s）" % run.name, "",
       "奖励项：motion_mpkpe_l1 = -(mpkpe_cm / 20)（w 1.0，同 LAB35）+ motion_ee_z_l1 = -max_{4 ee}(|z_err|) / 0.25 m（w 1.0，本 lab 新增）。"
       "终止项 / 数据 / 迭代 / 种子 / 热启动全部同 LAB31 far。", "",
       "协议核验：奖励项 %s —— %s" % ("PASS" if cfg_ok else ("FAIL" if cfg_ok is False else "未知"), cfg_note), "",
       "## 1. 主探针 w040（10 种子）", "",
       "| 臂 | 完成度 | QC@15 | **QC@20** | QC@25 | TTFB@20 中位 (s) | 末段存活 (s) | MPKPE (cm) | root (cm) |",
       "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
  for name, key in (("far（基线）", "far@w040"), ("reward（LAB35）", "reward@w040"), ("eez（本格）", "eez@w040")):
    g = res[key]["agg"]
    if g is None:
      L.append("| %s | - | - | - | - | - | - | - | - |" % name)
      continue
    L.append("| %s | %s | %s | **%s** | %s | %s | %s | %s | %s |" % (
      name, fmt(g["completion"]), fmt(g["qc"][15]), fmt(g["qc"][20]), fmt(g["qc"][25]),
      fmt(g["ttfb_median"], 2), fmt(g["episode_s"], 2), fmt(g["mpkpe"], 1), fmt(g["root"], 1)))
  L += ["", "## 2. 训练窗与 held-out（各 5 种子，旁观）", "",
        "| 窗口 | 完成度 | QC@20 | MPKPE (cm) | root (cm) |", "| --- | --- | --- | --- | --- |"]
  for w in ("w000", "w100", "heldout"):
    g = res["%s@%s" % (ARM, w)]["agg"]
    L.append("| %s | %s | %s | %s | %s |" % (w, fmt(g and g["completion"]), fmt(g and g["qc"][20]),
                                             fmt(g and g["mpkpe"], 1), fmt(g and g["root"], 1)))
  L += ["", "## 3. 逐种子 QC@20（w040）", "",
        "| seed | far | reward | eez | Δ(eez−reward) |", "| --- | --- | --- | --- | --- |"]
  bmap = {s["seed"]: s for s in res["far@w040"]["seeds"]}
  rmap = {s["seed"]: s for s in res["reward@w040"]["seeds"]}
  for s in res["%s@w040" % ARM]["seeds"]:
    o, q = bmap.get(s["seed"]), rmap.get(s["seed"])
    L.append("| %d | %s | %s | %s | %s |" % (s["seed"], fmt(o and o["qc"][20]), fmt(q and q["qc"][20]),
                                             fmt(s["qc"][20]), fmt(q and (s["qc"][20] - q["qc"][20]), 3)))
  if m_rw is not None:
    L += ["", "配对差（eez − reward）：均值 **%+0.3f**，%d/%d 为正。" % (m_rw, npos_rw, n_rw)]
  if m_far is not None:
    L += ["配对差（eez − far）：均值 **%+0.3f**，%d/%d 为正。" % (m_far, npos_far, n_far)]
  if a is not None and a["n"] < 10:
    L += ["", "> 注意：w040 只有 %d 个种子（协议要求 10 个），本次判定不完整。" % a["n"]]
  L += ["", "## 4. 判定", "",
        "**(%s)** %s" % (tag[1], why), "",
        "判据（先注册，D51 决定 3）：(A) 完成度 ≥ 0.90 且 QC@20 ≥ 0.60；(B) 完成度 ≥ 0.90 且 QC@20 < 0.60；"
        "(C) 完成度 0.30–0.90；(X) 完成度 < 0.30 或训练窗自检门不过（w000/w100 完成度 < 0.95 或 w100 QC@20 < 0.60）。"
        "自检门槛参照：far 自身 w000 完成度 0.999 / QC@20 0.998、w100 完成度 0.999 / QC@20 0.844。"]
  (run / "lab36_quality.md").write_text("\n".join(L) + "\n", encoding="utf-8")
  print("\n".join(L))
  print("\n[lab36] 判定 %s：%s" % (tag, why))

  if args.figure:
    fig_path = run / "lab36_quality.png"
    try:
      make_figure(res, fig_path, args.title)
      print("[lab36] 图：%s" % fig_path)
    except Exception as e:
      print("[warn] 出图失败：%s" % e)
  return 0


def make_figure(res, out, title):
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  fig, axes = plt.subplots(1, 2, figsize=(15, 6))
  ax = axes[0]
  labels = ["far\n(3 seg, no reward)", "reward\n(+mpkpe l1)", "eez\n(+mpkpe + ee-z max)"]
  keys = ["far@w040", "reward@w040", "eez@w040"]
  comp = [res[k]["agg"]["completion"] if res[k]["agg"] else 0 for k in keys]
  qc20 = [res[k]["agg"]["qc"][20] if res[k]["agg"] else 0 for k in keys]
  x = np.arange(3)
  ax.bar(x - 0.2, comp, 0.4, color="#b0b0b0", label="track completion (z-only termination)")
  ax.bar(x + 0.2, qc20, 0.4, color="#2f7ec4", label="QC@20 (mpkpe & root both <= 20 cm)")
  for i, (c, q) in enumerate(zip(comp, qc20)):
    ax.text(i - 0.2, c + 0.01, "%.3f" % c, ha="center", fontsize=10)
    ax.text(i + 0.2, q + 0.01, "%.3f" % q, ha="center", fontsize=10)
  ax.axhline(0.90, ls="--", lw=1, color="#666")
  ax.axhline(0.60, ls=":", lw=1, color="#2f7ec4")
  ax.set_xticks(x, labels)
  ax.set_ylim(0, 1.1)
  ax.set_ylabel("fraction of the 20 s clip")
  ax.set_title("same rollouts, three arms")
  ax.legend(loc="lower right", fontsize=9)

  ax = axes[1]
  far = {s["seed"]: s for s in res["far@w040"]["seeds"]}
  rw = {s["seed"]: s for s in res["reward@w040"]["seeds"]}
  ez = {s["seed"]: s for s in res["eez@w040"]["seeds"]}
  seeds = sorted(set(far) | set(rw) | set(ez))
  ax.plot(seeds, [far.get(s, {}).get("qc", {}).get(20, np.nan) for s in seeds], "o-", color="#d1495b", label="far (baseline)")
  ax.plot(seeds, [rw.get(s, {}).get("qc", {}).get(20, np.nan) for s in seeds], "s-", color="#8d6bb8", label="reward (mpkpe l1)")
  ax.plot(seeds, [ez.get(s, {}).get("qc", {}).get(20, np.nan) for s in seeds], "^-", color="#2f7ec4", label="eez (mpkpe + ee-z max)")
  ax.axhline(0.60, ls=":", color="#888")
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

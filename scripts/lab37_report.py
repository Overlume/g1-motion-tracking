#!/usr/bin/env python3
"""LAB37 判分：ee-z 奖励权重 4.0（LAB36 同形状）vs LAB36 eez、LAB35 reward、LAB31 far。

读 `$RUN/eval/eez4/<win>/seed*/{metrics.csv,summary.json}`，输出主表 / 自检 / 逐种子 / 判定，
并按 D52 决定 2 的判据判 (A)/(B)/(C)/(X)。协议核验：env.yaml 里
  rewards.motion_mpkpe_l1: weight 1.0、scale_cm 20.0
  rewards.motion_ee_z_l1:  weight 4.0、scale_m 0.25（本格唯一改动）
  terminations 不含 error_budget。

用法：
  environment/.venv/bin/python scripts/lab37_report.py --run runs/YYYYMMDD-NNN-lab37-eez4 --figure
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab33_quality import find_runs, qc_rollout, read_rollout  # noqa: E402
from lab36_report import arm_stats, fmt, load_summary, paired  # noqa: E402

FAR_DIR = "runs/20261129-002-lab31-nearfar/eval/far"
REWARD_DIR = "runs/20261201-002-lab35-reward/eval/reward"
EEZ_DIR = "runs/20261201-003-lab36-eez/eval/eez"
ARM = "eez4"
WINS = ("w040", "w000", "w100", "heldout")
SANE_WINS = ("w000", "w100")
PRIMARY = 20
BUDGETS = (15, 20, 25)
REWARD_KEYS = {
  "motion_mpkpe_l1": ("weight: 1.0", "scale_cm: 20.0"),
  "motion_ee_z_l1": ("weight: 4.0", "scale_m: 0.25"),
}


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
  pats = sorted(run.glob("arms/%s/logs/g1_tracking/*/params/env.yaml" % ARM))
  if not pats:
    return None, "找不到 arms/%s/logs/g1_tracking/*/params/env.yaml" % ARM
  p = pats[-1]
  txt = p.read_text(encoding="utf-8")
  parts, ok = [], True
  for key, needles in REWARD_KEYS.items():
    blk = _yaml_block(txt, key)
    if not blk:
      ok = False
      parts.append("%s 缺失" % key)
      continue
    hit = all(nd in blk for nd in needles)
    ok = ok and hit
    parts.append("%s %s" % (key, "、".join(needles)) + ("=True" if hit else "=False"))
  no_budget = "error_budget" not in _yaml_block(txt, "terminations")
  ok = ok and no_budget
  parts.append("terminations 无 error_budget=%s" % no_budget)
  return ok, "；".join(parts) + "（%s）" % p.name


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", required=True)
  ap.add_argument("--figure", action="store_true")
  ap.add_argument("--title", default="LAB37 ee-z weight 4.0 vs LAB36 eez (w 1.0), LAB35 reward and LAB31 far")
  args = ap.parse_args()
  run = Path(args.run).resolve()
  repo = Path(__file__).resolve().parent.parent

  res = {}
  for name, base in ((ARM, run / "eval" / ARM), ("eez36", repo / EEZ_DIR),
                     ("reward", repo / REWARD_DIR), ("far", repo / FAR_DIR)):
    for w in WINS:
      seeds, agg = arm_stats(base / w)
      res["%s@%s" % (name, w)] = {"seeds": seeds, "agg": agg}
      if agg is None:
        print("[warn] %s@%s 没有 rollout" % (name, w))
  a = res["%s@w040" % ARM]["agg"]
  sane = [res["%s@%s" % (ARM, w)]["agg"] for w in SANE_WINS]
  sane_ok = all(s is not None for s in sane)
  cfg_ok, cfg_note = check_reward_cfg(run)
  print("[lab37] 奖励项核验：%s — %s" % ("PASS" if cfg_ok else ("FAIL" if cfg_ok is False else "未知"), cfg_note))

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
    tag, why = "(A)", "完成度 %.3f ≥ 0.90 且 QC@20 %.3f ≥ 0.60：定标成功" % (a["completion"], a["qc"][PRIMARY])
  elif a["completion"] >= 0.90:
    tag, why = "(B)", "完成度 %.3f ≥ 0.90 但 QC@20 %.3f < 0.60：完成度回来、精度没抬起" % (a["completion"], a["qc"][PRIMARY])
  else:
    tag, why = "(C)", "完成度 %.3f 在 0.30–0.90：权重 4.0 仍未破尖峰" % a["completion"]

  pairs = {}
  for other in ("eez36", "reward", "far"):
    m, npos, n = paired(res["%s@w040" % ARM]["seeds"], res["%s@w040" % other]["seeds"])
    pairs[other] = None if m is None else {"mean": round(m, 4), "n_pos": npos, "n": n}
  obj = {"arm": ARM, "windows": WINS, "primary_cm": PRIMARY, "budgets_cm": list(BUDGETS),
         "reward_keys": sorted(REWARD_KEYS), "reward_cfg_ok": cfg_ok, "reward_cfg_note": cfg_note,
         "verdict_tag": tag, "verdict_reason": why, "paired_qc_delta": pairs,
         "results": {k: {"agg": v["agg"], "seeds": v["seeds"]} for k, v in res.items()}}
  (run / "lab37_quality.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

  names = [("far（基线）", "far"), ("reward（LAB35）", "reward"), ("eez（LAB36）", "eez36"), ("eez4（本格）", ARM)]
  L = ["# LAB37 ee-z 奖励定标（权重 4.0）（%s）" % run.name, "",
       "奖励项：motion_mpkpe_l1 = -(mpkpe_cm / 20)（w 1.0，同 LAB35）+ motion_ee_z_l1 = -max_{4 ee}(|z_err|) / 0.25 m（w **4.0**，本格唯一改动）。"
       "终止项 / 数据 / 迭代 / 种子 / 热启动全部同 LAB31 far / LAB36。", "",
       "协议核验：奖励项 %s —— %s" % ("PASS" if cfg_ok else ("FAIL" if cfg_ok is False else "未知"), cfg_note), "",
       "## 1. 主探针 w040（10 种子）", "",
       "| 臂 | 完成度 | QC@15 | **QC@20** | QC@25 | TTFB@20 中位 (s) | 末段存活 (s) | MPKPE (cm) | root (cm) |",
       "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
  for label, key in names:
    g = res["%s@w040" % key]["agg"]
    if g is None:
      L.append("| %s | - | - | - | - | - | - | - | - |" % label); continue
    L.append("| %s | %s | %s | **%s** | %s | %s | %s | %s | %s |" % (
      label, fmt(g["completion"]), fmt(g["qc"][15]), fmt(g["qc"][20]), fmt(g["qc"][25]),
      fmt(g["ttfb_median"], 2), fmt(g["episode_s"], 2), fmt(g["mpkpe"], 1), fmt(g["root"], 1)))
  L += ["", "## 2. 训练窗与 held-out（各 5 种子，旁观）", "",
        "| 窗口 | 完成度 | QC@20 | MPKPE (cm) | root (cm) |", "| --- | --- | --- | --- | --- |"]
  for w in ("w000", "w100", "heldout"):
    g = res["%s@%s" % (ARM, w)]["agg"]
    L.append("| %s | %s | %s | %s | %s |" % (w, fmt(g and g["completion"]), fmt(g and g["qc"][20]),
                                             fmt(g and g["mpkpe"], 1), fmt(g and g["root"], 1)))
  L += ["", "## 3. 逐种子 QC@20（w040）", "",
        "| seed | far | reward | eez(w1.0) | eez4(w4.0) | Δ(eez4−eez) |", "| --- | --- | --- | --- | --- | --- |"]
  maps = {k: {s["seed"]: s for s in res["%s@w040" % k]["seeds"]} for k in ("far", "reward", "eez36")}
  for s in res["%s@w040" % ARM]["seeds"]:
    o = maps["eez36"].get(s["seed"])
    L.append("| %d | %s | %s | %s | %s | %s |" % (
      s["seed"], fmt(maps["far"].get(s["seed"], {}).get("qc", {}).get(20)),
      fmt(maps["reward"].get(s["seed"], {}).get("qc", {}).get(20)),
      fmt(o and o["qc"][20]), fmt(s["qc"][20]), fmt(o and (s["qc"][20] - o["qc"][20]), 3)))
  for other, lbl in (("eez36", "eez4 − eez(LAB36)"), ("reward", "eez4 − reward(LAB35)"), ("far", "eez4 − far")):
    p = pairs[other]
    if p:
      L += ["", "配对差（%s）：均值 **%+0.3f**，%d/%d 为正。" % (lbl, p["mean"], p["n_pos"], p["n"])]
  if a is not None and a["n"] < 10:
    L += ["", "> 注意：w040 只有 %d 个种子（协议要求 10 个），本次判定不完整。" % a["n"]]
  L += ["", "## 4. 判定", "", "**(%s)** %s" % (tag[1], why), "",
        "判据（先注册，D52 决定 2 沿用 LAB36）：(A) 完成度 ≥ 0.90 且 QC@20 ≥ 0.60；(B) 完成度 ≥ 0.90 且 QC@20 < 0.60；"
        "(C) 完成度 0.30–0.90；(X) 完成度 < 0.30 或训练窗自检门不过（w000/w100 完成度 < 0.95 或 w100 QC@20 < 0.60）。"
        "若本格仍 (C)/(X) → 奖励侧精度路线关门（D52 决定 3）。"]
  (run / "lab37_quality.md").write_text("\n".join(L) + "\n", encoding="utf-8")
  print("\n".join(L))
  print("\n[lab37] 判定 %s：%s" % (tag, why))

  if args.figure:
    fig_path = run / "lab37_quality.png"
    try:
      make_figure(res, fig_path, args.title)
      print("[lab37] 图：%s" % fig_path)
    except Exception as e:
      print("[warn] 出图失败：%s" % e)
  return 0


def make_figure(res, out, title):
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  fig, axes = plt.subplots(1, 2, figsize=(15, 6))
  ax = axes[0]
  keys = ["far", "reward", "eez36", "eez4"]
  labels = ["far\n(3 seg, no reward)", "reward\n(+mpkpe l1)", "eez\n(ee-z w 1.0)", "eez4\n(ee-z w 4.0)"]
  comp = [res["%s@w040" % k]["agg"]["completion"] if res["%s@w040" % k]["agg"] else 0 for k in keys]
  qc20 = [res["%s@w040" % k]["agg"]["qc"][20] if res["%s@w040" % k]["agg"] else 0 for k in keys]
  x = np.arange(4)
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
  ax.set_title("same rollouts, four arms")
  ax.legend(loc="lower right", fontsize=9)

  ax = axes[1]
  maps = {k: {s["seed"]: s for s in res["%s@w040" % k]["seeds"]} for k in keys}
  seeds = sorted(maps["far"])
  colors = {"far": "#d1495b", "reward": "#8d6bb8", "eez36": "#2f7ec4", "eez4": "#1b8a5a"}
  mk = {"far": "o-", "reward": "s-", "eez36": "^-", "eez4": "D-"}
  for k in keys:
    ax.plot(seeds, [maps[k].get(s, {}).get("qc", {}).get(20, np.nan) for s in seeds], mk[k], color=colors[k], label=k)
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

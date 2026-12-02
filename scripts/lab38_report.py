#!/usr/bin/env python3
"""LAB38 判分：far 的第二训练 seed（agent seed 1）vs LAB31 far（seed 0）。

读数：$RUN/eval/far_s1/<win>/seed*/{metrics.csv,summary.json}，对照
  - far = runs/20261129-002-lab31-nearfar/eval/far（3 段 / 2999 帧 / seed 0 / 无奖励项）
输出：
  - 完成度 / QC@15,20,25 / TTFB@20 / MPKPE / root / 末段存活（均值 + 逐种子配对）
  - 协议核验：env.yaml 顶层 seed == 1；terminations 与 far 逐行相同；rewards 不含
    motion_mpkpe_l1 / motion_ee_z_l1；motion_packed 的 joint_pos / joint_vel / motion_ends
    sha 与 far 一致（单因素：只换训练 seed）
  - 预注册判据 (A)/(B)/(C)/(X)（D53 决定 3）

用法：
  environment/.venv/bin/python scripts/lab38_report.py --run runs/YYYYMMDD-NNN-lab38-far-s1 --figure
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab33_quality import find_runs, read_rollout  # noqa: E402
from lab36_report import arm_stats, fmt, load_summary, paired  # noqa: E402

FAR_DIR = "runs/20261129-002-lab31-nearfar/eval/far"
FAR_ARMS = "runs/20261129-002-lab31-nearfar/arms/far"
ARM = "far_s1"
WINS = ("w040", "w000", "w100", "heldout")
SANE_WINS = ("w000", "w100")
PRIMARY = 20
BUDGETS = (15, 20, 25)
FORBIDDEN_REWARDS = ("motion_mpkpe_l1", "motion_ee_z_l1")
PACKED_FILES = ("joint_pos.npy", "joint_vel.npy", "motion_ends.npy")


def sha8(p: Path) -> str:
  import hashlib
  h = hashlib.sha256()
  with p.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()[:8]




def block(txt: str, key: str):
  lines = txt.splitlines()
  start = None
  for i, ln in enumerate(lines):
    if ln.strip() == key + ":" and (ln == ln.lstrip() or ln.startswith("  ")):
      start = i; break
  if start is None:
    return ""
  ind = len(lines[start]) - len(lines[start].lstrip())
  out = [lines[start]]
  for ln in lines[start + 1:]:
    if not ln.strip():
      continue
    cur = len(ln) - len(ln.lstrip())
    if cur <= ind:
      break
    out.append(ln)
  return chr(10).join(out)

def env_yaml(base: Path):
  pats = sorted(base.glob("logs/g1_tracking/*/params/env.yaml"))
  return pats[-1] if pats else None


def check_protocol(run: Path, repo: Path):
  """核验「只换了训练 seed」。返回 (ok, [note...], detail)。"""
  notes, detail = [], {}
  p = env_yaml(run / "arms" / ARM)
  if p is None:
    return None, ["找不到 arms/%s/logs/g1_tracking/*/params/env.yaml" % ARM], detail
  txt = p.read_text(encoding="utf-8")
  ok = True
  m = re.search(r"^seed: (\d+)$", txt, re.M)
  seed_val = int(m.group(1)) if m else None
  detail["seed_yaml"] = seed_val
  seed_ok = seed_val == 1
  ok = ok and seed_ok
  notes.append("env.yaml seed=%s（应 1）%s" % (seed_val, "=True" if seed_ok else "=False"))
  far_p = env_yaml(repo / FAR_ARMS)
  if far_p is None:
    ok = False; notes.append("找不到 far 的 env.yaml，无法对比")
  else:
    far_txt = far_p.read_text(encoding="utf-8")
    t_new, t_far = block(txt, "terminations"), block(far_txt, "terminations")
    term_ok = bool(t_new) and t_new == t_far
    ok = ok and term_ok
    notes.append("terminations 与 far 逐行相同=%s" % term_ok)
    r_new = block(txt, "rewards")
    bad = [k for k in FORBIDDEN_REWARDS if k in r_new]
    rw_ok = not bad
    ok = ok and rw_ok
    notes.append("rewards 无奖励新增项=%s%s" % (rw_ok, ("" if rw_ok else "（发现 %s）" % ",".join(bad))))
    packs = []
    for f in PACKED_FILES:
      a, b = run / "arms" / ARM / "motion_packed" / f, repo / FAR_ARMS / "motion_packed" / f
      if not a.is_file() or not b.is_file():
        packs.append("%s 缺失" % f); ok = False; continue
      same = sha8(a) == sha8(b)
      ok = ok and same
      packs.append("%s %s %s" % (f, sha8(a), "=far" if same else "!=far(" + sha8(b) + ")"))
      detail[f] = sha8(a)
    notes.append("motion_packed：" + "；".join(packs))
  return ok, notes, detail


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", required=True)
  ap.add_argument("--figure", action="store_true")
  ap.add_argument("--title", default="LAB38 far seed 1 vs far seed 0 (same data / protocol)")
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
  cfg_ok, cfg_notes, cfg_detail = check_protocol(run, repo)
  print("[lab38] 协议核验：%s" % ("PASS" if cfg_ok else ("FAIL" if cfg_ok is False else "未知")))
  for n in cfg_notes:
    print("  - " + n)

  delta = None
  if a is not None and f is not None:
    delta = a["qc"][PRIMARY] - f["qc"][PRIMARY]
  if a is None:
    tag, why = "(X)", "本臂还没有 w040 rollout"
  elif not sane_ok:
    tag, why = "(X)", "训练窗自检缺失"
  else:
    bad = [(w, g["completion"]) for w, g in zip(SANE_WINS, sane) if g["completion"] < 0.95]
    if sane[1]["qc"][PRIMARY] < 0.60:
      bad.append(("w100", sane[1]["qc"][PRIMARY]))
    if bad:
      tag, why = "(X)", "训练窗自检门未过：" + "、".join("%s %.3f 低于门槛" % t for t in bad)
    elif a["completion"] < 0.90:
      tag, why = "(X)", "主探针完成度 %.3f < 0.90：第二 seed 没复现基线，先查协议" % a["completion"]
    elif delta is None:
      tag, why = "(X)", "缺 far 基线，无法配对比较"
    elif abs(delta) <= 0.10:
      tag, why = "(A)", "完成度 %.3f、QC@20 %.3f，|ΔQC@20| %.3f ≤ 0.10：可复现" % (a["completion"], a["qc"][PRIMARY], abs(delta))
    elif abs(delta) <= 0.15:
      tag, why = "(B)", "完成度 %.3f、QC@20 %.3f，|ΔQC@20| %.3f ≤ 0.15：基本可复现（区间变宽）" % (a["completion"], a["qc"][PRIMARY], abs(delta))
    else:
      tag, why = "(C)", "|ΔQC@20| %.3f > 0.15：单 seed 结论不稳，QC@20 的量级要写成区间" % abs(delta)

  pdelta = None
  if a is not None and f is not None:
    m, npos, n = paired(res["%s@w040" % ARM]["seeds"], res["far@w040"]["seeds"])
    pdelta = None if m is None else {"mean": round(m, 4), "n_pos": npos, "n": n}
  obj = {"arm": ARM, "windows": WINS, "primary_cm": PRIMARY, "budgets_cm": list(BUDGETS),
         "protocol_ok": cfg_ok, "protocol_notes": cfg_notes, "protocol_detail": cfg_detail,
         "verdict_tag": tag, "verdict_reason": why, "qc20_delta": None if delta is None else round(delta, 4),
         "paired_qc_delta": pdelta,
         "results": {k: {"agg": v["agg"], "seeds": v["seeds"]} for k, v in res.items()}}
  (run / "lab38_quality.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

  L = ["# LAB38 far 第二训练 seed（seed 1）vs far seed 0（%s）" % run.name, "",
       "协议：数据（fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s，3 段 / 2999 帧）/ 3000 iter / 4096 envs / "
       "热启动 `scratch/model_49999.pt` / 终止项 / 25 次评估全同 LAB31 far；本格唯一改动 = agent seed 0 → **1**。", "",
       "协议核验：%s —— %s" % ("PASS" if cfg_ok else ("FAIL" if cfg_ok is False else "未知"), "；".join(cfg_notes)), "",
       "## 1. 主探针 w040（10 种子，配对）", "",
       "| 臂 | 完成度 | QC@15 | **QC@20** | QC@25 | TTFB@20 中位 (s) | 末段存活 (s) | MPKPE (cm) | root (cm) |",
       "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
  for label, key in (("far（seed 0，基线）", "far"), ("far_s1（seed 1，本格）", ARM)):
    g = res["%s@w040" % key]["agg"]
    if g is None:
      L.append("| %s | - | - | - | - | - | - | - | - |" % label); continue
    L.append("| %s | %s | %s | **%s** | %s | %s | %s | %s | %s |" % (
      label, fmt(g["completion"]), fmt(g["qc"][15]), fmt(g["qc"][20]), fmt(g["qc"][25]),
      fmt(g["ttfb_median"], 2), fmt(g["episode_s"], 2), fmt(g["mpkpe"], 1), fmt(g["root"], 1)))
  if a is not None and f is not None:
    L.append("| Δ（s1 − s0） | **%+0.3f** | %+0.3f | **%+0.3f** | %+0.3f | %+0.2f | %+0.2f | %+0.1f | %+0.1f |" % (
      a["completion"] - f["completion"], a["qc"][15] - f["qc"][15], a["qc"][20] - f["qc"][20],
      a["qc"][25] - f["qc"][25], a["ttfb_median"] - f["ttfb_median"], a["episode_s"] - f["episode_s"],
      a["mpkpe"] - f["mpkpe"], a["root"] - f["root"]))
  L += ["", "## 2. 训练窗与 held-out（各 5 种子，旁观）", "",
        "| 窗口 | 完成度 | QC@20 | MPKPE (cm) | root (cm) |", "| --- | --- | --- | --- | --- |"]
  for w in ("w000", "w100", "heldout"):
    for label, key in (("far", "far"), ("far_s1", ARM)):
      g = res["%s@%s" % (key, w)]["agg"]
      L.append("| %s %s | %s | %s | %s | %s |" % (w, label, fmt(g and g["completion"]), fmt(g and g["qc"][20]),
                                                fmt(g and g["mpkpe"], 1), fmt(g and g["root"], 1)))
  L += ["", "## 3. 逐种子 QC@20（w040，配对）", "",
        "| seed | far（seed 0） | far_s1（seed 1） | Δ |", "| --- | --- | --- | --- |"]
  fm = {s["seed"]: s for s in res["far@w040"]["seeds"]}
  for s in res["%s@w040" % ARM]["seeds"]:
    o = fm.get(s["seed"]); d = None if o is None else s["qc"][20] - o["qc"][20]
    L.append("| %d | %s | %s | %s |" % (s["seed"], fmt(o and o["qc"][20]), fmt(s["qc"][20]), fmt(d, 3)))
  if pdelta:
    L += ["", "配对差（far_s1 − far）：均值 **%+0.3f**，%d/%d 为正。" % (pdelta["mean"], pdelta["n_pos"], pdelta["n"])]
  if a is not None and a["n"] < 10:
    L += ["", "> 注意：w040 只有 %d 个种子（协议要求 10 个），本次判定不完整。" % a["n"]]
  L += ["", "## 4. 判定", "", "**(%s)** %s" % (tag[1], why), "",
        "判据（先注册，D53 决定 3）：先看训练窗自检（w000/w100 完成度 ≥ 0.95 且 w100 QC@20 ≥ 0.60）与主探针完成度 ≥ 0.90；"
        "不过 → (X)。过了按 |ΔQC@20| 判：≤ 0.10 → (A) 可复现；≤ 0.15 → (B) 基本可复现；> 0.15 → (C) 单 seed 结论不稳。"]
  (run / "lab38_quality.md").write_text("\n".join(L) + "\n", encoding="utf-8")
  print("\n".join(L))
  print("\n[lab38] 判定 %s：%s" % (tag, why))

  if args.figure:
    fig_path = run / "lab38_quality.png"
    try:
      make_figure(res, fig_path, args.title)
      print("[lab38] 图：%s" % fig_path)
    except Exception as e:
      print("[warn] 出图失败：%s" % e)
  return 0


def make_figure(res, out, title):
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  fig, axes = plt.subplots(1, 2, figsize=(15, 6))
  ax = axes[0]
  keys = ["far", ARM]
  labels = ["far\n(seed 0)", "far_s1\n(seed 1)"]
  comp = [res["%s@w040" % k]["agg"]["completion"] if res["%s@w040" % k]["agg"] else 0 for k in keys]
  qc20 = [res["%s@w040" % k]["agg"]["qc"][20] if res["%s@w040" % k]["agg"] else 0 for k in keys]
  x = np.arange(2)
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
  ax.set_title("same rollouts, two training seeds")
  ax.legend(loc="lower right", fontsize=9)

  ax = axes[1]
  maps = {k: {s["seed"]: s for s in res["%s@w040" % k]["seeds"]} for k in keys}
  seeds = sorted(set(maps["far"]))
  colors = {"far": "#d1495b", ARM: "#1b8a5a"}
  mk = {"far": "o-", ARM: "s-"}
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

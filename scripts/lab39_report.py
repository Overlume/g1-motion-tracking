#!/usr/bin/env python3
"""LAB39 判分：把 M4 的 motion_global_root_pos 权重 1.5 恢复到 far 数据（far15）。

读数：$RUN/eval/far15/<win>/seed*/{metrics.csv,summary.json}，对照
  - far   = runs/20261129-002-lab31-nearfar/eval/far（seed 0，3 段 / 2999 帧，root 权重 0.5）
  - far_s1= runs/20261202-003-lab38-far-s1/eval/far_s1（seed 1，同一 0.5 配方，作分布参照）
输出：
  - 完成度 / QC@15,20,25 / TTFB@20 / MPKPE / root / 末段存活（均值 + 逐种子配对）
  - 协议核验：env.yaml 顶层 seed == 0；terminations 与 far 逐行相同；rewards 子块里只有
    motion_global_root_pos 的 weight 由 0.5 变 1.5、其余子块逐行相同；motion_packed 三件 sha
    与 far 一致（单因素：只恢复奖励权重）
  - 预注册判据 (A)/(B)/(C)/(X)（D55）

判据（先注册）：
  门：w000 / w100 完成度 >= 0.95 且 w100 QC@20 >= 0.60；主探针完成度 >= 0.90；不过 -> (X)
  (A) QC@20 >= 0.62         跨过 far 两 seed 的逐种子上限 0.618
  (B) 0.52 <= QC@20 < 0.62  方向对但不够
  (C) QC@20 < 0.52          权重不是主因，文档只补记协议漂移

用法：
  environment/.venv/bin/python scripts/lab39_report.py --run runs/20261202-004-lab39-root-w15 --figure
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
FAR_S1_DIR = "runs/20261202-003-lab38-far-s1/eval/far_s1"
ARM = "far15"
WINS = ("w040", "w000", "w100", "heldout")
SANE_WINS = ("w000", "w100")
PRIMARY = 20
BUDGETS = (15, 20, 25)
PACKED_FILES = ("joint_pos.npy", "joint_vel.npy", "motion_ends.npy")
WEIGHT_KEY = "motion_global_root_pos"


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


def children(txt: str, key: str):
  """顶层块 key 的二空格子块：{name: 子块正文（不含 name: 行）}。"""
  lines = txt.splitlines()
  start = None
  for i, ln in enumerate(lines):
    if ln.strip() == key + ":" and not ln.startswith(" "):
      start = i; break
  if start is None:
    return {}
  out, cur, buf = {}, None, []
  for ln in lines[start + 1:]:
    if not ln.strip():
      continue
    ind = len(ln) - len(ln.lstrip())
    if ind <= 0:
      break
    if ind == 2 and ln.strip().endswith(":"):
      if cur is not None:
        out[cur] = chr(10).join(buf)
      cur, buf = ln.strip()[:-1], []
      continue
    if cur is not None and ind >= 4:
      buf.append(ln)
  if cur is not None:
    out[cur] = chr(10).join(buf)
  return out


def weight_of(sub: str):
  m = re.search(r"^\s*weight:\s*([0-9.]+)\s*$", sub, re.M)
  return float(m.group(1)) if m else None


def env_yaml(base: Path):
  pats = sorted(base.glob("logs/g1_tracking/*/params/env.yaml"))
  return pats[-1] if pats else None


def _norm(sub: str):
  return re.sub(r"(?m)^(\s*)weight:\s*[0-9.]+\s*$", r"\1weight: X", sub)


def check_protocol(run: Path, repo: Path):
  """核验「只把 root 权重 0.5 恢复成 1.5」。返回 (ok, [note...], detail)。"""
  notes, detail = [], {}
  p = env_yaml(run / "arms" / ARM)
  if p is None:
    return None, ["找不到 arms/%s/logs/g1_tracking/*/params/env.yaml" % ARM], detail
  txt = p.read_text(encoding="utf-8")
  ok = True
  m = re.search(r"^seed: (\d+)$", txt, re.M)
  seed_val = int(m.group(1)) if m else None
  detail["seed_yaml"] = seed_val
  seed_ok = seed_val == 0
  ok = ok and seed_ok
  notes.append("env.yaml seed=%s（应 0）%s" % (seed_val, "=True" if seed_ok else "=False"))

  far_p = env_yaml(repo / FAR_ARMS)
  if far_p is None:
    ok = False; notes.append("找不到 far 的 env.yaml，无法对比")
    return ok, notes, detail
  far_txt = far_p.read_text(encoding="utf-8")

  t_new, t_far = block(txt, "terminations"), block(far_txt, "terminations")
  term_ok = bool(t_new) and t_new == t_far
  ok = ok and term_ok
  notes.append("terminations 与 far 逐行相同=%s" % term_ok)

  rn, rf = children(txt, "rewards"), children(far_txt, "rewards")
  if not rn or not rf:
    ok = False; notes.append("rewards 块解析为空（检查 env.yaml 格式）")
  else:
    only = set(rn) == set(rf)
    diff = [k for k in rn if k in rf and _norm(rn[k]) != _norm(rf[k])]
    wn, wf = weight_of(rn.get(WEIGHT_KEY, "")), weight_of(rf.get(WEIGHT_KEY, ""))
    weight_ok = (wn == 1.5 and wf == 0.5)
    ok = ok and only and not diff and weight_ok
    notes.append("rewards 子块集合相同=%s" % only)
    notes.append("rewards 逐行相同（权重归一后）=%s%s" % (not diff, "" if not diff else "（差异 %s）" % ",".join(sorted(diff))))
    notes.append("%s.weight：本臂 %s / far %s（应 1.5 / 0.5）%s" % (WEIGHT_KEY, wn, wf, "=True" if weight_ok else "=False"))
    detail["weight_new"], detail["weight_far"] = wn, wf
    detail["reward_child_diff"] = sorted(diff)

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
  ap.add_argument("--title", default="LAB39 far + root weight 1.5 (M4 value) vs far seed 0")
  args = ap.parse_args()
  run = Path(args.run).resolve()
  repo = Path(__file__).resolve().parent.parent

  res = {}
  arms = ((ARM, run / "eval" / ARM), ("far", repo / FAR_DIR), ("far_s1", repo / FAR_S1_DIR))
  for name, base in arms:
    for w in WINS:
      seeds, agg = arm_stats(base / w)
      res["%s@%s" % (name, w)] = {"seeds": seeds, "agg": agg}
      if agg is None and name == ARM:
        print("[warn] %s@%s 没有 rollout" % (name, w))
  a = res["%s@w040" % ARM]["agg"]
  f = res["far@w040"]["agg"]
  f1 = res["far_s1@w040"]["agg"]
  sane = [res["%s@%s" % (ARM, w)]["agg"] for w in SANE_WINS]
  sane_ok = all(s is not None for s in sane)
  cfg_ok, cfg_notes, cfg_detail = check_protocol(run, repo)
  print("[lab39] 协议核验：%s" % ("PASS" if cfg_ok else ("FAIL" if cfg_ok is False else "未知")))
  for n in cfg_notes:
    print("  - " + n)

  delta = None
  delta1 = None
  if a is not None and f is not None:
    delta = a["qc"][PRIMARY] - f["qc"][PRIMARY]
  if a is not None and f1 is not None:
    delta1 = a["qc"][PRIMARY] - f1["qc"][PRIMARY]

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
      tag, why = "(X)", "主探针完成度 %.3f < 0.90：先查协议（权重 / 数据 / 种子）" % a["completion"]
    elif a["qc"][PRIMARY] >= 0.62:
      tag, why = "(A)", "完成度 %.3f、QC@20 %.3f 跨过 far 逐种子上限 0.618：恢复 1.5 后精度确实更好" % (a["completion"], a["qc"][PRIMARY])
    elif a["qc"][PRIMARY] >= 0.52:
      tag, why = "(B)", "完成度 %.3f、QC@20 %.3f：方向对但没到上限，权重只是部分原因" % (a["completion"], a["qc"][PRIMARY])
    else:
      tag, why = "(C)", "完成度 %.3f、QC@20 %.3f 与 far 同量级：0.5/1.5 不是精度主因，文档补记协议漂移" % (a["completion"], a["qc"][PRIMARY])

  pdelta = None
  if a is not None and f is not None:
    m, npos, n = paired(res["%s@w040" % ARM]["seeds"], res["far@w040"]["seeds"])
    pdelta = None if m is None else {"mean": round(m, 4), "n_pos": npos, "n": n}

  obj = {"arm": ARM, "windows": WINS, "primary_cm": PRIMARY, "budgets_cm": list(BUDGETS),
         "protocol_ok": cfg_ok, "protocol_notes": cfg_notes, "protocol_detail": cfg_detail,
         "verdict_tag": tag, "verdict_reason": why,
         "qc20_delta_vs_far_s0": None if delta is None else round(delta, 4),
         "qc20_delta_vs_far_s1": None if delta1 is None else round(delta1, 4),
         "paired_qc_delta": pdelta,
         "results": {k: {"agg": v["agg"], "seeds": v["seeds"]} for k, v in res.items()}}
  (run / "lab39_quality.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

  L = ["# LAB39 协议回归：motion_global_root_pos 权重 0.5 → 1.5（%s）" % run.name, "",
       "协议：数据（fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s，3 段 / 2999 帧）/ 3000 iter / 4096 envs / "
       "seed 0 / 热启动 / 终止项 / 25 次评估全同 LAB31 far；本格唯一改动 = `%s.weight` 0.5 → **1.5**（M4 的值）。" % WEIGHT_KEY, "",
       "协议核验：%s —— %s" % ("PASS" if cfg_ok else ("FAIL" if cfg_ok is False else "未知"), "；".join(cfg_notes)), "",
       "## 1. 主探针 w040（10 种子，配对）", "",
       "| 臂 | 完成度 | QC@15 | **QC@20** | QC@25 | TTFB@20 中位 (s) | 末段存活 (s) | MPKPE (cm) | root (cm) |",
       "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
  for label, key in (("far（seed 0，root 0.5）", "far"), ("far_s1（seed 1，root 0.5）", "far_s1"), ("far15（seed 0，root 1.5）", ARM)):
    g = res["%s@w040" % key]["agg"]
    if g is None:
      L.append("| %s | - | - | - | - | - | - | - | - |" % label); continue
    L.append("| %s | %s | %s | **%s** | %s | %s | %s | %s | %s |" % (
      label, fmt(g["completion"]), fmt(g["qc"][15]), fmt(g["qc"][20]), fmt(g["qc"][25]),
      fmt(g["ttfb_median"], 2), fmt(g["episode_s"], 2), fmt(g["mpkpe"], 1), fmt(g["root"], 1)))
  if a is not None and f is not None:
    L.append("| Δ（far15 − far s0） | **%+0.3f** | %+0.3f | **%+0.3f** | %+0.3f | %+0.2f | %+0.2f | %+0.1f | %+0.1f |" % (
      a["completion"] - f["completion"], a["qc"][15] - f["qc"][15], a["qc"][20] - f["qc"][20],
      a["qc"][25] - f["qc"][25], a["ttfb_median"] - f["ttfb_median"], a["episode_s"] - f["episode_s"],
      a["mpkpe"] - f["mpkpe"], a["root"] - f["root"]))
  if a is not None and f1 is not None:
    L.append("| Δ（far15 − far s1） | %+0.3f | %+0.3f | %+0.3f | %+0.3f | %+0.2f | %+0.2f | %+0.1f | %+0.1f |" % (
      a["completion"] - f1["completion"], a["qc"][15] - f1["qc"][15], a["qc"][20] - f1["qc"][20],
      a["qc"][25] - f1["qc"][25], a["ttfb_median"] - f1["ttfb_median"], a["episode_s"] - f1["episode_s"],
      a["mpkpe"] - f1["mpkpe"], a["root"] - f1["root"]))
  L += ["", "## 2. 训练窗与 held-out（各 5 种子，旁观）", "",
        "| 窗口 | 完成度 | QC@20 | MPKPE (cm) | root (cm) |", "| --- | --- | --- | --- | --- |"]
  for w in ("w000", "w100", "heldout"):
    for label, key in (("far", "far"), ("far_s1", "far_s1"), ("far15", ARM)):
      g = res["%s@%s" % (key, w)]["agg"]
      L.append("| %s %s | %s | %s | %s | %s |" % (w, label, fmt(g and g["completion"]), fmt(g and g["qc"][20]),
                                                fmt(g and g["mpkpe"], 1), fmt(g and g["root"], 1)))
  L += ["", "## 3. 逐种子 QC@20（w040，配对）", "",
        "| seed | far s0 | far s1 | far15 | Δ vs s0 |", "| --- | --- | --- | --- | --- |"]
  fm = {s["seed"]: s for s in res["far@w040"]["seeds"]}
  f1m = {s["seed"]: s for s in res["far_s1@w040"]["seeds"]}
  for s in res["%s@w040" % ARM]["seeds"]:
    o = fm.get(s["seed"]); d = None if o is None else s["qc"][20] - o["qc"][20]
    L.append("| %d | %s | %s | %s | %s |" % (s["seed"], fmt(o and o["qc"][20]),
                                            fmt(f1m.get(s["seed"]) and f1m[s["seed"]]["qc"][20]),
                                            fmt(s["qc"][20]), fmt(d, 3)))
  if pdelta:
    L += ["", "配对差（far15 − far s0）：均值 **%+0.3f**，%d/%d 为正。" % (pdelta["mean"], pdelta["n_pos"], pdelta["n"])]
  L += ["", "## 4. 判定", "", "**(%s)** %s" % (tag[1], why), "",
        "判据（先注册，D55）：门 = 训练窗自检（w000/w100 完成度 ≥ 0.95 且 w100 QC@20 ≥ 0.60）+ 主探针完成度 ≥ 0.90，"
        "不过 → (X)。过门后：QC@20 ≥ 0.62 → (A)；0.52–0.62 → (B)；< 0.52 → (C)。"]
  (run / "lab39_quality.md").write_text("\n".join(L) + "\n", encoding="utf-8")
  print("\n".join(L))
  print("\n[lab39] 判定 %s：%s" % (tag, why))

  if args.figure:
    fig_path = run / "lab39_quality.png"
    try:
      make_figure(res, fig_path, args.title)
      print("[lab39] 图：%s" % fig_path)
    except Exception as e:
      print("[warn] 出图失败：%s" % e)
  return 0


def make_figure(res, out, title):
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  fig, axes = plt.subplots(1, 2, figsize=(16, 6))
  ax = axes[0]
  keys = ["far", "far_s1", ARM]
  labels = ["far\n(seed 0, 0.5)", "far_s1\n(seed 1, 0.5)", "far15\n(seed 0, 1.5)"]
  comp = [res["%s@w040" % k]["agg"]["completion"] if res["%s@w040" % k]["agg"] else 0 for k in keys]
  qc20 = [res["%s@w040" % k]["agg"]["qc"][20] if res["%s@w040" % k]["agg"] else 0 for k in keys]
  x = np.arange(3)
  ax.bar(x - 0.2, comp, 0.4, color="#b0b0b0", label="track completion (z-only termination)")
  ax.bar(x + 0.2, qc20, 0.4, color="#2f7ec4", label="QC@20 (mpkpe & root both <= 20 cm)")
  for i, (c, q) in enumerate(zip(comp, qc20)):
    ax.text(i - 0.2, c + 0.01, "%.3f" % c, ha="center", fontsize=10)
    ax.text(i + 0.2, q + 0.01, "%.3f" % q, ha="center", fontsize=10)
  ax.axhline(0.90, ls="--", lw=1, color="#666")
  ax.axhline(0.62, ls="--", lw=1, color="#2f7ec4")
  ax.axhline(0.52, ls=":", lw=1, color="#2f7ec4")
  ax.set_xticks(x, labels)
  ax.set_ylim(0, 1.1)
  ax.set_ylabel("fraction of the 20 s clip")
  ax.set_title("same rollouts, root weight 0.5 vs 1.5")
  ax.legend(loc="lower right", fontsize=9)

  ax = axes[1]
  maps = {k: {s["seed"]: s for s in res["%s@w040" % k]["seeds"]} for k in keys}
  seeds = sorted(set(maps["far"]) | set(maps[ARM]))
  colors = {"far": "#d1495b", "far_s1": "#9a9a9a", ARM: "#1b8a5a"}
  mk = {"far": "o-", "far_s1": "^-", ARM: "s-"}
  names = {"far": "far s0 (0.5)", "far_s1": "far s1 (0.5)", ARM: "far15 (1.5)"}
  for k in keys:
    ax.plot(seeds, [maps[k].get(s, {}).get("qc", {}).get(20, np.nan) for s in seeds], mk[k], color=colors[k], label=names[k])
  ax.axhline(0.62, ls="--", color="#2f7ec4")
  ax.axhline(0.52, ls=":", color="#2f7ec4")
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

#!/usr/bin/env python3
"""LAB34 离线「虚拟预算终止」屏：用 far 干净 rollout 预测不同 (阈值, 窗口) 会砍掉多长的 episode。

用途：LAB34 判 (X) 后，先零成本估算「按 (X) 字面改 1.0 s 或 30 cm」是否可能有效，再决定下一枪。
方法：对 LAB31 far 的 eval rollout（w000 / w100 / w040 × 种子 101–105）做滑动起点扫描：
  对每个起点 s，扫到第一次「连续 win 步越界」（前 grace=25 步豁免）为止，记为该起点下的 episode 长度；
  未触发则记为扫描到 clip 末尾。只有 far（基线）rollout，所以是「终止项碰到基线时的砍伐率」上界估计。
"""
import csv
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent.parent / "runs" / "20261129-002-lab31-nearfar" / "eval" / "far"
WINS = ["w000", "w100", "w040"]
SEEDS = range(101, 106)
GRACE = 25


def load(win, seed):
  path = BASE / win / ("seed%d" % seed) / "metrics.csv"
  rows = list(csv.DictReader(open(path)))
  return (np.array([float(r["mpkpe_cm"]) for r in rows]),
          np.array([float(r["root_err_cm"]) for r in rows]))


def first_fire(mpkpe, root, th, win, start):
  bad = (mpkpe > th) | (root > th)
  run = 0
  for i in range(start, len(mpkpe)):
    if i - start < GRACE:
      run = 0
      continue
    run = run + 1 if bad[i] else 0
    if run >= win:
      return (i - start + 1) * 0.02
  return (len(mpkpe) - start) * 0.02


def screen(th, win, data):
  out = {}
  for w in WINS:
    times = [first_fire(m, r, th, win, s)
             for m, r in data[w] for s in range(0, len(m) - 60, 20)]
    t = np.array(times)
    out[w] = (float(np.median(t)), float(np.mean(t >= 10.0)))
  return out


def main() -> int:
  data = {w: [load(w, s) for s in SEEDS] for w in WINS}
  print("虚拟预算终止屏：far（基线）rollout 上「连续 win 步越界」第一次触发的时刻")
  print("列 = 该窗口下 episode 被砍到的中位长度 / 起点中能活过 10 s 的比例")
  print()
  head = "%-14s" % "setting" + "".join("%-24s" % w for w in WINS)
  print(head)
  print("%-14s" % "" + "".join("%-24s" % "median / >=10 s" for _ in WINS))
  for th in (20, 25, 30, 35, 40):
    for win in (25, 50):
      o = screen(th, win, data)
      cells = ["%.1f s / %2.0f%%" % (o[w][0], 100 * o[w][1]) for w in WINS]
      print("%-14s" % ("th=%d win=%d" % (th, win)) + "".join("%-24s" % c for c in cells))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
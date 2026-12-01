#!/usr/bin/env python3
"""LAB35：把评估主尺写进奖励 —— r = -mpkpe_cm / 20（L1，权重 1.0）。

背景（LAB33 / LAB34，D49 / D50）：
  - 完成度 0.999 的三段臂 QC@20 只有 0.589 / 0.491；
  - 把同一把尺做成训练期硬终止（LAB34）→ 快片段 episode 被砍到 1–2 s，
    策略只学会「不会被砍的那一段」，判定 (X)，硬终止线关门。
  - 剩下的方向是奖励：不改终止、不改数据，只把 MPKPE（cm）线性写进奖励。

设计要点（写进讲义，跑的时候不许改）：
  - 奖励项名 motion_mpkpe_l1，weight = +1.0，func = -(mpkpe_cm / 20)
      mpkpe  0 cm -> 0.0
      mpkpe 10 cm -> -0.5
      mpkpe 20 cm -> -1.0   （= far 基线 w040 的 20.9 cm 约 -1.05）
    → 与现有运动项（0–1 量级、正权重）同量级；权重 1.0 是 D50 预注册值，不许调。
  - mpkpe 的算法与评估完全一致：mjlab tasks/tracking/mdp/metrics.py 的 compute_mpkpe
    （14 个 body 世界坐标平均位置误差，含全局漂移）；评估侧 scripts/eval_tracking.py 用的也是它。
  - 不新增终止项、不动 commands / observations / events：与 LAB31 far 的 env.yaml
    只允许差 rewards.motion_mpkpe_l1 这一段。
"""
from __future__ import annotations

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.tracking.mdp.metrics import compute_mpkpe

DEFAULTS = dict(weight=1.0, scale_cm=20.0)


def mpkpe_l1(env, command_name: str = "motion", scale_cm: float = 20.0):
  """per-env：-(mpkpe_cm / scale_cm)。返回 [num_envs]。"""
  cmd = env.command_manager.get_term(command_name)
  mpkpe_cm = compute_mpkpe(cmd) * 100.0
  return -(mpkpe_cm / float(scale_cm))


def add_mpkpe_reward(cfg, name: str = "motion_mpkpe_l1", weight=None, scale_cm=None) -> str:
  """把 mpkpe_l1 挂到 env cfg 的 rewards 上，返回奖励项名。"""
  w = DEFAULTS["weight"] if weight is None else float(weight)
  s = DEFAULTS["scale_cm"] if scale_cm is None else float(scale_cm)
  cfg.rewards[name] = RewardTermCfg(
    func=mpkpe_l1,
    weight=w,
    params={"command_name": "motion", "scale_cm": s},
  )
  print(
    "[lab35] 新增奖励项 %s：r = -mpkpe_cm / %.1f，权重 %.2f（0 cm -> 0，%.0f cm -> %+.2f，%.0f cm -> %+.2f）"
    % (name, s, w, s / 2.0, -w * 0.5, s, -w)
  )
  return name

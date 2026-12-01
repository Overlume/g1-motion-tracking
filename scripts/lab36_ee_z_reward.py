#!/usr/bin/env python3
"""LAB36：把终止项写成奖励 —— 逐末端 z 误差的最大值。

背景（LAB35 / D51）：
  只把「14 body 平均 MPKPE」写进奖励（LAB35）能抬精度：w040 首段 QC@20 0.492 → 0.687，
  但平均项允许误差摊到单个肢体 —— 右腕 z 误差顶到 0.243–0.260 m（阈值 0.25），
  每条 rollout 在 4.7–5.4 s 被 ee_body_pos 终止，完成度 0.999 → 0.263。
  终止项看的是「4 个末端里最大的 z 误差」，奖励看的却是「14 body 平均」：mean vs max 错配。

本模块补上这一项：r = -max_{4 ee}(|z_err|) / 0.25，weight 1.0。
  - z_err 的算法与 ee_body_pos **完全相同**（terminations.bad_motion_body_pos_z_only）：
      z_err = |command.body_pos_relative_w[:, idx, -1] - command.robot_body_pos_w[:, idx, -1]|
    四个末端 = 左右踝 + 左右腕（与 config/g1/env_cfgs.py 里 ee_body_pos 的 body_names 一致）。
  - 0 m -> 0、0.125 m -> -0.5、0.25 m -> -1.0；与 LAB35 的 mpkpe_l1 同量级。
  - 不新增终止项、不改 commands / observations / events。
"""
from __future__ import annotations

import torch

from mjlab.managers.reward_manager import RewardTermCfg

EE_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")
DEFAULTS = dict(weight=1.0, scale_m=0.25)


def ee_z_max_l1(env, command_name: str = "motion", scale_m: float = 0.25):
  """per-env：-max_{4 ee}(|z_err|) / scale_m。返回 [num_envs]。"""
  cmd = env.command_manager.get_term(command_name)
  names = list(cmd.cfg.body_names)
  idx = [names.index(b) for b in EE_BODIES]
  err = (
    cmd.body_pos_relative_w[:, idx, -1] - cmd.robot_body_pos_w[:, idx, -1]
  ).abs()
  return -(err.max(dim=1).values / float(scale_m))


def add_ee_z_reward(cfg, name: str = "motion_ee_z_l1", weight=None, scale_m=None) -> str:
  """把 ee_z_max_l1 挂到 env cfg 的 rewards 上，返回奖励项名。"""
  w = DEFAULTS["weight"] if weight is None else float(weight)
  s = DEFAULTS["scale_m"] if scale_m is None else float(scale_m)
  cfg.rewards[name] = RewardTermCfg(
    func=ee_z_max_l1,
    weight=w,
    params={"command_name": "motion", "scale_m": s},
  )
  print(
    "[lab36] 新增奖励项 %s：r = -max_{4 ee}(|z_err|) / %.3f m，权重 %.2f（0 m -> 0，%.3f m -> %+.2f，%.2f m -> %+.2f）"
    % (name, s, w, s / 2, -w * 0.5, s, -w)
  )
  return name

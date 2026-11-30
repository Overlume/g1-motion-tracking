#!/usr/bin/env python3
"""LAB34：训练期「误差预算」终止项（mpkpe / root 水平误差连续越界）。

与评估口径对齐（scripts/eval_tracking.py / scripts/lab33_quality.py）：
  mpkpe_cm   = compute_mpkpe(command) * 100              ← 14 个 body 世界坐标平均位置误差（含漂移）
  root_err_cm= |ref pelvis xy - robot pelvis xy| * 100    ← 水平漂移（不含 z）
两者任一 > 20 cm 即算「越界一步」；连续 25 步（0.5 s @ 50 Hz）越界 → 终止。

设计要点（写进讲义，别在跑的时候改）：
  - 启动豁免 grace_s：RSI 把机器人随机放到参考附近（x/y ±5 cm、关节 ±0.1 rad、速度噪声），
    前 0.5 s 的误差不代表策略行为；豁免期内既不计数也不触发。
  - 计数是 per-env 连续值，任一「在界内」的步清零；reset(env_ids) 时清零。
  - 该 term 是 terminated（time_out=False），不是 truncation → RSL-RL 不做 bootstrap。
"""
from __future__ import annotations

import torch

from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.tracking.mdp.metrics import compute_mpkpe

DEFAULTS = dict(mpkpe_th_cm=20.0, root_th_cm=20.0, window_s=0.5, grace_s=0.5)


class SustainedErrorBudget:
  """连续 window_s 秒「mpkpe 或 root 水平误差 > 阈值」→ 终止。"""

  def __init__(self, cfg, env):
    p = cfg.params
    self.command_name = str(p.get("command_name", "motion"))
    self.mpkpe_th_cm = float(p["mpkpe_th_cm"])
    self.root_th_cm = float(p["root_th_cm"])
    self.window_s = float(p["window_s"])
    self.grace_s = float(p["grace_s"])
    self.dt = float(env.step_dt)
    self.window_steps = max(1, int(round(self.window_s / self.dt)))
    self.grace_steps = max(0, int(round(self.grace_s / self.dt)))
    cmd = env.command_manager.get_term(self.command_name)
    self.pelvis = list(cmd.cfg.body_names).index("pelvis")
    self._cnt = torch.zeros(env.num_envs, dtype=torch.int64, device=env.device)

  # 供 smoke / 诊断读取
  @property
  def device(self):
    return self._cnt.device

  def reset(self, env_ids=None):
    self._cnt[env_ids] = 0

  def errors_cm(self, env):
    cmd = env.command_manager.get_term(self.command_name)
    mpkpe = compute_mpkpe(cmd) * 100.0
    root = torch.linalg.norm(
      cmd.body_pos_w[:, self.pelvis, :2] - cmd.robot_body_pos_w[:, self.pelvis, :2], dim=1
    ) * 100.0
    return mpkpe, root

  def __call__(self, env, **params) -> torch.Tensor:
    del params
    mpkpe, root = self.errors_cm(env)
    bad = (mpkpe > self.mpkpe_th_cm) | (root > self.root_th_cm)
    eligible = env.episode_length_buf > self.grace_steps
    self._cnt = torch.where(bad & eligible, self._cnt + 1, torch.zeros_like(self._cnt))
    return self._cnt >= self.window_steps


def add_error_budget_term(cfg, name="error_budget", **kwargs) -> str:
  """把 SustainedErrorBudget 挂到 env cfg 的 terminations 上，返回 term 名。"""
  params = dict(DEFAULTS)
  params.update({k: float(v) for k, v in kwargs.items() if v is not None})
  params["command_name"] = "motion"
  cfg.terminations[name] = TerminationTermCfg(
    func=SustainedErrorBudget, time_out=False, params=params
  )
  print("[lab34] 新增终止项 %s：mpkpe > %.0f cm 或 root_xy > %.0f cm 连续 %.2f s（%d 步）→ 终止；启动豁免 %.2f s"
        % (name, params["mpkpe_th_cm"], params["root_th_cm"], params["window_s"],
           max(1, int(round(params["window_s"] / 0.02))), params["grace_s"]))
  return name

#!/usr/bin/env python3
"""LAB36 诊断：ee_body_pos 的 |z| 越界是「持续漂移」还是「短暂尖峰」？

把 ee_body_pos 的阈值临时放大到 100 m（等于关掉这一项终止），跑 max-steps 步，逐步记录
四个末端 |z 误差| 的最大值。只读，不写文件。

用法：
  MUJOCO_GL=egl environment/.venv/bin/python scripts/lab36_diag_zspike.py \
      --checkpoint-file runs/.../model_52998.pt \
      --motion-file data/processed/dance1_040s_20s_gfix.npz --seed 101 --max-steps 400
"""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.torch import configure_torch_backends

TASK = "Mjlab-Tracking-Flat-Unitree-G1"
EE = ("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint-file", required=True)
  ap.add_argument("--motion-file", required=True)
  ap.add_argument("--seed", type=int, default=101)
  ap.add_argument("--max-steps", type=int, default=400)
  ap.add_argument("--tag", default="")
  args = ap.parse_args()

  configure_torch_backends()
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.commands["motion"].motion_file = args.motion_file
  cfg.scene.num_envs = 1
  cfg.seed = args.seed
  for _name in ("base_com", "encoder_bias", "foot_friction"):
    cfg.events.pop(_name, None)
  cfg.terminations["ee_body_pos"].params["threshold"] = 100.0

  base = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device=device)
  runner.load(str(Path(args.checkpoint_file).resolve()), load_cfg={"actor": True},
              strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  term = base.command_manager.get_term("motion")
  body_names = list(term.cfg.body_names)
  idx = [body_names.index(b) for b in EE]

  obs = env.get_observations()
  mx = np.zeros(args.max_steps, dtype=np.float32)
  which = np.zeros(args.max_steps, dtype=np.int32)
  done_step = None
  with torch.no_grad():
    for step in range(args.max_steps):
      obs, rew, dones, _ = env.step(policy(obs))
      err = (term.body_pos_relative_w[0, idx, -1] - term.robot_body_pos_w[0, idx, -1]).abs()
      e = [float(v) for v in err]
      mx[step] = max(e)
      which[step] = int(np.argmax(e))
      if bool(dones[0].item()):
        done_step = step
        break
  n = step + 1
  mx, which = mx[:n], which[:n]
  t = (np.arange(n) + 1) * 0.02
  first20 = int(np.argmax(mx > 0.20)) if (mx > 0.20).any() else -1
  first25 = int(np.argmax(mx > 0.25)) if (mx > 0.25).any() else -1
  tag = ("[%s]" % args.tag) if args.tag else ""
  print("%s seed %d: %d 步（%.2f s）%s" % (tag, args.seed, n, n * 0.02,
        "，其他终止于 step %d" % done_step if done_step is not None else ""))
  print("  首次 >0.20: %s；首次 >0.25: %s；>0.25 步数 %d/%d（%.1f%%）" % (
        ("step %d t=%.2fs" % (first20, t[first20])) if first20 >= 0 else "无",
        ("step %d t=%.2fs" % (first25, t[first25])) if first25 >= 0 else "无",
        int((mx > 0.25).sum()), n, 100.0 * (mx > 0.25).mean()))
  print("  全程 max|z| = %.3f m（%s，t=%.2fs）；均值 %.3f m" % (
        float(mx.max()), EE[int(which[int(mx.argmax())])].replace("_link", ""), t[int(mx.argmax())], float(mx.mean())))
  # 每 0.5 s 采样
  samp = []
  for k in range(0, n, 25):
    j = min(k + 24, n - 1)
    samp.append("t=%.1f:%+.2f(%s)" % (t[j], mx[j], EE[int(which[j])].replace("_link", "")))
  print("  0.5 s 采样: " + "  ".join(samp))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

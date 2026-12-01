#!/usr/bin/env python3
"""LAB35 诊断：训练期 ee_body_pos 终止到底被哪个肢体触发（只读，1 次 rollout，<1 min）。

ee_body_pos = 四个末端（左右踝、左右腕）的 z 误差 > 0.25 m（相对参考）。本脚本加载一个 ckpt，
在给定窗口上跑，逐步打印这四个 z 误差，并在终止那一步报告越界的肢体与时间。

用法：
  MUJOCO_GL=egl environment/.venv/bin/python scripts/lab35_diag_ee.py \
      --checkpoint-file runs/.../model_52998.pt \
      --motion-file data/processed/dance1_040s_20s_gfix.npz --seed 101 --max-steps 400
"""
import argparse
from dataclasses import asdict
from pathlib import Path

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

  base = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  tm = base.termination_manager
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device=device)
  runner.load(str(Path(args.checkpoint_file).resolve()), load_cfg={"actor": True},
              strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  term = base.command_manager.get_term("motion")
  body_names = list(term.cfg.body_names)
  idx = [body_names.index(b) for b in EE]
  print("body order:", body_names)
  print("ee:", EE)

  obs = env.get_observations()
  worst = (0.0, None, None)
  with torch.no_grad():
    for step in range(args.max_steps):
      obs, _, dones, _ = env.step(policy(obs))
      err = (term.body_pos_relative_w[0, idx, -1] - term.robot_body_pos_w[0, idx, -1]).abs()
      e = [float(v) for v in err]
      if max(e) > worst[0]:
        worst = (max(e), step, e.index(max(e)))
      if step % 25 == 0 or max(e) > 0.20:
        print("step %4d t=%.2fs  " % (step, (step + 1) * 0.02)
              + "  ".join("%s %+.3f" % (n.replace("_link", ""), v) for n, v in zip(EE, e)))
      if bool(dones[0].item()):
        fired = [n for n in tm.active_terms if bool(tm.get_term(n)[0].item())]
        print("[done] step %d t=%.2fs terms=%s" % (step, (step + 1) * 0.02, fired))
        break
  print("[worst] |z err| %.3f m at step %s (%s)" % (worst[0], worst[1], EE[worst[2]] if worst[2] is not None else "-"))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

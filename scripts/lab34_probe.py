#!/usr/bin/env python3
"""LAB34 冒烟探针：量 reset 后前 1 s 的 mpkpe / root_xy，给「启动豁免」定长度。

不训练、不做评估，只建 128 个并行环境、零动作走 30 步，打印逐步的
  mean / p90 / max 误差与「>20 cm 的 env 占比」。
用途：
  1) 证明 reset 噪声不会在 0.5 s 内触发预算终止（否则要先加豁免）；
  2) 讲义里写死 grace 步数时给出证据。

用法（项目根目录）：
  MUJOCO_GL=egl environment/.venv/bin/python scripts/lab34_probe.py --clips A.npz,B.npz,C.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab27_multiclip_train as m27  # noqa: E402  （复用 pack / 常量）

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402

TASK = "Mjlab-Tracking-Flat-Unitree-G1"


def pct(x, q):
  return float(np.percentile(x, q))


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--clips", default=m27.DEFAULT_CLIPS, help="逗号分隔的 npz 片段（与 LAB34 臂一致）")
  ap.add_argument("--packed", default="scratch/lab34-probe-packed")
  ap.add_argument("--envs", type=int, default=128)
  ap.add_argument("--steps", type=int, default=30)
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()

  configure_torch_backends()
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  clips = [str(Path(c.strip()).resolve()) for c in args.clips.split(",") if c.strip()]
  packed = m27.pack(clips, Path(args.packed).resolve())
  print("[probe] packed ends=%s（%d 段）" % (packed, len(clips)))

  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = args.envs
  cfg.seed = args.seed
  cfg.commands["motion"].motion_file = str(Path(args.packed).resolve())
  base = ManagerBasedRlEnv(cfg=cfg, device=device)
  cmd = base.command_manager.get_term("motion")
  i_pelvis = list(cmd.cfg.body_names).index("pelvis")
  act = torch.zeros(base.num_envs, base.action_manager.total_action_dim, device=base.device)

  print("[probe] step_dt=%.3f s，零动作 %d 步" % (base.step_dt, args.steps))
  print("%4s %8s %8s %8s %6s | %8s %8s %8s %6s" % ("step", "m_mean", "m_p90", "m_max", ">20%",
                                                   "r_mean", "r_p90", "r_max", ">20%"))
  rows = []
  obs = base.reset()[0]
  for step in range(args.steps):
    obs, _, _, _, _ = base.step(act)
    mpkpe = (cmd.body_pos_w - cmd.robot_body_pos_w).norm(dim=-1).mean(dim=-1) * 100.0
    root = (cmd.body_pos_w[:, i_pelvis, :2] - cmd.robot_body_pos_w[:, i_pelvis, :2]).norm(dim=1) * 100.0
    m = mpkpe.detach().cpu().numpy()
    r = root.detach().cpu().numpy()
    rows.append((m.mean(), r.mean()))
    print("%4d %8.2f %8.2f %8.2f %5.1f%% | %8.2f %8.2f %8.2f %5.1f%%"
          % (step + 1, m.mean(), pct(m, 90), m.max(), 100.0 * (m > 20).mean(),
             r.mean(), pct(r, 90), r.max(), 100.0 * (r > 20).mean()))
  arr = np.array(rows)
  print("[probe] 全 %d 步均值：mpkpe %.2f cm、root %.2f cm" % (args.steps, arr[:, 0].mean(), arr[:, 1].mean()))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

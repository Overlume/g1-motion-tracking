#!/usr/bin/env python3
"""LAB35：奖励侧精度 —— 在 LAB31 far 上加一项 r = -mpkpe_cm/20（权重 1.0）。

与 LAB31 far / LAB34 budget 的唯一区别 = 多一个奖励项；数据、迭代数、种子、热启动、
终止项、评估协议全部相同。

用法（项目根目录）：
  # 冒烟（3 iter / 64 envs，验证奖励项能挂上、shape 对、日志里有 MPKPE 项）
  environment/.venv/bin/python scripts/lab35_reward_train.py --run-root scratch/lab35-smoke --mode smoke \
      --clips data/processed/fight1_s3_000s_20s.npz,data/processed/dance1_000s_20s_gfix.npz,data/processed/dance1_100s_20s_gfix.npz

  # 正式（3000 iter / 4096 envs；中断后重跑同一条 = 续训）
  environment/.venv/bin/python scripts/lab35_reward_train.py --run-root runs/YYYYMMDD-NNN-lab35-reward \
      --mode full --resume --clips data/processed/fight1_s3_000s_20s.npz,data/processed/dance1_000s_20s_gfix.npz,data/processed/dance1_100s_20s_gfix.npz
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab27_multiclip_train as m27  # noqa: E402  （复用 pack / 常量，保证与 LAB31/32/34 同一数据管线）
from lab35_mpkpe_reward import add_mpkpe_reward  # noqa: E402

from mjlab.tasks.registry import load_env_cfg, load_rl_cfg  # noqa: E402
from mjlab.scripts.train import TrainConfig, launch_training  # noqa: E402

TASK = "Mjlab-Tracking-Flat-Unitree-G1"


def main() -> int:
  p = argparse.ArgumentParser(description="LAB35: 奖励侧 MPKPE L1")
  p.add_argument("--run-root", required=True)
  p.add_argument("--mode", choices=["smoke", "full"], default="full")
  p.add_argument("--warm-start", default="scratch/model_49999.pt")
  p.add_argument("--clips", default=m27.DEFAULT_CLIPS)
  p.add_argument("--packed", default="")
  p.add_argument("--iters", type=int, default=None)
  p.add_argument("--envs", type=int, default=None)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--run-name", default="lab35-reward")
  p.add_argument("--resume", action="store_true")
  p.add_argument("--reward-name", default="motion_mpkpe_l1")
  p.add_argument("--reward-weight", type=float, default=1.0)
  p.add_argument("--scale-cm", type=float, default=20.0)
  p.add_argument("--no-reward", action="store_true", help="冒烟对照用：不挂奖励项（复现 far 行为）")
  args = p.parse_args()

  smoke = args.mode == "smoke"
  iters = args.iters if args.iters is not None else (3 if smoke else 3000)
  envs = args.envs if args.envs is not None else (64 if smoke else 4096)
  run_root = Path(args.run_root).resolve()
  log_root = run_root / "logs"
  pretrained = log_root / m27.EXPERIMENT / "pretrained"
  pretrained.mkdir(parents=True, exist_ok=True)

  start = Path(args.warm_start).resolve()
  if args.resume and not smoke:
    last = m27.latest_ckpt(run_root)
    if last is not None:
      n = m27.iter_of(last)
      if n >= m27.TARGET_ITER:
        print("[lab35] 已有 %s（iter %d ≥ %d），无需再训" % (last.name, n, m27.TARGET_ITER))
        return 0
      iters = m27.TARGET_ITER - n + 1
      start = last
      print("[lab35] 续训：从 %s（iter %d）再训 %d 个 iter" % (last, n, iters))
  if not start.exists():
    raise SystemExit("[ERR] 热启动权重不存在：%s" % start)

  if args.packed:
    motion_src = Path(args.packed).resolve()
    if not motion_src.is_dir():
      raise SystemExit("[ERR] --packed 不是目录：%s" % motion_src)
    print("[lab35] 用已有 packed 目录：%s" % motion_src)
  else:
    clips = [str(Path(c.strip()).resolve()) for c in args.clips.split(",") if c.strip()]
    if len(clips) < 2:
      raise SystemExit("[ERR] --clips 至少要 2 段，当前：%s" % clips)
    for c in clips:
      if not Path(c).exists():
        raise SystemExit("[ERR] 片段不存在：%s" % c)
    motion_src = run_root / "motion_packed"
    ends = m27.pack(clips, motion_src)
    print("[lab35] 已打包 %d 段 -> %s" % (len(clips), motion_src))
    print("[lab35] motion_ends（累计帧）= %s，合计 %d 帧" % (ends, ends[-1]))
    prev = 0
    for c, e in zip(clips, ends):
      print("[lab35]   %s：%d 帧" % (Path(c).name, e - prev))
      prev = e

  dst = pretrained / ("warm_" + start.name)
  if start.resolve() != dst.resolve():
    shutil.copyfile(start, dst)

  env_cfg = load_env_cfg(TASK)
  agent_cfg = load_rl_cfg(TASK)
  env_cfg.scene.num_envs = envs
  env_cfg.commands["motion"].motion_file = str(motion_src)

  if args.no_reward:
    print("[lab35] !! 不挂 MPKPE 奖励项（冒烟对照）")
  else:
    add_mpkpe_reward(
      env_cfg,
      name=args.reward_name,
      weight=args.reward_weight,
      scale_cm=args.scale_cm,
    )

  agent_cfg.logger = "tensorboard"
  agent_cfg.seed = args.seed
  agent_cfg.max_iterations = iters
  agent_cfg.num_steps_per_env = 24
  agent_cfg.save_interval = 500 if not smoke else 1
  agent_cfg.resume = True
  agent_cfg.load_run = "pretrained"
  agent_cfg.load_checkpoint = dst.name
  agent_cfg.run_name = args.run_name

  print("[lab35] iters=%d envs=%d seed=%d save_interval=%d" % (iters, envs, args.seed, agent_cfg.save_interval))
  print("[lab35] 奖励项：%s" % sorted(env_cfg.rewards.keys()))
  print("[lab35] 终止项：%s" % sorted(env_cfg.terminations.keys()))
  print("[lab35] 自检：%s/params/env.yaml 里 rewards 应含 %s（weight %.2f）" % (log_root, args.reward_name, args.reward_weight))

  cfg = TrainConfig(env=env_cfg, agent=agent_cfg, log_root=str(log_root), gpu_ids=[0])
  launch_training(task_id=TASK, args=cfg)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

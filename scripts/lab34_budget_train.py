#!/usr/bin/env python3
"""LAB34：训练期「误差预算」终止（mpkpe 或 root 水平误差 >20 cm 连续 0.5 s → 终止）。

与 LAB31 far / LAB32 的唯一区别 = 多一个终止项；数据、迭代数、种子、热启动、评估协议全部相同。

用法（项目根目录）：
  # 冒烟（3 iter / 64 envs）
  environment/.venv/bin/python scripts/lab34_budget_train.py --run-root scratch/lab34-smoke --mode smoke \
      --clips data/processed/fight1_s3_000s_20s.npz,data/processed/dance1_000s_20s_gfix.npz,data/processed/dance1_100s_20s_gfix.npz

  # 正式（3000 iter / 4096 envs；中断后重跑同一条 = 续训）
  environment/.venv/bin/python scripts/lab34_budget_train.py --run-root runs/YYYYMMDD-NNN-lab34-budget \
      --mode full --resume --clips data/processed/fight1_s3_000s_20s.npz,data/processed/dance1_000s_20s_gfix.npz,data/processed/dance1_100s_20s_gfix.npz
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab27_multiclip_train as m27  # noqa: E402  （复用 pack / 常量，保证与 LAB31/32 同一数据管线）
from lab34_budget_term import add_error_budget_term  # noqa: E402

from mjlab.tasks.registry import load_env_cfg, load_rl_cfg  # noqa: E402
from mjlab.scripts.train import TrainConfig, launch_training  # noqa: E402

TASK = "Mjlab-Tracking-Flat-Unitree-G1"


def main() -> int:
  p = argparse.ArgumentParser(description="LAB34: 训练期误差预算终止")
  p.add_argument("--run-root", required=True)
  p.add_argument("--mode", choices=["smoke", "full"], default="full")
  p.add_argument("--warm-start", default="scratch/model_49999.pt")
  p.add_argument("--clips", default=m27.DEFAULT_CLIPS)
  p.add_argument("--packed", default="")
  p.add_argument("--iters", type=int, default=None)
  p.add_argument("--envs", type=int, default=None)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--run-name", default="lab34-budget")
  p.add_argument("--resume", action="store_true")
  p.add_argument("--mpkpe-th-cm", type=float, default=20.0)
  p.add_argument("--root-th-cm", type=float, default=20.0)
  p.add_argument("--window-s", type=float, default=0.5)
  p.add_argument("--grace-s", type=float, default=0.5)
  p.add_argument("--no-budget-term", action="store_true", help="冒烟对照用：不挂终止项（复现 far 行为）")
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
        print("[lab34] 已有 %s（iter %d ≥ %d），无需再训" % (last.name, n, m27.TARGET_ITER))
        return 0
      iters = m27.TARGET_ITER - n + 1
      start = last
      print("[lab34] 续训：从 %s（iter %d）再训 %d 个 iter" % (last, n, iters))
  if not start.exists():
    raise SystemExit("[ERR] 热启动权重不存在：%s" % start)

  if args.packed:
    motion_src = Path(args.packed).resolve()
    if not motion_src.is_dir():
      raise SystemExit("[ERR] --packed 不是目录：%s" % motion_src)
    n_clips, total_frames = 0, 0
    print("[lab34] 用已有 packed 目录：%s" % motion_src)
  else:
    clips = [str(Path(c.strip()).resolve()) for c in args.clips.split(",") if c.strip()]
    if len(clips) < 2:
      raise SystemExit("[ERR] --clips 至少要 2 段，当前：%s" % clips)
    for c in clips:
      if not Path(c).exists():
        raise SystemExit("[ERR] 片段不存在：%s" % c)
    motion_src = run_root / "motion_packed"
    ends = m27.pack(clips, motion_src)
    n_clips, total_frames = len(clips), ends[-1]
    print("[lab34] 已打包 %d 段 -> %s" % (n_clips, motion_src))
    print("[lab34] motion_ends（累计帧）= %s，合计 %d 帧" % (ends, ends[-1]))
    prev = 0
    for c, e in zip(clips, ends):
      print("[lab34]   %s：%d 帧" % (Path(c).name, e - prev))
      prev = e

  dst = pretrained / ("warm_" + start.name)
  if start.resolve() != dst.resolve():
    shutil.copyfile(start, dst)

  env_cfg = load_env_cfg(TASK)
  agent_cfg = load_rl_cfg(TASK)
  env_cfg.scene.num_envs = envs
  env_cfg.commands["motion"].motion_file = str(motion_src)

  if args.no_budget_term:
    print("[lab34] !! 不挂误差预算终止项（冒烟对照）")
  else:
    add_error_budget_term(
      env_cfg,
      mpkpe_th_cm=args.mpkpe_th_cm,
      root_th_cm=args.root_th_cm,
      window_s=args.window_s,
      grace_s=args.grace_s,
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

  print("[lab34] iters=%d envs=%d seed=%d save_interval=%d" % (iters, envs, args.seed, agent_cfg.save_interval))
  print("[lab34] 终止项：%s" % sorted(env_cfg.terminations.keys()))
  print("[lab34] 自检：%s/params/env.yaml 里 terminations 应含 error_budget、commands.motion.motion_file 指向 motion_packed" % log_root)

  cfg = TrainConfig(env=env_cfg, agent=agent_cfg, log_root=str(log_root), gpu_ids=[0])
  launch_training(task_id=TASK, args=cfg)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

#!/usr/bin/env python3
"""LAB34 诊断：在「带误差预算终止项」的环境里跑训练得到的策略，数各终止项触发次数。

回答的问题：训练时新终止项到底绑不绑得上？
  - 在训练片段（packed 目录）上：很轻 → 终止项几乎不参与 → 结果多半是 (C)
  - 在 w040 上：很重 → 与基线差主要来自「切掉漂移段」
与 eval 的差别：eval 用 play 模式的原始终止项（没有 error_budget），所以 eval 的 metrics.csv
里不会出现 error_budget；本脚本才是「训练等价环境」下的计数。

用法：
  MUJOCO_GL=egl environment/.venv/bin/python scripts/lab34_audit_terms.py \
    --checkpoint-file runs/.../model_52998.pt --motion-file runs/.../motion_packed \
    --out runs/.../audit/packed --envs 64 --steps 1000 --seed 101
"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab34_budget_term import add_error_budget_term  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402

TASK = "Mjlab-Tracking-Flat-Unitree-G1"


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint-file", required=True)
  ap.add_argument("--motion-file", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--envs", type=int, default=64)
  ap.add_argument("--steps", type=int, default=1000)
  ap.add_argument("--seed", type=int, default=101)
  ap.add_argument("--mpkpe-th-cm", type=float, default=20.0)
  ap.add_argument("--root-th-cm", type=float, default=20.0)
  ap.add_argument("--window-s", type=float, default=0.5)
  ap.add_argument("--grace-s", type=float, default=0.5)
  args = ap.parse_args()

  configure_torch_backends()
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  cfg = load_env_cfg(TASK)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = args.envs
  cfg.seed = args.seed
  cfg.commands["motion"].motion_file = str(Path(args.motion_file).resolve())
  for _name in ("base_com", "encoder_bias", "foot_friction"):
    cfg.events.pop(_name, None)  # 与 eval 一致：关 startup DR
  add_error_budget_term(cfg, mpkpe_th_cm=args.mpkpe_th_cm, root_th_cm=args.root_th_cm,
                        window_s=args.window_s, grace_s=args.grace_s)

  base = ManagerBasedRlEnv(cfg=cfg, device=device)
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  ckpt = Path(args.checkpoint_file).resolve()
  runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device=device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  tm = base.termination_manager
  cmd = base.command_manager.get_term("motion")
  i_pelvis = list(cmd.cfg.body_names).index("pelvis")
  counts = {name: 0 for name in tm.active_terms}
  ep_lens = []
  ep_len = torch.zeros(base.num_envs, dtype=torch.int64, device=base.device)
  over = 0
  steps = 0
  obs = env.get_observations()
  with torch.no_grad():
    for _ in range(args.steps):
      obs, _, dones, _ = env.step(policy(obs))
      ep_len += 1
      steps += 1
      mpkpe = (cmd.body_pos_w - cmd.robot_body_pos_w).norm(dim=-1).mean(dim=-1) * 100.0
      root = (cmd.body_pos_w[:, i_pelvis, :2] - cmd.robot_body_pos_w[:, i_pelvis, :2]).norm(dim=1) * 100.0
      over += int(((mpkpe > args.mpkpe_th_cm) | (root > args.root_th_cm)).sum().item())
      done_ids = dones.nonzero(as_tuple=False).flatten().tolist()
      for i in done_ids:
        fired = [n for n in tm.active_terms if bool(tm.get_term(n)[i].item())]
        for n in fired:
          counts[n] += 1
        ep_lens.append(int(ep_len[i].item()))
      ep_len[dones.bool()] = 0

  n_eps = max(1, len(ep_lens))
  obj = {
    "checkpoint": str(ckpt),
    "motion_file": str(Path(args.motion_file).resolve()),
    "envs": args.envs, "steps": args.steps, "seed": args.seed,
    "thresholds": {"mpkpe_cm": args.mpkpe_th_cm, "root_cm": args.root_th_cm,
                   "window_s": args.window_s, "grace_s": args.grace_s},
    "episodes": len(ep_lens),
    "mean_episode_s": round(sum(ep_lens) / n_eps * 0.02, 3) if ep_lens else 0.0,
    "term_counts": counts,
    "term_share": {k: round(v / n_eps, 4) for k, v in counts.items()},
    "env_step_frac_over_budget": round(over / max(1, steps * args.envs), 4),
  }
  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  (out / "term_audit.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
  lines = ["# LAB34 终止项审计", "",
           "- ckpt：`%s`" % ckpt,
           "- 动作：`%s`" % obj["motion_file"],
           "- %d envs × %d steps（%.1f s），seed %d" % (args.envs, args.steps, args.steps * 0.02, args.seed),
           "- 终止项：mpkpe > %.0f cm 或 root_xy > %.0f cm 连续 %.2f s（启动豁免 %.2f s）"
           % (args.mpkpe_th_cm, args.root_th_cm, args.window_s, args.grace_s), ""]
  lines += ["| 终止项 | 次数 | 占 episode 比例 |", "| --- | --- | --- |"]
  for k in tm.active_terms:
    lines.append("| %s | %d | %.3f |" % (k, counts[k], obj["term_share"][k]))
  lines += ["", "- episode 总数：%d，平均时长 %.2f s" % (obj["episodes"], obj["mean_episode_s"]),
            "- 全体 env-step 中「误差超预算」的比例：%.1f%%" % (100 * obj["env_step_frac_over_budget"])]
  (out / "term_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
  print("\n".join(lines))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

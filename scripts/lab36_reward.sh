#!/usr/bin/env bash
# LAB36 —— 奖励对齐终止：在 LAB35 的 MPKPE 奖励上，再加一项「4 末端 z 误差最大值」惩罚
#
# 背景（LAB35 / D51）：只把 14 body 平均 MPKPE 写进奖励，w040 首段 QC@20 从 0.492 抬到 0.687，
#   但终点前每条 rollout 都在 4.7–5.4 s 被 ee_body_pos（4 末端最大 |z 误差| > 0.25 m）终止，
#   右腕 z 误差 0.243–0.260 m —— 平均型奖励 vs 最大型终止的错配。本 lab 让奖励与终止对齐。
#
# 本 lab 只训一臂：
#   eez = LAB31 far 的同一份数据（fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s，2999 帧）
#         + 奖励 motion_mpkpe_l1（LAB35 同款，weight 1.0）
#         + 奖励 motion_ee_z_l1 = -max_{4 ee}(|z_err|) / 0.25（weight 1.0，z_err 与 ee_body_pos 同式）
#   其余全部与 LAB35 相同：3000 iter × 4096 envs × seed 0、热启动 model_49999、终点 52998、
#   终止项原样（不加 error_budget）。
#   对照 = LAB35 reward 臂与 LAB31 far 的 25 次评估（同一协议）。
#
# 预注册判据（只看 w040 × 种子 101–110；D51 决定 3）：
#   (A) 完成度 >= 0.90 且 QC@20 >= 0.60 → 对齐成功：既不倒地也不被 ee 线砍
#   (B) 完成度 >= 0.90 且 QC@20 <  0.60 → 保住了完成度，精度没抬起来
#   (C) 完成度 0.30–0.90（含被 ee 线砍到中间） → 只解决了一半
#   (X) 完成度 < 0.30 或自检门不过 → 奖励把策略带崩 / 没学会数据
#
# 用法（项目根目录；RUN 写死，别用占位符）：
#   LAB36_RUN=runs/20261202-001-lab36-eez bash scripts/lab36_reward.sh build
#   LAB36_RUN=runs/20261202-001-lab36-eez bash scripts/lab36_reward.sh train    # 可中断，重跑同一条 = 续训
#   LAB36_RUN=runs/20261202-001-lab36-eez bash scripts/lab36_reward.sh eval
#   LAB36_RUN=runs/20261202-001-lab36-eez bash scripts/lab36_reward.sh report
#   LAB36_RUN=runs/20261202-001-lab36-eez bash scripts/lab36_reward.sh status
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

RUN="$LAB36_RUN"
SEEDS="$(echo $LAB36_SEEDS)"
SANE_SEEDS="$(echo $LAB36_SANE_SEEDS)"
FORCE="$LAB36_FORCE"
PY="environment/.venv/bin/python"
TARGET_ITER=52998
ARM="eez"
MPKPE_WEIGHT=1.0
MPKPE_SCALE_CM=20.0
EEZ_WEIGHT=1.0
EEZ_SCALE_M=0.25

[ -n "$RUN" ] || RUN="runs/$(date +%Y%m%d)-001-lab36-eez"
[ -n "$SEEDS" ] || SEEDS="101 102 103 104 105 106 107 108 109 110"
[ -n "$SANE_SEEDS" ] || SANE_SEEDS="101 102 103 104 105"
[ -n "$FORCE" ] || FORCE=0

SRC_FIGHT="data/processed/fight1_s3_000s_20s.npz"
CLIP_D0="data/processed/dance1_000s_20s_gfix.npz"
CLIP_D100="data/processed/dance1_100s_20s_gfix.npz"
W040="data/processed/dance1_040s_20s_gfix.npz"
HELDOUT="data/processed/fight1_s3_120s_20s.npz"
CLIPS="$SRC_FIGHT,$CLIP_D0,$CLIP_D100"

say() { echo "[lab36] $*"; }
die() { echo "[ERR] $*" >&2; exit 1; }

[ "$(basename "$RUN")" != "runs" ] || die "RUN 不能是 runs 本身（会污染 runs 根目录）"
mkdir -p "$RUN"

write_readme() {
  [ -f "$RUN/README.md" ] && return 0
  cat > "$RUN/README.md" <<'EOF'
# LAB36 奖励对齐终止（mpkpe + ee-z max）（待填）

## 1. 目的与假设
LAB35 证明平均型 MPKPE 奖励能抬首段精度，但会被 max 型 ee 终止线砍掉（D51）。
本 lab 在奖励上补「4 末端 |z 误差| 最大值」惩罚，让奖励与终止看同一个量。
假设：在 far 的同一份数据与算力下，完成度回到 >= 0.90，同时 QC@20 仍高于 0.491。

## 2. 协议
- 数据：fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s（3 段 / 2999 帧，同 LAB31 far）
- 训练：3000 iter × 4096 envs × seed 0，热启动 scratch/model_49999.pt，终点 52998
- 奖励项：motion_mpkpe_l1 = -(mpkpe_cm / 20)，weight 1.0（同 LAB35）
            motion_ee_z_l1 = -max_{4 ee}(|z_err|) / 0.25 m，weight 1.0（本 lab 新增）
- 终止项与 LAB31 far 完全相同（time_out / motion_end / anchor_pos / anchor_ori / ee_body_pos）
- 评估：w040 × 种子 101–110；w000 / w100 × 101–105；held-out fight1 120–140 s × 101–105
- 主尺：完成度 + QC@20 + TTFB@20，辅以 MPKPE / root（D49 / D51）

## 3. 命令
见 docs/learning/LAB36-eez-reward.md 第 2 节

## 4. 结果
（待填：把 lab36_quality.md 的主表与判定贴到这里）

## 5. 判定
（待填：(A)/(B)/(C)/(X)）

## 6. 文件
- arms/eez/ 训练日志与 ckpt（train.log 不入库）
- eval/eez/窗口/种子/ 逐帧 metrics.csv + summary.json
- lab36_quality.md|json、lab36_quality.png
EOF
  say "已写 $RUN/README.md（结果节待判分时填）"
}

build_stage() {
  local f
  for f in "$SRC_FIGHT" "$CLIP_D0" "$CLIP_D100" "$W040" "$HELDOUT"; do
    [ -f "$f" ] || die "缺数据 $f（先跑 LAB27/31 的 build 生成 dance1 窗口）"
  done
  say "数据（全部就绪，逐段 sha）："
  for f in "$SRC_FIGHT" "$CLIP_D0" "$CLIP_D100" "$W040" "$HELDOUT"; do
    say "  $(sha256sum "$f" | cut -d' ' -f1 | cut -c1-8)  $f"
  done
  [ -f scratch/model_49999.pt ] || die "缺热启动 scratch/model_49999.pt"
  say "热启动 sha $(sha256sum scratch/model_49999.pt | cut -d' ' -f1 | cut -c1-8)"
  say "奖励项：mpkpe_l1 = -mpkpe_cm/$MPKPE_SCALE_CM（w $MPKPE_WEIGHT）+ ee_z_l1 = -max_ee|z_err|/$EEZ_SCALE_M m（w $EEZ_WEIGHT）"
  write_readme
}

train_stage() {
  local t0 t1
  build_stage
  mkdir -p "$RUN/arms/$ARM"
  say "训练 eez 臂（3 段 / 2999 帧 + mpkpe + ee-z max；目标 iter $TARGET_ITER）"
  t0=$(cut -d' ' -f1 /proc/uptime)
  MUJOCO_GL=egl "$PY" scripts/lab36_reward_train.py     --run-root "$RUN/arms/$ARM" --mode full --resume --run-name "lab36-eez"     --clips "$CLIPS" --mpkpe-weight "$MPKPE_WEIGHT" --mpkpe-scale-cm "$MPKPE_SCALE_CM"     --eez-weight "$EEZ_WEIGHT" --eez-scale-m "$EEZ_SCALE_M" 2>&1 | tee "$RUN/train.log"
  t1=$(cut -d' ' -f1 /proc/uptime)
  say "训练墙钟（/proc/uptime）：$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f", b-a}') s"
  say "奖励项核验（train.log 最后一次）："
  grep -E "Episode_Reward/motion_(mpkpe_l1|ee_z_l1)|Mean reward" "$RUN/train.log" | tail -6 || true
}

ckpt_of() {
  local ck
  ck="$(ls "$RUN"/arms/"$ARM"/logs/g1_tracking/*/model_*.pt 2>/dev/null | grep -v "/pretrained/" | sort -V | tail -1 || true)"
  [ -n "$ck" ] || die "找不到 ckpt（$RUN/arms/$ARM/logs/g1_tracking/*/model_*.pt）；先跑 train"
  echo "$ck"
}

eval_one() {
  local ck="$1" w="$2" mo="$3" s="$4" out
  [ -f "$mo" ] || die "缺窗口数据 $mo"
  out="$RUN/eval/$ARM/$w/seed$s"
  if [ -f "$out/summary.json" ] && [ "$FORCE" != "1" ]; then
    say "skip $w/seed$s（已有 summary.json）"
    return 0
  fi
  mkdir -p "$out"
  say "$w/seed$s"
  MUJOCO_GL=egl "$PY" scripts/eval_tracking.py     --checkpoint-file "$ck" --motion-file "$mo" --seed "$s" --out "$out"     > "$out/eval.log" 2>&1 || echo "[ERR] $w/seed$s 失败"
}

eval_stage() {
  local ck n s up0 up1
  up0=$(cut -d' ' -f1 /proc/uptime)
  ck="$(ckpt_of)"
  n="$(basename "$ck" .pt | cut -d_ -f2)"
  [ "$n" -ge "$TARGET_ITER" ] || die "ckpt 只到 iter $n（< $TARGET_ITER），先跑 train"
  say "ckpt：$ck（iter $n，sha $(sha256sum "$ck" | cut -d' ' -f1)）"
  for s in $SEEDS; do
    eval_one "$ck" w040 "$W040" "$s"
  done
  for s in $SANE_SEEDS; do
    eval_one "$ck" w000 "$CLIP_D0" "$s"
  done
  for s in $SANE_SEEDS; do
    eval_one "$ck" w100 "$CLIP_D100" "$s"
  done
  for s in $SANE_SEEDS; do
    eval_one "$ck" heldout "$HELDOUT" "$s"
  done
  up1=$(cut -d' ' -f1 /proc/uptime)
  say "评估墙钟（/proc/uptime）：$(awk -v a="$up0" -v b="$up1" 'BEGIN{printf "%.0f", b-a}') s"
}

report_stage() {
  "$PY" scripts/lab36_report.py --run "$RUN" --figure     --title "LAB36 ee-z max reward (+ mpkpe) vs LAB35 reward and LAB31 far"
}

status_stage() {
  local ck n d
  say "run：$RUN"
  ck="$(ls "$RUN"/arms/"$ARM"/logs/g1_tracking/*/model_*.pt 2>/dev/null | grep -v "/pretrained/" | sort -V | tail -1 || true)"
  n="-"
  if [ -n "$ck" ]; then n="$(basename "$ck" .pt | cut -d_ -f2)"; fi
  d=0
  if ls -d "$RUN"/eval/"$ARM"/w040/seed* >/dev/null 2>&1; then
    d=$(ls -d "$RUN"/eval/"$ARM"/w040/seed* | wc -l)
  fi
  say "arm=$ARM ckpt_iter=$n w040_reps=$d"
}

cmd="$1"
case "$cmd" in
  build)  build_stage ;;
  train)  train_stage ;;
  eval)   eval_stage ;;
  report) report_stage ;;
  status) status_stage ;;
  *) die "用法：bash scripts/lab36_reward.sh build|train|eval|report|status" ;;
esac

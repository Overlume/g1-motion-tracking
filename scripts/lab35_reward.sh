#!/usr/bin/env bash
# LAB35 —— 奖励侧精度：把评估主尺（MPKPE）写进奖励，r = -mpkpe_cm / 20（权重 1.0）
#
# 背景（LAB33 / LAB34，D49 / D50）：三段臂完成度 0.999，但 QC@20 只有 0.589 / 0.491；
#   把同一把尺做成训练期硬终止（LAB34）会把快片段 episode 砍到 1–2 s，策略只学会
#   「不会被砍的那一段」→ 判定 (X)。本 lab 换到奖励侧：不改终止、不改数据，只加一项奖励。
#
# 本 lab 只训一臂：
#   reward = LAB31 far 的同一份数据（fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s，
#            3 段 / 2999 帧，与 LAB31 far 的 motion_packed 完全相同）+ 新增奖励项
#              r = -mpkpe_cm / 20，权重 1.0（mpkpe = 与 eval 同一个 compute_mpkpe）
#   其余全部与 LAB31 far 相同：3000 iter × 4096 envs × seed 0、热启动 model_49999、终点 52998、
#   终止项原样（不加 error_budget）。
#   对照 = LAB31 far 的 25 次评估（w040 × 10、w000/w100 × 5、held-out × 5），同一协议。
#
# 预注册判据（只看 w040 × 种子 101–110；D50 决定 4）：
#   (A) QC@20 >= 0.75 且完成度 >= 0.90  → 奖励有效
#   (B) QC@20 0.60–0.75 或完成度 0.60–0.90 → 部分有效 / 付了代价
#   (C) QC@20 <= 0.60 → 奖励不够，下一枪再议（不再加数据、不再动终止）
#   (X) 自检门 < 0.95 或主探针完成度 < 0.30 → 奖励把策略带崩了（查 env.yaml 与奖励量级）
#
# 用法（项目根目录；RUN 写死，别用占位符）：
#   RUN=runs/20261201-002-lab35-reward
#   LAB35_RUN="$RUN" bash scripts/lab35_reward.sh build
#   LAB35_RUN="$RUN" bash scripts/lab35_reward.sh train    # 可中断，重跑同一条 = 续训
#   LAB35_RUN="$RUN" bash scripts/lab35_reward.sh eval
#   LAB35_RUN="$RUN" bash scripts/lab35_reward.sh report
#   LAB35_RUN="$RUN" bash scripts/lab35_reward.sh status
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

RUN="$LAB35_RUN"
SEEDS="$(echo $LAB35_SEEDS)"
SANE_SEEDS="$(echo $LAB35_SANE_SEEDS)"
FORCE="$LAB35_FORCE"
PY="environment/.venv/bin/python"
TARGET_ITER=52998
ARM="reward"
REWARD_WEIGHT=1.0
SCALE_CM=20.0

[ -n "$RUN" ] || RUN="runs/$(date +%Y%m%d)-002-lab35-reward"
[ -n "$SEEDS" ] || SEEDS="101 102 103 104 105 106 107 108 109 110"
[ -n "$SANE_SEEDS" ] || SANE_SEEDS="101 102 103 104 105"
[ -n "$FORCE" ] || FORCE=0

SRC_FIGHT="data/processed/fight1_s3_000s_20s.npz"
CLIP_D0="data/processed/dance1_000s_20s_gfix.npz"
CLIP_D100="data/processed/dance1_100s_20s_gfix.npz"
W040="data/processed/dance1_040s_20s_gfix.npz"
HELDOUT="data/processed/fight1_s3_120s_20s.npz"
CLIPS="$SRC_FIGHT,$CLIP_D0,$CLIP_D100"

say() { echo "[lab35] $*"; }
die() { echo "[ERR] $*" >&2; exit 1; }

[ "$(basename "$RUN")" != "runs" ] || die "RUN 不能是 runs 本身（会污染 runs 根目录）"
mkdir -p "$RUN"

write_readme() {
  [ -f "$RUN/README.md" ] && return 0
  cat > "$RUN/README.md" <<'EOF'
# LAB35 奖励侧精度（r = -mpkpe_cm/20）（待填）

## 1. 目的与假设
把评估主尺 MPKPE 线性写进奖励（r = -mpkpe_cm/20，权重 1.0），不改终止、不改数据。
假设：在 far 的同一份数据与算力下，训练能把 QC@20 从 0.491 抬起，同时不牺牲完成度。

## 2. 协议
- 数据：fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s（3 段 / 2999 帧，同 LAB31 far）
- 训练：3000 iter × 4096 envs × seed 0，热启动 scratch/model_49999.pt，终点 52998
- 新增奖励项：motion_mpkpe_l1 = -(mpkpe_cm / 20)，weight 1.0；终止项与 LAB31 far 完全相同
- 评估：w040 × 种子 101–110；w000 / w100 × 101–105；held-out fight1 120–140 s × 101–105
- 主尺：QC@20 + TTFB@20，辅以完成度 / MPKPE / root（口径见 D49）

## 3. 命令
见 docs/learning/LAB35-mpkpe-reward.md 第 2 节

## 4. 结果
（待填：把 lab35_quality.md 的主表与判定贴到这里）

## 5. 判定
（待填：(A)/(B)/(C)/(X)）

## 6. 文件
- arms/reward/ 训练日志与 ckpt（train.log 不入库）
- eval/reward/窗口/种子/ 逐帧 metrics.csv + summary.json
- lab35_quality.md|json、lab35_quality.png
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
  say "奖励项：r = -mpkpe_cm / $SCALE_CM，weight $REWARD_WEIGHT（终止项不加）"
  write_readme
}

train_stage() {
  local t0 t1
  build_stage
  mkdir -p "$RUN/arms/$ARM"
  say "训练 reward 臂（3 段 / 2999 帧 + MPKPE 奖励；目标 iter $TARGET_ITER）"
  t0=$(cut -d' ' -f1 /proc/uptime)
  MUJOCO_GL=egl "$PY" scripts/lab35_reward_train.py \
    --run-root "$RUN/arms/$ARM" --mode full --resume --run-name "lab35-reward" \
    --clips "$CLIPS" --reward-weight "$REWARD_WEIGHT" --scale-cm "$SCALE_CM" 2>&1 | tee "$RUN/train.log"
  t1=$(cut -d' ' -f1 /proc/uptime)
  say "训练墙钟（/proc/uptime）：$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f", b-a}') s"
  say "奖励项核验（train.log 最后一次）："
  grep -E "Rewards/motion_mpkpe_l1|Mean reward" "$RUN/train.log" | tail -4 || true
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
  MUJOCO_GL=egl "$PY" scripts/eval_tracking.py \
    --checkpoint-file "$ck" --motion-file "$mo" --seed "$s" --out "$out" \
    > "$out/eval.log" 2>&1 || echo "[ERR] $w/seed$s 失败"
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
  "$PY" scripts/lab35_report.py --run "$RUN" --figure \
    --title "LAB35 mpkpe reward (far data + r = -mpkpe/20) vs LAB31 far"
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
  *) die "用法：bash scripts/lab35_reward.sh build|train|eval|report|status" ;;
esac

#!/usr/bin/env bash
# LAB32 —— 2 段 / 2999 帧 vs 3 段 / 2999 帧：阈值是「帧数」还是「段数」？
#
# 背景：LAB31 固定 3 段 / 2999 帧，near 与 far 在留出窗 40–60 s 上都是 0.999
#       → 邻接不是原因，2 → 3 段是阈值。但 LAB27 的 2 段只有 1999 帧（fight1 999 + dance1 0–20 s 1000），
#       所以「2 段不够」可能是段数不够，也可能是帧数不够（1999 < 2999）。
#
# 本 lab 只训一个臂：
#   two = fight1 S3 0–20 s（999 帧）+ dance1 80–120 s（2000 帧，连续 40 s）= 2999 帧 / 2 段
#   对照直接用 LAB31 的 near / far（3 段 / 2999 帧，均 0.999）与 LAB27（2 段 / 1999 帧，0.054）。
#
# 为什么 dance 段选 80–120 s：
#   1) 帧数必须对齐：999 + 2000 = 2999，与 3 段臂完全相同；只改「段数」这一个因素。
#   2) 速度要接近探针：w040（40–60 s）是 dance1 最快段（13.05 rad/s，LAB28 审计），
#      80–120 s 是 11.69 / 11.84 rad/s（六窗里最接近）；0–40 s 只有 4.01 / 8.29。
#   3) 离探针 20 s（60 s 处隔开），不是邻居，避免「给了邻居」这个解释。
#
# 预注册判据（只看留出窗 40–60 s 的完成度，10 种子 101–110）：
#   (T) 帧数就够：完成度 >= 0.95（自检门 PASS）→ 阈值是帧数（约 3000 帧）
#   (S) 段数不够：完成度 <= 0.60（自检门 PASS）→ 3000 帧必须至少 3 段
#   (M) 中间态：0.60 到 0.95 之间
#   (X) 无效：自检窗 < 0.95
#
# 用法（项目根目录）：
#   RUN=runs/20261130-001-lab32-twoseg
#   LAB32_RUN="$RUN" bash scripts/lab32_twoseg.sh build
#   LAB32_RUN="$RUN" bash scripts/lab32_twoseg.sh train     # 可中断，重跑同一条 = 续训
#   LAB32_RUN="$RUN" bash scripts/lab32_twoseg.sh eval
#   LAB32_RUN="$RUN" bash scripts/lab32_twoseg.sh report
#   LAB32_RUN="$RUN" bash scripts/lab32_twoseg.sh status
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

RUN="$LAB32_RUN"
SEEDS="$(echo $LAB32_SEEDS)"
SANE_SEEDS="$(echo $LAB32_SANE_SEEDS)"
FORCE="$LAB32_FORCE"
PY="environment/.venv/bin/python"
TARGET_ITER=52998
ARM="two"

[ -n "$RUN" ] || RUN="runs/20261130-001-lab32-twoseg"
[ -n "$SEEDS" ] || SEEDS="101 102 103 104 105 106 107 108 109 110"
[ -n "$SANE_SEEDS" ] || SANE_SEEDS="101 102 103 104 105"
[ -n "$FORCE" ] || FORCE=0

SRC_FIGHT="data/processed/fight1_s3_000s_20s.npz"
SRC_DANCE="data/processed/lafan_dance1_subject1.npz"
CLIP_DANCE="data/processed/dance1_080s_40s_gfix.npz"
W040="data/processed/dance1_040s_20s_gfix.npz"
HELDOUT="data/processed/fight1_s3_120s_20s.npz"

say() { echo "[lab32] $*"; }
die() { echo "[ERR] $*" >&2; exit 1; }

[ "$(basename "$RUN")" != "runs" ] || die "RUN 不能是 runs 本身（会污染 runs 根目录）"

build_stage() {
  [ -f "$SRC_FIGHT" ] || die "缺 $SRC_FIGHT"
  [ -f "$SRC_DANCE" ] || die "缺 $SRC_DANCE"
  [ -f "$W040" ] || die "缺 $W040（主探针窗口）"
  if [ -f "$CLIP_DANCE" ]; then
    say "已有 $CLIP_DANCE（sha $(sha256sum "$CLIP_DANCE" | cut -d' ' -f1 | cut -c1-8)）"
  else
    say "生成 dance1 80–120 s（40 s / 2000 帧）→ $CLIP_DANCE（要过 D41 闸门）"
    "$PY" scripts/lab27_ground_fix.py --src "$SRC_DANCE" --start-s 80 --dur-s 40 --out "$CLIP_DANCE" \
      || die "地面校正失败或闸门 FAIL：$CLIP_DANCE"
  fi
  say "two 臂：$SRC_FIGHT + $CLIP_DANCE（999 + 2000 = 2999 帧，2 段）"
  say "留出：dance1 40–60 s（$W040）"
}

train_stage() {
  local t0 t1
  build_stage
  mkdir -p "$RUN/arms/$ARM"
  say "训练 two 臂（2 段，热启动 scratch/model_49999.pt，目标 iter $TARGET_ITER）"
  t0=$(cut -d' ' -f1 /proc/uptime)
  "$PY" scripts/lab27_multiclip_train.py \
    --run-root "$RUN/arms/$ARM" --mode full --resume --run-name "lab32-two" \
    --clips "$SRC_FIGHT,$CLIP_DANCE"
  t1=$(cut -d' ' -f1 /proc/uptime)
  say "训练墙钟（/proc/uptime）：$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f", b-a}') s"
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
    > "$RUN/eval/$ARM/$w/seed$s.log" 2>&1 || echo "[ERR] $w/seed$s 失败"
}

eval_stage() {
  local ck n s up0 up1
  up0=$(cut -d' ' -f1 /proc/uptime)
  ck="$(ckpt_of)"
  n="$(basename "$ck" .pt | cut -d_ -f2)"
  [ "$n" -ge "$TARGET_ITER" ] || die "ckpt 只到 iter $n（小于 $TARGET_ITER），先跑 train"
  say "ckpt：$ck（iter $n，sha $(sha256sum "$ck" | cut -d' ' -f1)）"
  for s in $SEEDS; do
    eval_one "$ck" w040 "$W040" "$s"
  done
  for s in $SANE_SEEDS; do
    eval_one "$ck" s80_120 "$CLIP_DANCE" "$s"
  done
  for s in $SANE_SEEDS; do
    eval_one "$ck" fight1_000 "$SRC_FIGHT" "$s"
  done
  for s in $SANE_SEEDS; do
    eval_one "$ck" heldout "$HELDOUT" "$s"
  done
  up1=$(cut -d' ' -f1 /proc/uptime)
  say "评估墙钟（/proc/uptime）：$(awk -v a="$up0" -v b="$up1" 'BEGIN{printf "%.0f", b-a}') s"
}

report_stage() {
  "$PY" scripts/lab32_report.py --run "$RUN" --figure \
    --title "LAB32 two segments (fight1 + dance1 80-120 s, 2999 frames) vs three segments"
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
  *) die "用法：bash scripts/lab32_twoseg.sh build|train|eval|report|status" ;;
esac

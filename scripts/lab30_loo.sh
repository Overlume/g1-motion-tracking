#!/usr/bin/env bash
# LAB30 —— 留窗训练（leave-two-windows-out）：把 dance1 的 40–60 s 与 80–100 s 两段**排除**出训练
#
# 为什么要改成这个设计（原计划的「偏移 +10 s 探针」作废）：
#   LAB29 训练的六段覆盖 0–120 s **连续区间**，任何落在 0–120 s 里的 20 s 窗口，它的每一帧都在训练集里
#   （只是 episode 起点不同）→ 偏移窗口不能检验「没见过的窗口」，只能检验「从不同相位起跑」。
#   真正能检验「覆盖率带来迁移」的设计只有一个：训练时**故意不练**某几个窗口，再去评估它们。
#
# 设计：训练 5 段 = fight1 S3 0–20 s + dance1 0/20/60/100 s（丢掉 40 与 80）；评估 9 窗口 × 10 种子 = 90 次。
#   被丢掉的两窗 = 真正的 held-out（LAB28 里 M4 = 0.115 / 0.191，LAB27 = 0.055 / 0.309）。
#   其余四窗 = in-sample 自检（应回到 0.999，否则训练有问题）。
#
# 用法（项目根目录）：
#   LAB30_RUN=runs/20261130-001-lab30-loo bash scripts/lab30_loo.sh build
#   LAB30_RUN=runs/20261130-001-lab30-loo bash scripts/lab30_loo.sh train     # 可中断，重跑同一条 = 续训
#   LAB30_RUN=runs/20261130-001-lab30-loo bash scripts/lab30_loo.sh eval
#   LAB30_RUN=runs/20261130-001-lab30-loo bash scripts/lab30_loo.sh report
#   LAB30_RUN=runs/20261130-001-lab30-loo bash scripts/lab30_loo.sh show
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

RUN="$LAB30_RUN"
SEEDS="$(echo $LAB30_SEEDS)"
FORCE="$LAB30_FORCE"
B28="$LAB30_L28_RUN"
B27="$LAB30_L27_RUN"

NAME="lab30-loo"
PY="environment/.venv/bin/python"
TARGET_ITER=52998
DROPPED="40 80"
KEPT="0 20 60 100"

[ -n "$RUN" ] || RUN="$(ls -d runs/*-$NAME 2>/dev/null | sort | tail -1 || true)"
[ -n "$RUN" ] || RUN="runs/20261130-001-lab30-loo"
[ -n "$SEEDS" ] || SEEDS="101 102 103 104 105 106 107 108 109 110"
[ -n "$FORCE" ] || FORCE=0
[ -n "$B28" ] || B28="runs/20261126-001-lab28-window-curve"
[ -n "$B27" ] || B27="runs/20261125-004-lab27-multiclip"

say() { echo "[lab30] $*"; }
die() { echo "[ERR] $*" >&2; exit 1; }

[ "$(basename "$RUN")" != "runs" ] || die "RUN 不能是 runs 本身（会污染 runs 根目录）"

SRC_FIGHT="data/processed/fight1_s3_000s_20s.npz"

clip_dance() {
  printf 'data/processed/dance1_%03ds_20s_gfix.npz' "$1"
}

clips_csv() {
  local s out
  out="$SRC_FIGHT"
  for s in $KEPT; do
    out="$out,$(clip_dance "$s")"
  done
  echo "$out"
}

motion_of() {
  case "$1" in
    train)   echo "$SRC_FIGHT" ;;
    heldout) echo "data/processed/fight1_s3_120s_20s.npz" ;;
    unseen)  echo "data/processed/fight1_s2_134s_20s.npz" ;;
    w000)    echo "data/processed/dance1_000s_20s_gfix.npz" ;;
    w020)    echo "data/processed/dance1_020s_20s_gfix.npz" ;;
    w040)    echo "data/processed/dance1_040s_20s_gfix.npz" ;;
    w060)    echo "data/processed/dance1_060s_20s_gfix.npz" ;;
    w080)    echo "data/processed/dance1_080s_20s_gfix.npz" ;;
    w100)    echo "data/processed/dance1_100s_20s_gfix.npz" ;;
    *) die "未知窗口 $1" ;;
  esac
}

ckpt_of() {
  local ck
  ck="$(ls "$RUN"/logs/g1_tracking/*/model_*.pt 2>/dev/null | grep -v "/pretrained/" | sort -V | tail -1 || true)"
  [ -n "$ck" ] || die "找不到 LAB30 ckpt（$RUN/logs/g1_tracking/*/model_*.pt）；先跑 train"
  echo "$ck"
}

iter_of() {
  basename "$1" .pt | cut -d_ -f2
}

build_stage() {
  local s out
  [ -f "$SRC_FIGHT" ] || die "缺 $SRC_FIGHT"
  for s in $KEPT $DROPPED; do
    out="$(clip_dance "$s")"
    if [ -f "$out" ]; then
      say "已有 $out（sha $(sha256sum "$out" | cut -d' ' -f1 | cut -c1-8)）"
      continue
    fi
    say "现场生成 dance1 $s-$((s+20)) s → $out（要过 D41 闸门）"
    "$PY" scripts/lab27_ground_fix.py --src data/processed/lafan_dance1_subject1.npz \
      --start-s "$s" --dur-s 20 --out "$out" || die "地面校正失败或闸门 FAIL：$out"
  done
  say "训练片段（5 段）：$SRC_FIGHT + dance1 $KEPT"
  say "被留出的窗口（不训练、只评估）：dance1 $DROPPED"
}

train_stage() {
  build_stage
  mkdir -p "$RUN"
  say "打包 5 段并训练（热启动 scratch/model_49999.pt，目标 iter $TARGET_ITER，seed 0 / 4096 envs）"
  "$PY" scripts/lab27_multiclip_train.py \
    --run-root "$RUN" --mode full --resume --run-name "$NAME" --clips "$(clips_csv)"
}

eval_stage() {
  local ck n up0 up1 w mo s out
  ck="$(ckpt_of)"
  n="$(iter_of "$ck")"
  [ "$n" -ge "$TARGET_ITER" ] || die "ckpt 只到 iter $n（< $TARGET_ITER），训练没跑完；先跑 train"
  say "LAB30 ckpt: $ck（iter $n，sha $(sha256sum "$ck" | cut -d' ' -f1)）"
  say "种子: $SEEDS；窗口: train heldout unseen w000 w020 w040 w060 w080 w100"
  up0=$(cut -d' ' -f1 /proc/uptime)
  for w in train heldout unseen w000 w020 w040 w060 w080 w100; do
    mo="$(motion_of "$w")"
    [ -f "$mo" ] || die "缺窗口数据 $mo"
    for s in $SEEDS; do
      out="$RUN/eval/lab30/$w/seed$s"
      if [ -f "$out/summary.json" ] && [ "$FORCE" != "1" ]; then
        say "skip lab30/$w/seed$s（已有 summary.json）"
        continue
      fi
      mkdir -p "$out"
      say "lab30/$w/seed$s"
      MUJOCO_GL=egl "$PY" scripts/eval_tracking.py \
        --checkpoint-file "$ck" --motion-file "$mo" --seed "$s" --out "$out" \
        > "$RUN/eval/lab30/$w/seed$s.log" 2>&1 || echo "[ERR] lab30/$w/seed$s 失败"
    done
  done
  up1=$(cut -d' ' -f1 /proc/uptime)
  say "评估墙钟（/proc/uptime）：$(awk -v a="$up0" -v b="$up1" 'BEGIN{printf "%.0f", b-a}') s"
}

report_stage() {
  "$PY" scripts/lab30_report.py --run "$RUN" --b28 "$B28" --b27 "$B27" --dropped "$DROPPED" --figure \
    --title "LAB30 leave-two-windows-out: train 5 clips, test the 2 dropped dance1 windows"
}

show_stage() {
  [ -f "$RUN/lab30_loo.md" ] || die "还没有 $RUN/lab30_loo.md，先跑 report"
  cat "$RUN/lab30_loo.md"
}

cmd="$1"
case "$cmd" in
  build)  build_stage ;;
  train)  train_stage ;;
  eval)   eval_stage ;;
  report) report_stage ;;
  show)   show_stage ;;
  *) die "用法：bash scripts/lab30_loo.sh build|train|eval|report|show" ;;
esac

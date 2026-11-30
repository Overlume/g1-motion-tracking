#!/bin/bash
# LAB33：误差预算完成度（QC / TTFB）重算。零训练，只读已有 eval 的 metrics.csv。
set -euo pipefail
cd "$(dirname "$0")/.."
RUN="${RUN:-runs/20261130-002-lab33-quality}"
PY="${PY:-environment/.venv/bin/python}"
SPEC="${SPEC:-}"

readme() {
cat > "$RUN/README.md" <<EOF
# LAB33 误差预算完成度（QC@20 cm）

- 目的：用已有 rollout 的逐帧误差，量化「完成度 0.999 但精度 2–3 倍」到底差多少；不训练、不用 GPU。
- 定义：QC@X = 20 s 片段内 MPKPE 与 root_err 同时 <= X cm 的步数 / 1000；TTFB@X = 首次越界时间；默认 X = 20，另报 15 / 25。
- 臂：M4 / LAB27 / near / far / LAB30 / two（w040 × 种子 101–110）；自检：two@s80_120、near@w020。
- 预注册判据：(A) 3 段臂 QC >= 0.90；(B) 0.60–0.90；(C) 有臂 < 0.60；(X) 自检窗 < 0.95。
- 命令：`bash scripts/lab33_run.sh analyze`（本 README 由脚本生成）。
- 结果：（跑完填）
EOF
}

case "${1:-}" in
  analyze)
    mkdir -p "$RUN"
    [ -f "$RUN/README.md" ] || readme
    if [ -n "$SPEC" ]; then
      "$PY" scripts/lab33_quality.py --spec "$SPEC" --out "$RUN"
    else
      "$PY" scripts/lab33_quality.py --out "$RUN"
    fi
    echo
    echo "[lab33] 输出：$RUN/lab33_quality.md|json"
    echo "[lab33] 下一步：读表 -> 填 README 的「结果」，把 md 与 README 交回"
    ;;
  status)
    echo "[lab33] RUN=$RUN"
    ls -la "$RUN" 2>/dev/null || echo "(还没有 run 目录，先跑 analyze)"
    if [ -f "$RUN/lab33_quality.md" ]; then
      echo
      sed -n "/## 3. 判定/,+3p" "$RUN/lab33_quality.md"
    fi
    ;;
  show)
    sed -n "1,60p" "$RUN/lab33_quality.md"
    ;;
  *)
    echo "用法：bash scripts/lab33_run.sh analyze|status|show"
    exit 2
    ;;
esac

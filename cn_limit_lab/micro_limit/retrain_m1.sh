#!/usr/bin/env bash
# Micro-Cap M1 Focal Live-Fold Retrain Entrypoint (GPU-safe: Local CUDA -> win-gpu -> Colab Auto GPU).
#
# Policy:
#   1. Local CUDA GPU -> train directly with `--local-gpu` & refresh M1 live signals.
#   2. Remote `win-gpu` SSH (5s BatchMode check, unless `--colab` or `CBQ_PREFER_COLAB=1`) ->
#      build compact bundle locally, upload to win-gpu, train on RTX 4070 Ti SUPER, pull verified
#      weights + live_meta.json into ${CBQ_HUB_V2_ROOT:-$HOME/.qlib/hub_v2}/models/micro_m1_focal_live/.
#   3. Unattended Colab GPU (`L4 -> T4 -> A100` via `colab_auto_runtime`) -> auto-provision, train,
#      pull verified weights + live_meta.json, and auto-delete Colab runtime in `finally:`.
#   4. Never silently peg local Mac CPU unless `--allow-cpu` is explicitly passed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

PREFER_COLAB="${CBQ_PREFER_COLAB:-1}"
ALLOW_CPU=0
DRY_RUN=0
GPU_ORDER="${CBQ_COLAB_GPU_ORDER:-L4,T4,A100}"
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: retrain_m1.sh [OPTIONS]
  --colab            Train directly on auto-provisioned Colab GPU (default)
  --win-gpu          Explicitly probe and use remote win-gpu SSH host instead of Colab
  --gpu-order ORDER  Colab GPU fallback order (default: L4,T4,A100)
  --allow-cpu        Explicitly allow local CPU fallback if no GPU is available
  --dry-run          Print resolved backend & dynamic cutoffs without training
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --colab) PREFER_COLAB=1; shift ;;
    --win-gpu) PREFER_COLAB=0; shift ;;
    --allow-cpu) ALLOW_CPU=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --gpu-order) GPU_ORDER="${2:-L4,T4,A100}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ -n "${QLIB_PYTHON:-}" && -x "$QLIB_PYTHON" ]]; then
  PYTHON="$QLIB_PYTHON"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PYTHON="$REPO_ROOT/.venv/bin/python"
elif [[ -x "$HOME/code/qlib/.venv/bin/python" ]]; then
  PYTHON="$HOME/code/qlib/.venv/bin/python"
else
  echo "Error: 未找到 Qlib .venv Python 环境" >&2
  exit 1
fi

export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

HUB_ROOT="${CBQ_HUB_V2_ROOT:-$HOME/.qlib/hub_v2}"
MODELS_DIR="$HUB_ROOT/models/micro_m1_focal_live"

refresh_live_signals() {
  echo "[retrain_m1] 正在刷新 M1 实时选股合约 (micro_m1_focal_k6_etf)..."
  "$PYTHON" -u -m cn_limit_lab.live_signals \
    --strategy micro_m1_focal_k6_etf \
    --hub-root "$HUB_ROOT" \
    --skip-backtest
  echo "[retrain_m1] 正在同步刷新共享底座的 M2 MicroSoft 实时选股合约 (micro_m2_microsoft_k6_etf)..."
  local m2_dir="$HUB_ROOT/live_picks/micro_m2_microsoft_k6_etf"
  local m2_hist_args=()
  local m2_csv_count=0
  if [[ -d "$m2_dir" ]]; then
    m2_csv_count=$(find "$m2_dir" -maxdepth 1 -name 'picks_*.csv' | wc -l | tr -d ' ')
  fi
  if [[ "$m2_csv_count" -lt 60 ]]; then
    m2_hist_args=(--history-days 260)
  fi
  if [[ "${CBQ_RETRAIN_STRATEGY:-}" == "micro_m2_microsoft_k6_etf" ]]; then
    "$PYTHON" -u -m cn_limit_lab.live_signals \
      --strategy micro_m2_microsoft_k6_etf \
      --hub-root "$HUB_ROOT" \
      "${m2_hist_args[@]}" \
      --skip-backtest
  else
    "$PYTHON" -u -m cn_limit_lab.live_signals \
      --strategy micro_m2_microsoft_k6_etf \
      --hub-root "$HUB_ROOT" \
      "${m2_hist_args[@]}" \
      --skip-backtest || echo "[retrain_m1][WARN] M2 MicroSoft 实时合约刷新失败（不影响 M1 已更新）" >&2
  fi
}

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[retrain_m1] DRY-RUN (prefer_colab=$PREFER_COLAB, gpu_order=$GPU_ORDER, hub_root=$HUB_ROOT)"
  "$PYTHON" -u "$SCRIPT_DIR/export_live_m1_on_colab.py" --hub-root "$HUB_ROOT" --out-dir "$MODELS_DIR" --dry-run
  exit 0
fi

# 1) Local CUDA GPU check
if [[ "$PREFER_COLAB" != "1" ]] && "$PYTHON" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "[retrain_m1] 检测到本机 CUDA GPU，开始训练 M1 Live Fold..."
  "$PYTHON" -u "$SCRIPT_DIR/export_live_m1_on_colab.py" \
    --local-gpu \
    --backend-label local-cuda \
    --hub-root "$HUB_ROOT" \
    --out-dir "$MODELS_DIR" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  refresh_live_signals
  exit 0
fi

# 2) Remote win-gpu SSH check (5s BatchMode timeout)
if [[ "$PREFER_COLAB" != "1" && "${CBQ_DISABLE_REMOTE_GPU:-0}" != "1" ]] && \
   ssh -o BatchMode=yes -o ConnectTimeout=5 win-gpu "nvidia-smi -L >/dev/null 2>&1" 2>/dev/null; then
  echo "[retrain_m1] 检测到远程 win-gpu (CUDA) 可达，通过 SSH 调度 M1 Live Fold 训练..."
  REMOTE_TMP="~/code/qlib/.m1_live_retrain_tmp"
  LOCAL_STAGE_DIR="$(mktemp -d)"
  _cleanup_m1() {
    rm -rf "$LOCAL_STAGE_DIR"
    ssh -o BatchMode=yes -o ConnectTimeout=5 win-gpu "rm -rf $REMOTE_TMP" >/dev/null 2>&1 || true
  }
  trap _cleanup_m1 EXIT

  "$PYTHON" -u "$SCRIPT_DIR/export_live_m1_on_colab.py" \
    --hub-root "$HUB_ROOT" \
    --build-bundle-only "$LOCAL_STAGE_DIR/m1_bundle.zlib"

  ssh -o BatchMode=yes win-gpu "rm -rf $REMOTE_TMP && mkdir -p $REMOTE_TMP/out"
  scp -q -o BatchMode=yes \
    "$LOCAL_STAGE_DIR/m1_bundle.zlib" \
    "$SCRIPT_DIR/export_live_m1_on_colab.py" \
    "win-gpu:$REMOTE_TMP/"

  ssh -o BatchMode=yes win-gpu \
    "cd ~/code/qlib && KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 .venv/bin/python -u $REMOTE_TMP/export_live_m1_on_colab.py --local-gpu --backend-label win-gpu --bundle-path $REMOTE_TMP/m1_bundle.zlib --out-dir $REMOTE_TMP/out --skip-local-smoke && tar -czf $REMOTE_TMP/m1_live_models.tar.gz -C $REMOTE_TMP/out ."

  scp -q -o BatchMode=yes "win-gpu:$REMOTE_TMP/m1_live_models.tar.gz" "$LOCAL_STAGE_DIR/m1_live_models.tar.gz"
  mkdir -p "$LOCAL_STAGE_DIR/extracted"
  tar -xzf "$LOCAL_STAGE_DIR/m1_live_models.tar.gz" -C "$LOCAL_STAGE_DIR/extracted"
  if [[ ! -f "$LOCAL_STAGE_DIR/extracted/live_meta.json" ]]; then
    echo "[retrain_m1] ERROR: 远端产物校验失败，缺少 live_meta.json。" >&2
    exit 1
  fi
  mkdir -p "$MODELS_DIR"
  for src_file in "$LOCAL_STAGE_DIR/extracted"/*; do
    [[ -f "$src_file" ]] || continue
    fname="$(basename "$src_file")"
    [[ "$fname" == "live_meta.json" ]] && continue
    cp -p "$src_file" "$MODELS_DIR/.${fname}.tmp.$$"
    mv -f "$MODELS_DIR/.${fname}.tmp.$$" "$MODELS_DIR/$fname"
  done
  cp -p "$LOCAL_STAGE_DIR/extracted/live_meta.json" "$MODELS_DIR/.live_meta.json.tmp.$$"
  mv -f "$MODELS_DIR/.live_meta.json.tmp.$$" "$MODELS_DIR/live_meta.json"
  "$PYTHON" -u "$SCRIPT_DIR/export_live_m1_on_colab.py" --hub-root "$HUB_ROOT" --out-dir "$MODELS_DIR" --verify-only
  refresh_live_signals
  exit 0
fi

# 3) Unattended Colab GPU (auto-provision L4 -> T4 -> A100 & guaranteed auto-delete)
if [[ "${CBQ_DISABLE_COLAB_GPU:-0}" != "1" ]] && \
   "$PYTHON" -m cn_data_hub.v2.colab_auto_runtime --check-config >/dev/null 2>&1; then
  echo "[retrain_m1] 调度 Colab GPU 自动重训 M1（order=$GPU_ORDER，完成后自动释放运行时）..."
  "$PYTHON" -u "$SCRIPT_DIR/export_live_m1_on_colab.py" \
    --colab-auto \
    --gpu-order "$GPU_ORDER" \
    --backend-label colab-gpu \
    --hub-root "$HUB_ROOT" \
    --out-dir "$MODELS_DIR" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  refresh_live_signals
  exit 0
fi

# 4) Explicit CPU override only
if [[ "$ALLOW_CPU" == "1" ]]; then
  echo "[retrain_m1] 已显式指定 --allow-cpu，开始本机 CPU 训练..."
  "$PYTHON" -u "$SCRIPT_DIR/export_live_m1_on_colab.py" \
    --local-gpu \
    --backend-label local-cpu \
    --hub-root "$HUB_ROOT" \
    --out-dir "$MODELS_DIR" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  refresh_live_signals
  exit 0
fi

echo "[retrain_m1] ERROR: 未检测到可用 CUDA GPU（本机无 CUDA、win-gpu 不可达且 Colab 自动凭证未就绪）。" >&2
echo "[retrain_m1] 禁止在本地 Mac CPU 静默重训 M1 模型；请开启 win-gpu 或登录 Colab 面板（强制 CPU 请加 --allow-cpu）。" >&2
exit 2

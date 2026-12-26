#!/usr/bin/env bash
# STAR C3 Catalyst Live-Fold Retrain Entrypoint (GPU-safe: Local CUDA -> win-gpu -> Colab Auto GPU).
#
# Policy:
#   1. Local CUDA GPU -> run star_picker/retrain.py --local & refresh C3 live signals.
#   2. Remote `win-gpu` SSH (5s BatchMode check, unless `--colab` or `CBQ_PREFER_COLAB=1`) ->
#      train LGB + tr_5d on win-gpu, pull verified weights + model_meta.json into ~/.qlib/models/star_picker/.
#   3. Unattended Colab GPU (`L4 -> T4 -> A100` via `colab_auto_runtime`) -> auto-provision, train,
#      pull verified weights + model_meta.json, and auto-delete Colab runtime in `finally:`.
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
Usage: retrain_c3.sh [OPTIONS]
  --colab            Train directly on auto-provisioned Colab GPU (default)
  --win-gpu          Explicitly probe and use remote win-gpu SSH host instead of Colab
  --gpu-order ORDER  Colab GPU fallback order (default: L4,T4,A100)
  --allow-cpu        Explicitly allow local CPU fallback if no GPU is available
  --dry-run          Print strict splits without training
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

HUB_ROOT="${CBQ_HUB_V2_ROOT:-$HOME/.qlib/hub_v2}"
MODELS_DIR="${CBQ_STAR_MODELS_DIR:-$HOME/.qlib/models/star_picker}"

refresh_live_signals() {
  echo "[retrain_c3] 正在刷新 C3 实时选股合约 (star_c3_k6_catalyst_etf)..."
  PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -u -m cn_limit_lab.live_signals \
    --strategy star_c3_k6_catalyst_etf \
    --hub-root "$HUB_ROOT" \
    --skip-backtest
}

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[retrain_c3] DRY-RUN (prefer_colab=$PREFER_COLAB, gpu_order=$GPU_ORDER, models_dir=$MODELS_DIR)"
  "$PYTHON" -u "$REPO_ROOT/star_picker/retrain.py" --out-dir "$MODELS_DIR" --dry-run
  exit 0
fi

# 1) Local CUDA GPU check
if [[ "$PREFER_COLAB" != "1" ]] && "$PYTHON" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "[retrain_c3] 检测到本机 CUDA GPU，开始训练 STAR C3 模型..."
  "$PYTHON" -u "$REPO_ROOT/star_picker/retrain.py" \
    --local \
    --backend-label local-cuda \
    --out-dir "$MODELS_DIR" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  refresh_live_signals
  exit 0
fi

# 2) Remote win-gpu SSH check (5s BatchMode timeout + freshness gate on cn_data_full)
if [[ "$PREFER_COLAB" != "1" && "${CBQ_DISABLE_REMOTE_GPU:-0}" != "1" ]] && \
   ssh -o BatchMode=yes -o ConnectTimeout=5 win-gpu "nvidia-smi -L >/dev/null 2>&1" 2>/dev/null; then
  LOCAL_CAL_MAX="$(tail -n 1 "$HOME/.qlib/qlib_data/cn_data_full/calendars/day.txt" 2>/dev/null | tr -d '\r\n' || true)"
  REMOTE_CAL_MAX="$(ssh -o BatchMode=yes -o ConnectTimeout=5 win-gpu "tail -n 1 ~/.qlib/qlib_data/cn_data_full/calendars/day.txt 2>/dev/null | tr -d '\r\n'" 2>/dev/null || true)"
  if [[ -n "$LOCAL_CAL_MAX" && -n "$REMOTE_CAL_MAX" && ! "$REMOTE_CAL_MAX" < "$LOCAL_CAL_MAX" ]]; then
    echo "[retrain_c3] 检测到远程 win-gpu (CUDA) 可达且数据最新 ($REMOTE_CAL_MAX >= $LOCAL_CAL_MAX)，通过 SSH 调度 STAR C3 完整重训..."
    REMOTE_TMP="~/code/qlib/.star_c3_retrain_tmp"
    LOCAL_STAGE_DIR="$(mktemp -d)"
    _cleanup_c3() {
      rm -rf "$LOCAL_STAGE_DIR"
      ssh -o BatchMode=yes -o ConnectTimeout=5 win-gpu "rm -rf $REMOTE_TMP" >/dev/null 2>&1 || true
    }
    trap _cleanup_c3 EXIT

    ssh -o BatchMode=yes win-gpu "rm -rf $REMOTE_TMP && mkdir -p $REMOTE_TMP/out"
    scp -q -o BatchMode=yes \
      "$REPO_ROOT/star_picker/retrain.py" \
      "win-gpu:$REMOTE_TMP/retrain.py"

    ssh -o BatchMode=yes win-gpu \
      "cd ~/code/qlib && KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 .venv/bin/python -u $REMOTE_TMP/retrain.py --local --backend-label win-gpu --n-jobs 8 --out-dir $REMOTE_TMP/out && tar -czf $REMOTE_TMP/star_models.tar.gz -C $REMOTE_TMP/out ."

    scp -q -o BatchMode=yes "win-gpu:$REMOTE_TMP/star_models.tar.gz" "$LOCAL_STAGE_DIR/star_models.tar.gz"
    mkdir -p "$LOCAL_STAGE_DIR/extracted"
    tar -xzf "$LOCAL_STAGE_DIR/star_models.tar.gz" -C "$LOCAL_STAGE_DIR/extracted"
    if [[ ! -f "$LOCAL_STAGE_DIR/extracted/model_meta.json" ]]; then
      echo "[retrain_c3] ERROR: 远端产物校验失败，缺少 model_meta.json。" >&2
      exit 1
    fi
    mkdir -p "$MODELS_DIR"
    for src_file in "$LOCAL_STAGE_DIR/extracted"/*; do
      [[ -f "$src_file" ]] || continue
      fname="$(basename "$src_file")"
      [[ "$fname" == "model_meta.json" ]] && continue
      cp -p "$src_file" "$MODELS_DIR/.${fname}.tmp.$$"
      mv -f "$MODELS_DIR/.${fname}.tmp.$$" "$MODELS_DIR/$fname"
    done
    cp -p "$LOCAL_STAGE_DIR/extracted/model_meta.json" "$MODELS_DIR/.model_meta.json.tmp.$$"
    mv -f "$MODELS_DIR/.model_meta.json.tmp.$$" "$MODELS_DIR/model_meta.json"
    refresh_live_signals
    exit 0
  else
    echo "[retrain_c3] 远程 win-gpu 的 cn_data_full 滞后或缺失 (remote=${REMOTE_CAL_MAX:-none} < local=${LOCAL_CAL_MAX:-none})，跳过 win-gpu 并回落到 Colab GPU 使用本机最新数据重训。"
  fi
fi

# 3) Unattended Colab GPU (auto-provision L4 -> T4 -> A100 & guaranteed auto-delete)
if [[ "${CBQ_DISABLE_COLAB_GPU:-0}" != "1" ]] && \
   PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -m cn_data_hub.v2.colab_auto_runtime --check-config >/dev/null 2>&1; then
  echo "[retrain_c3] 调度 Colab GPU 自动重训 STAR C3（order=$GPU_ORDER，完成后自动释放运行时）..."
  "$PYTHON" -u "$REPO_ROOT/star_picker/retrain.py" \
    --colab-auto \
    --gpu-order "$GPU_ORDER" \
    --backend-label colab-gpu \
    --out-dir "$MODELS_DIR" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  refresh_live_signals
  exit 0
fi

# 4) Explicit CPU override only
if [[ "$ALLOW_CPU" == "1" ]]; then
  echo "[retrain_c3] 已显式指定 --allow-cpu，开始本机 CPU 训练..."
  "$PYTHON" -u "$REPO_ROOT/star_picker/retrain.py" \
    --local --allow-cpu \
    --backend-label local-cpu \
    --out-dir "$MODELS_DIR" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  refresh_live_signals
  exit 0
fi

echo "[retrain_c3] ERROR: 未检测到可用 CUDA GPU（本机无 CUDA、win-gpu 不可达且 Colab 自动凭证未就绪）。" >&2
echo "[retrain_c3] 禁止在本地 Mac CPU 静默重训 STAR C3 模型；请开启 win-gpu 或登录 Colab 面板（强制 CPU 请加 --allow-cpu）。" >&2
exit 2

#!/usr/bin/env bash
# CSI 300 V3 Live-Fold Retrain Entrypoint (GPU-safe: Local CUDA -> win-gpu -> Colab Auto GPU).
#
# Policy:
#   1. If local CUDA GPU is available (and not --colab) -> train single live fold locally on CUDA & refresh live signals.
#   2. Else if remote `win-gpu` SSH host with NVIDIA GPU is reachable (and not --colab / CBQ_PREFER_COLAB=1) ->
#      sync bundle & train on `win-gpu`, pull weights back into ~/.qlib/csi300_v2_models/, and run local `--infer`.
#   3. Else if unattended Colab GPU is available -> auto-provision L4/T4/A100 via `colab_auto_runtime`,
#      train on Colab GPU, pull verified weights + v3_live_meta.json, auto-delete runtime in `finally:`, and run `--infer`.
#   4. Else unless `--allow-cpu` is explicitly passed -> FAIL LOUDLY (exit 2) so automated jobs
#      NEVER silently peg local Mac CPU.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PREFER_COLAB="${CBQ_PREFER_COLAB:-1}"
ALLOW_CPU=0
DRY_RUN=0
GPU_ORDER="${CBQ_COLAB_GPU_ORDER:-L4,T4,A100}"
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: retrain_v3.sh [OPTIONS]
  --colab            Train directly on auto-provisioned Colab GPU (default)
  --win-gpu          Explicitly probe and use remote win-gpu SSH host instead of Colab
  --gpu-order ORDER  Colab GPU fallback order (default: L4,T4,A100)
  --allow-cpu        Explicitly allow local CPU fallback if no GPU is available
  --dry-run          Print readiness & required cache status without training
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

DATA_DIR="${CBQ_QLIB_V3_CACHE_DIR:-$HOME/.qlib/csi300_v2_cache}"
MODELS_DIR="${CBQ_QLIB_V3_MODELS_DIR:-$HOME/.qlib/csi300_v2_models}"

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[retrain_v3] DRY-RUN (prefer_colab=$PREFER_COLAB, gpu_order=$GPU_ORDER, cache_dir=$DATA_DIR, models_dir=$MODELS_DIR)"
  "$PYTHON" -u "$SCRIPT_DIR/run_v3_live_on_colab.py" --cache-dir "$DATA_DIR" --models-dir "$MODELS_DIR" --gpu-order "$GPU_ORDER" --dry-run
  exit 0
fi

# 1) Local CUDA GPU check
if [[ "$PREFER_COLAB" != "1" ]] && "$PYTHON" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "[retrain_v3] 检测到本机 CUDA GPU，开始训练 CSI 300 V3 Live Fold..."
  "$PYTHON" -u "$SCRIPT_DIR/export_v3_live.py" \
    --train-live-fold \
    --cache-dir "$DATA_DIR" \
    --models-dir "$MODELS_DIR" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  echo "[retrain_v3] 正在刷新 V3 实时信号合约..."
  "$PYTHON" -u "$SCRIPT_DIR/export_v3_live.py" --infer --cache-dir "$DATA_DIR" --models-dir "$MODELS_DIR"
  exit 0
fi

# 2) Remote win-gpu SSH check (non-interactive, 5s timeout)
if [[ "$PREFER_COLAB" != "1" && "${CBQ_DISABLE_REMOTE_GPU:-0}" != "1" ]] && ssh -o BatchMode=yes -o ConnectTimeout=5 win-gpu "nvidia-smi -L >/dev/null 2>&1" 2>/dev/null; then
  echo "[retrain_v3] 检测到远程 win-gpu (CUDA) 可达，通过 SSH 调度 V3 Live Fold 训练..."
  REMOTE_TMP="~/code/qlib/.v3_live_retrain_tmp"
  LOCAL_STAGE_DIR="$(mktemp -d)"
  SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3)
  _cleanup_remote_and_stage() {
    rm -rf "$LOCAL_STAGE_DIR"
    ssh "${SSH_OPTS[@]}" win-gpu "rm -rf $REMOTE_TMP" >/dev/null 2>&1 || true
  }
  trap _cleanup_remote_and_stage EXIT

  EXTRA_QUOTED=""
  if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    for a in "${EXTRA_ARGS[@]}"; do
      EXTRA_QUOTED+=" $(printf '%q' "$a")"
    done
  fi

  ssh "${SSH_OPTS[@]}" win-gpu "rm -rf $REMOTE_TMP && mkdir -p $REMOTE_TMP/data $REMOTE_TMP/out $REMOTE_TMP/code/csi300_v2"
  scp -q "${SSH_OPTS[@]}" "$SCRIPT_DIR"/*.py "win-gpu:$REMOTE_TMP/code/csi300_v2/"
  scp -q "${SSH_OPTS[@]}" \
    "$DATA_DIR/csi300_v2_dataset.parquet" \
    "$DATA_DIR/csi300_v2_meta.json" \
    "$DATA_DIR/csi300_v3_extra_features.parquet" \
    "$DATA_DIR/csi300_v3_meta.json" \
    "$DATA_DIR/benchmark_regime.parquet" \
    "win-gpu:$REMOTE_TMP/data/"
  ssh "${SSH_OPTS[@]}" win-gpu "cd ~/code/qlib && PYTHONPATH=$REMOTE_TMP/code:~/code/qlib KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 .venv/bin/python -u $REMOTE_TMP/code/csi300_v2/export_v3_live.py --train-live-fold --cache-dir $REMOTE_TMP/data --models-dir $REMOTE_TMP/out${EXTRA_QUOTED} && tar -czf $REMOTE_TMP/v3_live_models.tar.gz -C $REMOTE_TMP/out ."
  scp -q "${SSH_OPTS[@]}" "win-gpu:$REMOTE_TMP/v3_live_models.tar.gz" "$LOCAL_STAGE_DIR/v3_live_models.tar.gz"
  mkdir -p "$LOCAL_STAGE_DIR/extracted"
  tar -xzf "$LOCAL_STAGE_DIR/v3_live_models.tar.gz" -C "$LOCAL_STAGE_DIR/extracted"
  if [[ ! -f "$LOCAL_STAGE_DIR/extracted/v3_live_meta.json" ]]; then
    echo "[retrain_v3] ERROR: 远端产物校验失败，缺少 v3_live_meta.json，已中止覆盖本地模型目录。" >&2
    exit 1
  fi
  mkdir -p "$MODELS_DIR"
  for src_file in "$LOCAL_STAGE_DIR/extracted"/*; do
    [[ -f "$src_file" ]] || continue
    fname="$(basename "$src_file")"
    [[ "$fname" == "v3_live_meta.json" ]] && continue
    cp -p "$src_file" "$MODELS_DIR/.${fname}.tmp.$$"
    mv -f "$MODELS_DIR/.${fname}.tmp.$$" "$MODELS_DIR/$fname"
  done
  cp -p "$LOCAL_STAGE_DIR/extracted/v3_live_meta.json" "$MODELS_DIR/.v3_live_meta.json.tmp.$$"
  mv -f "$MODELS_DIR/.v3_live_meta.json.tmp.$$" "$MODELS_DIR/v3_live_meta.json"
  echo "[retrain_v3] 已校验并拉回新权重至 $MODELS_DIR，正在刷新本地 V3 实时信号合约..."
  "$PYTHON" -u "$SCRIPT_DIR/export_v3_live.py" --infer --cache-dir "$DATA_DIR" --models-dir "$MODELS_DIR"
  exit 0
fi

# 3) Unattended Colab GPU (auto-provision L4 -> T4 -> A100 & guaranteed auto-delete)
if [[ "${CBQ_DISABLE_COLAB_GPU:-0}" != "1" ]] && \
   "$PYTHON" -m cn_data_hub.v2.colab_auto_runtime --check-config >/dev/null 2>&1; then
  echo "[retrain_v3] 调度 Colab GPU 自动重训 CSI 300 V3（order=$GPU_ORDER，完成后自动释放运行时）..."
  "$PYTHON" -u "$SCRIPT_DIR/run_v3_live_on_colab.py" \
    --cache-dir "$DATA_DIR" \
    --models-dir "$MODELS_DIR" \
    --gpu-order "$GPU_ORDER" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  echo "[retrain_v3] 已校验并拉回新权重至 $MODELS_DIR，正在刷新本地 V3 实时信号合约..."
  "$PYTHON" -u "$SCRIPT_DIR/export_v3_live.py" --infer --cache-dir "$DATA_DIR" --models-dir "$MODELS_DIR"
  exit 0
fi

# 4) Explicit CPU override only
if [[ "$ALLOW_CPU" == "1" ]]; then
  echo "[retrain_v3] 已显式指定 --allow-cpu，开始本机 CPU 训练（预计耗时较长）..."
  "$PYTHON" -u "$SCRIPT_DIR/export_v3_live.py" \
    --train-live-fold --allow-cpu \
    --cache-dir "$DATA_DIR" \
    --models-dir "$MODELS_DIR" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  "$PYTHON" -u "$SCRIPT_DIR/export_v3_live.py" --infer --cache-dir "$DATA_DIR" --models-dir "$MODELS_DIR"
  exit 0
fi

echo "[retrain_v3] ERROR: 未检测到可用 CUDA GPU（本机无 CUDA、win-gpu 不可达且 Colab 自动凭证未就绪）。" >&2
echo "[retrain_v3] 按算力安全规范禁止在本地 Mac CPU 静默重训 V3 深度模型（MasterV3 + GRUV3 × 3 seeds）。" >&2
echo "[retrain_v3] 请开启 win-gpu 或登录 Colab 面板（如确需强制本机 CPU，请手动附加 --allow-cpu）。" >&2
exit 2

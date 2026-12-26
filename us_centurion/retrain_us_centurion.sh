#!/usr/bin/env bash
# US Centurion Live-Fold Retrain Entrypoint (GPU-safe: Local CUDA -> win-gpu -> Colab Auto GPU).
#
# Policy:
#   1. Local CUDA GPU -> train live fold locally (--only-live-fold --dynamic-live-cutoff) & run 03_export_and_audit.py.
#   2. Remote `win-gpu` SSH (5s BatchMode check, unless `--colab` or `CBQ_PREFER_COLAB=1`) ->
#      upload compact bundle to win-gpu:$REMOTE_TMP, train on RTX 4070 Ti SUPER, pull verified
#      weights + centurion_live_meta.json into ~/.qlib/us_centurion_models/.
#   3. Unattended Colab GPU (`L4 -> T4 -> A100` via `colab_auto_runtime`) -> auto-provision, train,
#      pull verified weights & meta into ~/.qlib/us_centurion_models/, auto-delete runtime in `finally:`.
#   4. Never silently peg local Mac CPU unless `--allow-cpu` is explicitly passed.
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
Usage: retrain_us_centurion.sh [OPTIONS]
  --colab            Train directly on auto-provisioned Colab GPU (default)
  --win-gpu          Explicitly probe and use remote win-gpu SSH host instead of Colab
  --gpu-order ORDER  Colab GPU fallback order (default: L4,T4,A100)
  --allow-cpu        Explicitly allow local CPU fallback if no GPU is available
  --dry-run          Compute dynamic 5td/15td purge cutoffs and exit without training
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

CACHE_DIR="${CBQ_US_CENTURION_CACHE_DIR:-$HOME/.qlib/us_centurion_cache}"
MODELS_DIR="${CBQ_US_CENTURION_MODELS_DIR:-$HOME/.qlib/us_centurion_models}"
US_HUB_ROOT="${CBQ_US_HUB_ROOT:-$HOME/.qlib/us_hub_v1}"

DATA_DIR="$("$PYTHON" - "$CACHE_DIR" "$US_HUB_ROOT" <<'PY'
from pathlib import Path
import sys
from us_centurion.run_centurion_live_on_colab import resolve_centurion_data_dir
print(resolve_centurion_data_dir(Path(sys.argv[1]), Path(sys.argv[2])))
PY
)"

refresh_centurion_audit() {
  echo "[retrain_us_centurion] 正在刷新 US Centurion 实盘导出与审计..."
  "$PYTHON" -u "$SCRIPT_DIR/03_export_and_audit.py"
}

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[retrain_us_centurion] DRY-RUN (prefer_colab=$PREFER_COLAB, gpu_order=$GPU_ORDER, data_dir=$DATA_DIR, models_dir=$MODELS_DIR)"
  "$PYTHON" -u "$SCRIPT_DIR/02_train_centurion_colab.py" \
    --data-dir "$DATA_DIR" --models-dir "$MODELS_DIR" --only-live-fold --dynamic-live-cutoff --dry-run
  exit 0
fi

# 1) Local CUDA GPU check
if [[ "$PREFER_COLAB" != "1" ]] && "$PYTHON" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "[retrain_us_centurion] 检测到本机 CUDA GPU，开始训练 US Centurion Live Fold..."
  "$PYTHON" -u "$SCRIPT_DIR/02_train_centurion_colab.py" \
    --data-dir "$DATA_DIR" --out-dir "$CACHE_DIR" --models-dir "$MODELS_DIR" \
    --only-live-fold --dynamic-live-cutoff --backend-label local-cuda \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  refresh_centurion_audit
  exit 0
fi

# 2) Remote win-gpu SSH check (5s BatchMode timeout)
if [[ "$PREFER_COLAB" != "1" && "${CBQ_DISABLE_REMOTE_GPU:-0}" != "1" ]] && \
   ssh -o BatchMode=yes -o ConnectTimeout=5 win-gpu "nvidia-smi -L >/dev/null 2>&1" 2>/dev/null; then
  echo "[retrain_us_centurion] 检测到远程 win-gpu (CUDA) 可达，通过 SSH 调度 US Centurion 重训..."
  REMOTE_TMP="~/code/qlib/.us_centurion_retrain_tmp"
  LOCAL_STAGE_DIR="$(mktemp -d)"
  _cleanup_cent() {
    rm -rf "$LOCAL_STAGE_DIR"
    rm -f "$MODELS_DIR"/.*.tmp.$$ >/dev/null 2>&1 || true
    ssh -o BatchMode=yes -o ConnectTimeout=5 win-gpu "rm -rf $REMOTE_TMP" >/dev/null 2>&1 || true
  }
  trap _cleanup_cent EXIT

  "$PYTHON" -u "$SCRIPT_DIR/run_centurion_live_on_colab.py" \
    --cache-dir "$CACHE_DIR" --hub-root "$US_HUB_ROOT" \
    --build-bundle-only "$LOCAL_STAGE_DIR/cent_bundle.tar.gz"

  ssh -o BatchMode=yes win-gpu "rm -rf $REMOTE_TMP && mkdir -p $REMOTE_TMP/work $REMOTE_TMP/out"
  scp -q -o BatchMode=yes "$LOCAL_STAGE_DIR/cent_bundle.tar.gz" "win-gpu:$REMOTE_TMP/"
  ssh -o BatchMode=yes win-gpu \
    "cd ~/code/qlib && tar -xzf $REMOTE_TMP/cent_bundle.tar.gz -C $REMOTE_TMP/work && KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 .venv/bin/python -u $REMOTE_TMP/work/02_train_centurion_colab.py --data-dir $REMOTE_TMP/work/data --out-dir $REMOTE_TMP/work/data --models-dir $REMOTE_TMP/out --only-live-fold --dynamic-live-cutoff --backend-label win-gpu && tar -czf $REMOTE_TMP/centurion_models.tar.gz -C $REMOTE_TMP/out ."

  scp -q -o BatchMode=yes "win-gpu:$REMOTE_TMP/centurion_models.tar.gz" "$LOCAL_STAGE_DIR/centurion_models.tar.gz"
  mkdir -p "$LOCAL_STAGE_DIR/extracted"
  tar -xzf "$LOCAL_STAGE_DIR/centurion_models.tar.gz" -C "$LOCAL_STAGE_DIR/extracted"
  CENT_WEIGHT_FILES=(cat_0940.cbm lgb_0940.txt gate_0940_5s.pt cat_h5.cbm lgb_h5.txt)
  CENT_META_FILES=(centurion_live_meta.json)
  for req_f in "${CENT_WEIGHT_FILES[@]}" "${CENT_META_FILES[@]}"; do
    if [[ ! -s "$LOCAL_STAGE_DIR/extracted/$req_f" ]]; then
      echo "[retrain_us_centurion] ERROR: 远端产物校验失败，缺少或为空文件: $req_f" >&2
      exit 1
    fi
  done
  mkdir -p "$MODELS_DIR"
  for f in "${CENT_WEIGHT_FILES[@]}" "${CENT_META_FILES[@]}"; do
    cp -p "$LOCAL_STAGE_DIR/extracted/$f" "$MODELS_DIR/.${f}.tmp.$$"
    mv -f "$MODELS_DIR/.${f}.tmp.$$" "$MODELS_DIR/$f"
  done
  refresh_centurion_audit
  exit 0
fi

# 3) Unattended Colab GPU (auto-provision L4 -> T4 -> A100 & guaranteed auto-delete)
if [[ "${CBQ_DISABLE_COLAB_GPU:-0}" != "1" ]] && \
   "$PYTHON" -m cn_data_hub.v2.colab_auto_runtime --check-config >/dev/null 2>&1; then
  echo "[retrain_us_centurion] 调度 Colab GPU 自动重训 US Centurion（order=$GPU_ORDER，完成后自动释放运行时）..."
  "$PYTHON" -u "$SCRIPT_DIR/run_centurion_live_on_colab.py" \
    --cache-dir "$CACHE_DIR" --hub-root "$US_HUB_ROOT" --models-dir "$MODELS_DIR" \
    --gpu-order "$GPU_ORDER"
  refresh_centurion_audit
  exit 0
fi

# 4) Explicit CPU override only
if [[ "$ALLOW_CPU" == "1" ]]; then
  echo "[retrain_us_centurion] 已显式指定 --allow-cpu，开始本机 CPU 训练..."
  "$PYTHON" -u "$SCRIPT_DIR/02_train_centurion_colab.py" \
    --data-dir "$DATA_DIR" --out-dir "$CACHE_DIR" --models-dir "$MODELS_DIR" \
    --only-live-fold --dynamic-live-cutoff --backend-label local-cpu \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  refresh_centurion_audit
  exit 0
fi

echo "[retrain_us_centurion] ERROR: 未检测到可用 CUDA GPU（本机无 CUDA、win-gpu 不可达且 Colab 自动凭证未就绪）。" >&2
echo "[retrain_us_centurion] 禁止在本地 Mac CPU 静默重训 US Centurion；请开启 win-gpu 或登录 Colab 面板（强制 CPU 请加 --allow-cpu）。" >&2
exit 2

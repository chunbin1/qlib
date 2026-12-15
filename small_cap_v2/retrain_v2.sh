#!/usr/bin/env bash
# SmallCap V2 Live-Fold Retrain Entrypoint (GPU-safe per qlib/GEMINI.md).
#
# Policy:
#   1. If local CUDA GPU is available -> train single live fold locally on CUDA & refresh live picks/signals.
#   2. Else if remote `win-gpu` SSH host with NVIDIA GPU is reachable -> sync dataset & script to `win-gpu`,
#      train with `--use-gpu`, pull verified weights back into ~/.qlib/small_cap_v2_models/, and run
#      local CPU `--bootstrap-signals --infer --skip-fetch`.
#   3. Else unless `--allow-cpu` is explicitly passed -> FAIL LOUDLY (exit 2) so automated jobs
#      NEVER silently peg local Mac CPU; print exact Colab/win-gpu command.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

ALLOW_CPU=0
EXTRA_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--allow-cpu" ]]; then
    ALLOW_CPU=1
  else
    EXTRA_ARGS+=("$arg")
  fi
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
if [[ "$(uname -s)" == "Darwin" ]]; then
  export OMP_NUM_THREADS=1
fi

DATA_DIR="${CBQ_SMALL_CAP_V2_CACHE_DIR:-$HOME/.qlib/small_cap_v2_cache}"
MODELS_DIR="${CBQ_SMALL_CAP_V2_MODELS_DIR:-$HOME/.qlib/small_cap_v2_models}"

# 1) Local CUDA GPU check (no torch required — uses CatBoost CUDA probe or nvidia-smi)
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  echo "[retrain_v2] 检测到本机 CUDA GPU，开始训练 SmallCap V2 Live Fold (6 clean base42 models × 2 seeds)..."
  "$PYTHON" -u "$SCRIPT_DIR/export_v2_live.py" \
    --train-live-fold \
    --use-gpu \
    --data-dir "$DATA_DIR" \
    --models-dir "$MODELS_DIR" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  echo "[retrain_v2] 正在刷新 V2 实时信号与每日选股..."
  "$PYTHON" -u "$SCRIPT_DIR/export_v2_live.py" \
    --bootstrap-signals \
    --infer \
    --skip-fetch \
    --data-dir "$DATA_DIR" \
    --models-dir "$MODELS_DIR"
  exit 0
fi

# 2) Remote win-gpu SSH check (non-interactive, 5s timeout)
if [[ "${CBQ_DISABLE_REMOTE_GPU:-0}" != "1" ]] && ssh -o BatchMode=yes -o ConnectTimeout=5 win-gpu "nvidia-smi -L >/dev/null 2>&1" 2>/dev/null; then
  echo "[retrain_v2] 检测到远程 win-gpu (CUDA) 可达，通过 SSH 调度 SmallCap V2 Live Fold 训练..."
  REMOTE_TMP="~/code/qlib/.small_cap_v2_retrain_tmp"
  LOCAL_STAGE_DIR="$(mktemp -d)"
  _cleanup_remote_and_stage() {
    rm -rf "$LOCAL_STAGE_DIR"
    ssh -o BatchMode=yes -o ConnectTimeout=5 win-gpu "rm -rf $REMOTE_TMP" >/dev/null 2>&1 || true
  }
  trap _cleanup_remote_and_stage EXIT

  EXTRA_QUOTED=""
  if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    for a in "${EXTRA_ARGS[@]}"; do
      EXTRA_QUOTED+=" $(printf '%q' "$a")"
    done
  fi

  ssh -o BatchMode=yes win-gpu "rm -rf $REMOTE_TMP && mkdir -p $REMOTE_TMP/data $REMOTE_TMP/out ~/code/qlib/small_cap_v2"
  scp -q -o BatchMode=yes "$SCRIPT_DIR/export_v2_live.py" "win-gpu:~/code/qlib/small_cap_v2/export_v2_live.py"
  scp -q -o BatchMode=yes \
    "$DATA_DIR/small_cap_v2_dataset.parquet" \
    "$DATA_DIR/small_cap_v2_meta.json" \
    "win-gpu:$REMOTE_TMP/data/"

  ssh -o BatchMode=yes win-gpu \
    "cd ~/code/qlib && KMP_DUPLICATE_LIB_OK=TRUE .venv/bin/python -u small_cap_v2/export_v2_live.py --train-live-fold --use-gpu --data-dir $REMOTE_TMP/data --models-dir $REMOTE_TMP/out${EXTRA_QUOTED} && tar -czf $REMOTE_TMP/v2_live_models.tar.gz -C $REMOTE_TMP/out ."

  scp -q -o BatchMode=yes "win-gpu:$REMOTE_TMP/v2_live_models.tar.gz" "$LOCAL_STAGE_DIR/v2_live_models.tar.gz"
  mkdir -p "$LOCAL_STAGE_DIR/extracted"
  tar -xzf "$LOCAL_STAGE_DIR/v2_live_models.tar.gz" -C "$LOCAL_STAGE_DIR/extracted"
  if [[ ! -f "$LOCAL_STAGE_DIR/extracted/v2_live_meta.json" ]]; then
    echo "[retrain_v2] ERROR: 远端产物校验失败，缺少 v2_live_meta.json，已中止覆盖本地模型目录。" >&2
    exit 1
  fi
  mkdir -p "$MODELS_DIR"
  for src_file in "$LOCAL_STAGE_DIR/extracted"/*; do
    [[ -f "$src_file" ]] || continue
    fname="$(basename "$src_file")"
    if [[ "$fname" == "v2_live_meta.json" ]]; then
      continue
    fi
    tmp_dst="$MODELS_DIR/.${fname}.tmp.$$"
    cp -p "$src_file" "$tmp_dst"
    mv -f "$tmp_dst" "$MODELS_DIR/$fname"
  done
  tmp_meta="$MODELS_DIR/.v2_live_meta.json.tmp.$$"
  cp -p "$LOCAL_STAGE_DIR/extracted/v2_live_meta.json" "$tmp_meta"
  mv -f "$tmp_meta" "$MODELS_DIR/v2_live_meta.json"
  echo "[retrain_v2] 已原子校验并拉回新权重至 $MODELS_DIR，正在刷新本地 V2 信号与每日选股..."
  "$PYTHON" -u "$SCRIPT_DIR/export_v2_live.py" \
    --bootstrap-signals \
    --infer \
    --skip-fetch \
    --data-dir "$DATA_DIR" \
    --models-dir "$MODELS_DIR"
  exit 0
fi

# 3) Explicit CPU override only
if [[ "$ALLOW_CPU" == "1" ]]; then
  echo "[retrain_v2] 已显式指定 --allow-cpu，开始本机 CPU 训练（预计耗时较长）..."
  "$PYTHON" -u "$SCRIPT_DIR/export_v2_live.py" \
    --train-live-fold --allow-cpu \
    --data-dir "$DATA_DIR" \
    --models-dir "$MODELS_DIR" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  "$PYTHON" -u "$SCRIPT_DIR/export_v2_live.py" \
    --bootstrap-signals \
    --infer \
    --skip-fetch \
    --data-dir "$DATA_DIR" \
    --models-dir "$MODELS_DIR"
  exit 0
fi

echo "[retrain_v2] ERROR: 未检测到可用 CUDA GPU（本机无 CUDA 且远程 win-gpu 不可达）。" >&2
echo "[retrain_v2] 按 qlib/GEMINI.md 算力安全规范，禁止在本地 Mac CPU 静默重训 SmallCap V2 12-booster 模型集。" >&2
echo "[retrain_v2] 请开启 win-gpu 或在 Colab GPU 执行：python small_cap_v2/export_v2_live.py --train-live-fold --use-gpu --data-dir <data> --models-dir <out>（如确需强制本机 CPU，请手动附加 --allow-cpu）。" >&2
exit 2

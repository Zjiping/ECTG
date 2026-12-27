#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Usage: bash run.sh [all|ablation|main|diagnostics]
# Override, for example: DEVICE=3 SEEDS="0 1" bash run.sh ablation
STAGE="${1:-all}"
MODEL_PATH="${MODEL_PATH:-./LLM/}"
MODEL_PATH="${MODEL_PATH%/}/"
MODEL_NAME="${MODEL_NAME:-deepseek-7b}"
TEXT_ENCODER_PATH="${TEXT_ENCODER_PATH:-./bert}"
TYPE_EMBED_DIR="${TYPE_EMBED_DIR:-./embed}"
DEVICE="${DEVICE:-0}"
RUN_ROOT="${RUN_ROOT:-./result/supplement_current_embeddings}"
DIAG_SEED="${DIAG_SEED:-0}"
LOCAL_MAX_EVENTS="${LOCAL_MAX_EVENTS:-256}"
read -r -a SEED_LIST <<< "${SEEDS:-0 1 1037}"
DATASETS=(weather SCEDC music MIND)
ABLATION_DATASETS=(weather SCEDC)

case "$STAGE" in
  all|ablation|main|diagnostics) ;;
  *) echo "Usage: bash run.sh [all|ablation|main|diagnostics]" >&2; exit 2 ;;
esac
if (( ${#SEED_LIST[@]} == 0 )); then
  echo "SEEDS must contain at least one seed." >&2
  exit 2
fi

for path in "${MODEL_PATH}${MODEL_NAME}" "$TEXT_ENCODER_PATH" \
            "$TYPE_EMBED_DIR/type_embeddings.pt"; do
  if [[ ! -e "$path" ]]; then
    echo "Missing required input: $path" >&2
    exit 1
  fi
done
for dataset in "${DATASETS[@]}"; do
  for split in train dev test; do
    if [[ ! -f "data/${dataset}/${split}.pkl" ]]; then
      echo "Missing dataset split: data/${dataset}/${split}.pkl" >&2
      exit 1
    fi
  done
done

# Reject mixing checkpoints created with different code, embeddings, data,
# model location, or training config. The pretrained model contents must also
# remain unchanged at MODEL_PATH between runs.
mkdir -p "$RUN_ROOT"
manifest_tmp="$(mktemp)"
trap 'rm -f "$manifest_tmp"' EXIT
{
  printf 'MODEL_PATH=%s\nMODEL_NAME=%s\nTEXT_ENCODER_PATH=%s\nTYPE_EMBED_DIR=%s\n' \
    "$MODEL_PATH" "$MODEL_NAME" "$TEXT_ENCODER_PATH" "$TYPE_EMBED_DIR"
  python - "$TYPE_EMBED_DIR/type_embeddings.pt" <<'PY'
import hashlib
import sys
from pathlib import Path

paths = [Path(name) for name in (
    'main.py', 'runner.py', 'model.py', 'layer.py', 'dataset.py',
    'config.py', 'utils.py', 'config/model.yaml', 'config/dataset.yaml')]
paths.append(Path(sys.argv[1]))
paths += [Path('data') / name / f'{split}.pkl'
          for name in ('weather', 'SCEDC', 'music', 'MIND')
          for split in ('train', 'dev', 'test')]
for path in paths:
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    print(f'{digest.hexdigest()}  {path}')
PY
} > "$manifest_tmp"
if [[ -f "$RUN_ROOT/inputs.sha256.txt" ]]; then
  if ! cmp -s "$manifest_tmp" "$RUN_ROOT/inputs.sha256.txt"; then
    echo "Inputs differ from $RUN_ROOT/inputs.sha256.txt; choose a new RUN_ROOT." >&2
    exit 1
  fi
else
  cp "$manifest_tmp" "$RUN_ROOT/inputs.sha256.txt"
fi

run_train() {
  local dataset="$1" mode="$2" seed="$3"
  local out="${RUN_ROOT}/${dataset}_${mode}_s${seed}"
  if [[ -f "$out/.complete" && -f "$out/model_weights.pth" ]]; then
    echo "Already complete: $out"
    return
  fi
  mkdir -p "$out"
  echo "Training dataset=$dataset mode=$mode seed=$seed"
  python main.py -d "$dataset" \
    --model_path "$MODEL_PATH" --model_name "$MODEL_NAME" \
    --text_encoder_path "$TEXT_ENCODER_PATH" \
    --type_embeddings_path "$TYPE_EMBED_DIR" \
    --gate_mode "$mode" --seed "$seed" --gpu "$DEVICE" \
    --save_dir "$out" 2>&1 | tee "$out/console.log"
  if [[ ! -f "$out/model_weights.pth" ]]; then
    echo "Training returned without a checkpoint: $out" >&2
    exit 1
  fi
  touch "$out/.complete"
}

run_ablation() {
  # Complete 2 x 2: neither, history only, innovation only, both.
  for dataset in "${ABLATION_DATASETS[@]}"; do
    for seed in "${SEED_LIST[@]}"; do
      for mode in linear_scalar ct_history innovation_only full; do
        run_train "$dataset" "$mode" "$seed"
      done
    done
  done
}

run_main() {
  # Fair comparison with the original gate and a separately trained no-text model.
  for dataset in "${DATASETS[@]}"; do
    for seed in "${SEED_LIST[@]}"; do
      for mode in full linear_scalar no_text; do
        run_train "$dataset" "$mode" "$seed"
      done
    done
  done
}

run_diagnostics() {
  local diag_dir="${RUN_ROOT}/diagnostics"
  mkdir -p "$diag_dir"
  for dataset in "${DATASETS[@]}"; do
    for mode in full linear_scalar; do
      local train_dir="${RUN_ROOT}/${dataset}_${mode}_s${DIAG_SEED}"
      if [[ ! -f "$train_dir/.complete" ]]; then
        echo "Missing completed checkpoint for diagnostic: $train_dir" >&2
        exit 1
      fi
      local checkpoint="$train_dir/model_weights.pth"
      echo "Diagnosing dataset=$dataset mode=$mode seed=$DIAG_SEED"
      python diagnose_gates.py -d "$dataset" \
        --model_path "$MODEL_PATH" --model_name "$MODEL_NAME" \
        --text_encoder_path "$TEXT_ENCODER_PATH" \
        --type_embeddings_path "$TYPE_EMBED_DIR" \
        --gate_mode "$mode" --seed "$DIAG_SEED" --gpu "$DEVICE" \
        --load_model_path "$checkpoint" --output_dir "$diag_dir" \
        2>&1 | tee "$diag_dir/${dataset}_${mode}_console.log"
      python diagnose_local_text.py -d "$dataset" \
        --model_path "$MODEL_PATH" --model_name "$MODEL_NAME" \
        --text_encoder_path "$TEXT_ENCODER_PATH" \
        --type_embeddings_path "$TYPE_EMBED_DIR" \
        --gate_mode "$mode" --seed "$DIAG_SEED" --gpu "$DEVICE" \
        --load_model_path "$checkpoint" \
        --max_events "$LOCAL_MAX_EVENTS" --batch_size 8 \
        --output_path "$diag_dir/${dataset}_${mode}_local.json" \
        2>&1 | tee "$diag_dir/${dataset}_${mode}_local_console.log"
    done
  done
}

case "$STAGE" in
  all) run_ablation; run_main; run_diagnostics ;;
  ablation) run_ablation ;;
  main) run_main ;;
  diagnostics) run_diagnostics ;;
esac

#!/usr/bin/env bash
set -euo pipefail

# 在 ECTG 仓库根目录运行：bash run.sh
# MODEL_PATH、MODEL_NAME 和 DEVICE 与服务器上的实际配置保持一致。
MODEL_PATH="./LLM/"
MODEL_NAME="deepseek-7b"
DEVICE=0
BATCH_SIZE=16

# 新模型提交 581194c 的实验单独保存，不使用旧模型的检查点。
RESULT_DIR="./result/model_adjust_581194c"
DIAG_DIR="./diagnostics/model_adjust_581194c"

# 1. 四个数据集的完整 2×2 消融：每种模式用 seed 0、1、2 独立训练。
# linear_scalar   = 无连续时间历史、无文本新量（原单标量门控对照）。
# ct_history      = 仅增加连续时间历史。
# innovation_only = 仅增加文本新量。
# full            = 同时使用历史和新量。
# 所有模式都使用相同模型、数据、batch size 和种子，以比较 ACC 与 RMSE。
for ds in weather SCEDC music MIND; do
  for seed in 0 1 2; do
    for mode in full; do # linear_scalar ct_history innovation_only 
      save_dir="${RESULT_DIR}/${ds}_${mode}_s${seed}"

      # 已完整跑完的实验可跳过；若仅有部分文件则暂停，避免混合日志。
      if [[ -f "$save_dir/.complete" && -f "$save_dir/model_weights.pth" ]]; then
        echo "已完成，跳过：$save_dir"
        continue
      fi
      if [[ -e "$save_dir" ]]; then
        echo "发现未完成的实验目录，请检查后移走：$save_dir" >&2
        exit 1
      fi

      python main.py -d "$ds" \
        --model_path "$MODEL_PATH" \
        --model_name "$MODEL_NAME" \
        --gate_mode "$mode" \
        --seed "$seed" \
        --batch_size "$BATCH_SIZE" \
        --gpu "$DEVICE" \
        --save_dir "$save_dir"

      if [[ ! -f "$save_dir/model_weights.pth" ]]; then
        echo "训练结束但没有找到检查点：$save_dir" >&2
        exit 1
      fi
      touch "$save_dir/.complete"
    done
  done
done

# 2. 零重训诊断：按原 running.sh 的范围，只诊断 Full 模型。
# 每个数据集、每个种子读取本次训练的 Full 检查点，检查门控校准、
# 同文本跨上下文差异，以及文本打乱和缺失时的预测表现。
# 诊断不更新模型参数，因此这一段没有额外训练。
# 每个种子使用独立输出目录，避免 diagnose_gates.py 覆盖同名 JSON/PDF。
# for ds in weather SCEDC music MIND; do
#   for seed in 0 1 2; do
#     checkpoint="${RESULT_DIR}/${ds}_full_s${seed}/model_weights.pth"
#     if [[ ! -f "$checkpoint" ]]; then
#       echo "缺少诊断所需检查点：$checkpoint" >&2
#       exit 1
#     fi

#     python diagnose_gates.py -d "$ds" \
#       --model_path "$MODEL_PATH" \
#       --model_name "$MODEL_NAME" \
#       --gate_mode full \
#       --seed "$seed" \
#       --batch_size "$BATCH_SIZE" \
#       --gpu "$DEVICE" \
#       --load_model_path "$checkpoint" \
#       --output_dir "${DIAG_DIR}/s${seed}"
#   done
# done

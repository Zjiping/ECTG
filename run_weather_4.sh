#!/usr/bin/env bash
set -e

# 第一轮筛选实验：Weather、种子 0，完整的 2×2 消融，共 4 次训练。
# 四组共享同一数据、模型、配置和种子，只改变历史与文本新量模块。
MODEL_PATH="./LLM/"
MODEL_NAME="deepseek-7b"
DEVICE=3

# linear_scalar：原始单标量门控（无新增模块）。
# ct_history：仅增加连续时间历史编码器。
# innovation_only：仅增加文本新量提取。
# full：同时增加历史编码器和文本新量提取。
# 结果放入独立目录，不覆盖此前的 Full 实验。
for mode in innovation_only full; do # linear_scalar ct_history 
  python main.py -d weather \
    --model_path "$MODEL_PATH" \
    --model_name "$MODEL_NAME" \
    --gate_mode "$mode" \
    --seed 1 \
    --gpu "$DEVICE" \
    --save_dir ./result/pilot_weather_${mode}_s0
done

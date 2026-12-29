#!/usr/bin/env bash
set -e

# 与 running.sh 保持一致：在 ECTG 仓库根目录运行 bash run.sh。
MODEL_PATH="./LLM/"
MODEL_NAME="deepseek-7b"
DEVICE=0

# 这批实验使用了更新后的 type_embeddings.pt。结果名称加 recheck，
# 避免覆盖之前使用旧嵌入训练的 ./result/${ds}_full_s0 等检查点。
# 三个随机种子用于报告均值和波动；所有对照采用相同种子与配置。

# 1. 完整 2×2 消融：先在 Weather 和 SCEDC 上验证两个新增模块。
# linear_scalar   = 原始 ECTRG，既无连续时间历史，也无文本新量提取。
# ct_history      = 仅增加连续时间历史。
# innovation_only = 仅增加文本新量提取。
# full            = 同时增加两项。
# 这四组必须在相同数据、模型和种子下比较，才能判断每项改动的贡献。
for ds in weather SCEDC; do
  for seed in 0 1 1037; do
    for mode in linear_scalar ct_history innovation_only full; do
      python main.py -d "$ds" \
        --model_path "$MODEL_PATH" \
        --model_name "$MODEL_NAME" \
        --gate_mode "$mode" \
        --seed "$seed" \
        --gpu "$DEVICE" \
        --save_dir ./result/recheck_${ds}_${mode}_s${seed}
    done
  done
done

# # 2. 四数据集主表对照：比较 Full、原始门控与独立训练的无文本模型。
# # Weather 和 SCEDC 的 Full、linear_scalar 已在第 1 段跑过，这里不重复。
# # no_text 是单独训练的基线，不能用 Full 模型推理时关闭文本来代替。
# for ds in weather SCEDC; do
#   for seed in 0 1 1037; do
#     python main.py -d "$ds" \
#       --model_path "$MODEL_PATH" \
#       --model_name "$MODEL_NAME" \
#       --gate_mode no_text \
#       --seed "$seed" \
#       --gpu "$DEVICE" \
#       --save_dir ./result/recheck_${ds}_no_text_s${seed}
#   done
# done

# for ds in music MIND; do
#   for seed in 0 1 1037; do
#     for mode in linear_scalar full no_text; do
#       python main.py -d "$ds" \
#         --model_path "$MODEL_PATH" \
#         --model_name "$MODEL_NAME" \
#         --gate_mode "$mode" \
#         --seed "$seed" \
#         --gpu "$DEVICE" \
#         --save_dir ./result/recheck_${ds}_${mode}_s${seed}
#     done
#   done
# done

# # 3. 零重训诊断：对同一数据集的 Full 和原始门控施加相同的
# # 文本打乱、文本缺失，并查看门控与全序列无文本旁路收益的相关性。
# # 固定使用上面实际生成的 s0 检查点；输出保存在独立目录。
# for ds in weather SCEDC music MIND; do
#   for mode in full linear_scalar; do
#     python diagnose_gates.py -d "$ds" \
#       --model_path "$MODEL_PATH" \
#       --model_name "$MODEL_NAME" \
#       --gate_mode "$mode" \
#       --seed 0 \
#       --gpu "$DEVICE" \
#       --load_model_path ./result/recheck_${ds}_${mode}_s0/model_weights.pth \
#       --output_dir ./diagnostics/recheck
#   done
# done

# # 4. 局部文本诊断：只遮蔽当前位置的一条文本，保留此前的文本。
# # 与第 3 段“关闭整条序列的文本”相比，这里更适合判断当前位置门控
# # 是否与该位置文本带来的下一事件类型预测收益一致。
# # 每个数据集最多抽取 256 个事件；输出每个事件及汇总统计。
# for ds in weather SCEDC music MIND; do
#   for mode in full linear_scalar; do
#     python diagnose_local_text.py -d "$ds" \
#       --model_path "$MODEL_PATH" \
#       --model_name "$MODEL_NAME" \
#       --gate_mode "$mode" \
#       --seed 0 \
#       --gpu "$DEVICE" \
#       --load_model_path ./result/recheck_${ds}_${mode}_s0/model_weights.pth \
#       --max_events 256 \
#       --output_path ./diagnostics/recheck/${ds}_${mode}_local.json
#   done
# done

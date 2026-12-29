MODEL_PATH="./LLM/"
MODEL_NAME="deepseek-7b"   # 改成你服务器上实际的 Qwen 目录名
DEVICE=2

# 1. 主表 Table 2 最后一行：ECTRG (Full, Ours)
# for ds in weather SCEDC music MIND; do
# for ds in SCEDC music MIND; do # weather 
#   for seed in 0 1; do
#     python main.py -d $ds \
#       --model_path "$MODEL_PATH" \
#       --model_name "$MODEL_NAME" \
#       --gate_mode full \
#       --seed $seed \
#       --gpu $DEVICE \
#       --save_dir ./result/${ds}_full_s${seed}
#   done
# done

# 2. 消融表 Table 3 底部 2x2 实验（Weather）
for mode in linear_scalar; do # full ct_history innovation_only
  python main.py -d weather \
    --model_path "$MODEL_PATH" \
    --model_name "$MODEL_NAME" \
    --gate_mode $mode \
    --seed 0 \
    --gpu $DEVICE \
    --save_dir ./result/ablation_weather_${mode}
done

# # 3. 零重训诊断 Table 4（每个数据集约 2–5 分钟）
# for ds in weather SCEDC music MIND; do
#   python diagnose_gates.py -d $ds \
#     --model_path "$MODEL_PATH" \
#     --model_name "$MODEL_NAME" \
#     --gate_mode full \
#     --load_model_path ./result/${ds}_full_s0/model_weights.pth \
#     --output_dir ./diagnostics
# done
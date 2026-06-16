#!/bin/bash
set -e

# sleep 8000

# --- Line Encoder ---
encoder_cfg_type='pointnet2'
encoder_cfg_dims=(64 128)  # list of ints
encoder_cfg_final_embedding_dim=128
# --- Feat Encoder ---
feat_encoder_cfg_attn_num_head=8
feat_encoder_num_blocks=10
# --- Classifier ---
model_name='attnexcgclassifier'
classifier_cfg_dims=(1024 512)   # list of ints

# Data sampling
data_sample_strategy='subject'
num_subjects_per_batch=1


# Training params
epoch=15                        # epoch
batch_size=10000                # batch size
lr=1e-3                        # learning rate
# Data
input_data="800clu800ol" # training data, 800 clusters + 800 outliers
num_f_brain=10000               # the number of streamlines in a brain
num_p_fiber=15                  # the number of points on a streamline
rot_ang_lst="45_10_10"          # data rotating
scale_ratio_range="0.45_0.05"    # data scaling
trans_dis=50        # data translation
aug_times=30        # determine how many augmented data you want in training
test_aug_times=30   # you may train on data with heavier augmentation and test on data with lighter or no augmentation.
# Paths
out_path=../ModelWeights/${encoder_cfg_type}_${model_name}_${data_sample_strategy}_b${batch_size}_${num_subjects_per_batch}/$(date +%y%m%d%H%M%S)
mkdir -p "$out_path" && cp -- "${BASH_SOURCE[0]}" "$out_path/self_backup.sh"
input_path=../TrainData_${input_data}

# Train/Validation/Test
CUDA_VISIBLE_DEVICES=0 python train.py --include_org_data --recenter --rot_ang_lst ${rot_ang_lst} --scale_ratio_range ${scale_ratio_range} --trans_dis ${trans_dis} --aug_times ${aug_times} --use_tracts_testing --num_fiber_per_brain ${num_f_brain} --num_point_per_fiber ${num_p_fiber} --input_path ${input_path} --epoch ${epoch} --out_path_base ${out_path} --model_name $model_name --train_batch_size $batch_size --val_batch_size $batch_size --test_batch_size $batch_size  --lr ${lr} \
    --encoder_cfg_type ${encoder_cfg_type} \
    --encoder_cfg_dims ${encoder_cfg_dims[@]} \
    --encoder_cfg_final_embedding_dim ${encoder_cfg_final_embedding_dim} \
    --feat_encoder_cfg_attn_num_head ${feat_encoder_cfg_attn_num_head} \
    --feat_encoder_num_blocks ${feat_encoder_num_blocks} \
    --num_subjects_per_batch ${num_subjects_per_batch} \
    --data_sample_strategy ${data_sample_strategy} \
    --classifier_cfg_dims ${classifier_cfg_dims[@]}
CUDA_VISIBLE_DEVICES=0 python test.py --out_path_base ${out_path} --aug_times ${test_aug_times}

#!/bin/bash -l
#SBATCH -A r00043
#SBATCH -J learn_simt18
#SBATCH -t 48:00:00
#SBATCH -N 1
#SBATCH -p gpu 
#SBATCH --gpus 1
#SBATCH --mem-per-gpu=200G
#SBATCH --cpus-per-gpu=32
# MERRA2 GCN Training Script
# This script activates the conda environment and runs the training

# Set CUDA environment variables to help with GPU availability issues
export CUDA_LAUNCH_BLOCKING=1
export CUDA_VISIBLE_DEVICES=0

# Activate conda environment
echo "Activating conda environment 'diffusion'..."
module load conda
conda activate diffusion

# Check if activation was successful
# if [[ $CONDA_DEFAULT_ENV != "truongnx" ]]; then
#     echo "Error: Failed to activate conda environment 'truongnx'"
#     echo "Current environment: $CONDA_DEFAULT_ENV"
#     exit 1
# fi

# echo "Successfully activated conda environment: $CONDA_DEFAULT_ENV"

# Display Python and PyTorch information
echo "Python version:"
python --version

echo "PyTorch version:"
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

echo "Current working directory: $(pwd)"

# Run multiple training experiments with different crop sizes
echo "=========================================="
echo "Starting MERRA2 GCN Training Experiments"
echo "=========================================="

# Experiment 1: 20x20 patches
echo "Experiment 1/3: Training with 20x20 patches..."
python /N/slate/tnn3/temp/work/Merra2/GCN_paper/train.py --csv_file /N/scratch/tnn3/TruongNX/graph/prepare_csv/merra_full_enhanced_step18.csv --image_size 61 81 --crop_size 20 20 --input_dim 228 --hidden_dims 16 16 --num_classes 2 --batch_size 32 --num_steps 7 --num_workers 0 --learning_rate 1e-4 --weight_decay 1e-5 --dropout 0.5 --max_epochs 250 --checkpoint_interval 10 --seed 24 --checkpoint_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/checkpoints" --log_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/logs" --name "with_cnn_init_v2_rus1_A3" --version "crop20x20_24" --cnn_encode --use_A 3 --init_A_weights 2.09 0 0 --learnable_coef
python /N/slate/tnn3/temp/work/Merra2/GCN_paper/train.py --csv_file /N/scratch/tnn3/TruongNX/graph/prepare_csv/merra_full_enhanced_step18.csv --image_size 61 81 --crop_size 20 20 --input_dim 228 --hidden_dims 16 16 --num_classes 2 --batch_size 32 --num_steps 7 --num_workers 0 --learning_rate 1e-4 --weight_decay 1e-5 --dropout 0.5 --max_epochs 250 --checkpoint_interval 10 --seed 42 --checkpoint_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/checkpoints" --log_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/logs" --name "with_cnn_init_v2_rus1_A3" --version "crop20x20_42" --cnn_encode --use_A 3 --init_A_weights 2.09 0 0 --learnable_coef
python /N/slate/tnn3/temp/work/Merra2/GCN_paper/train.py --csv_file /N/scratch/tnn3/TruongNX/graph/prepare_csv/merra_full_enhanced_step18.csv --image_size 61 81 --crop_size 20 20 --input_dim 228 --hidden_dims 16 16 --num_classes 2 --batch_size 32 --num_steps 7 --num_workers 0 --learning_rate 1e-4 --weight_decay 1e-5 --dropout 0.5 --max_epochs 250 --checkpoint_interval 10 --seed 23 --checkpoint_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/checkpoints" --log_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/logs" --name "with_cnn_init_v2_rus1_A3" --version "crop20x20_23" --cnn_encode --use_A 3 --init_A_weights 2.09 0 0 --learnable_coef

#Experiment 2: 12x12 patches
echo "Experiment 2/3: Training with 12x12 patches..."
python /N/slate/tnn3/temp/work/Merra2/GCN_paper/train.py --csv_file /N/scratch/tnn3/TruongNX/graph/prepare_csv/merra_full_enhanced_step18.csv --image_size 61 81 --crop_size 12 12 --input_dim 228 --hidden_dims 16 16 --num_classes 2 --batch_size 32 --num_steps 7 --num_workers 0 --learning_rate 1e-4 --weight_decay 1e-5 --dropout 0.5 --max_epochs 250 --checkpoint_interval 10 --seed 24 --checkpoint_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/checkpoints" --log_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/logs" --name "with_cnn_init_v2_rus1_A3" --version "crop12x12_24" --cnn_encode --use_A 3 --init_A_weights 2.09 0 0 --learnable_coef 
python /N/slate/tnn3/temp/work/Merra2/GCN_paper/train.py --csv_file /N/scratch/tnn3/TruongNX/graph/prepare_csv/merra_full_enhanced_step18.csv --image_size 61 81 --crop_size 12 12 --input_dim 228 --hidden_dims 16 16 --num_classes 2 --batch_size 32 --num_steps 7 --num_workers 0 --learning_rate 1e-4 --weight_decay 1e-5 --dropout 0.5 --max_epochs 250 --checkpoint_interval 10 --seed 42 --checkpoint_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/checkpoints" --log_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/logs" --name "with_cnn_init_v2_rus1_A3" --version "crop12x12_42" --cnn_encode --use_A 3 --init_A_weights 2.09 0 0 --learnable_coef
python /N/slate/tnn3/temp/work/Merra2/GCN_paper/train.py --csv_file /N/scratch/tnn3/TruongNX/graph/prepare_csv/merra_full_enhanced_step18.csv --image_size 61 81 --crop_size 12 12 --input_dim 228 --hidden_dims 16 16 --num_classes 2 --batch_size 32 --num_steps 7 --num_workers 0 --learning_rate 1e-4 --weight_decay 1e-5 --dropout 0.5 --max_epochs 250 --checkpoint_interval 10 --seed 23 --checkpoint_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/checkpoints" --log_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/logs" --name "with_cnn_init_v2_rus1_A3" --version "crop12x12_23" --cnn_encode --use_A 3 --init_A_weights 2.09 0 0 --learnable_coef
# Experiment 3: 8x8 patches
echo "Experiment 3/3: Training with 8x8 patches..."
python /N/slate/tnn3/temp/work/Merra2/GCN_paper/train.py --csv_file /N/scratch/tnn3/TruongNX/graph/prepare_csv/merra_full_enhanced_step18.csv --image_size 61 81 --crop_size 8 8 --input_dim 228 --hidden_dims 16 16 --num_classes 2 --batch_size 32 --num_steps 7 --num_workers 0 --learning_rate 1e-4 --weight_decay 1e-5 --dropout 0.5 --max_epochs 250 --checkpoint_interval 10 --seed 24 --checkpoint_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/checkpoints" --log_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/logs" --name "with_cnn_init_v2_rus1_A3" --version "crop8x8_24" --cnn_encode --use_A 3 --init_A_weights 2.09 0 0 --learnable_coef
python /N/slate/tnn3/temp/work/Merra2/GCN_paper/train.py --csv_file /N/scratch/tnn3/TruongNX/graph/prepare_csv/merra_full_enhanced_step18.csv --image_size 61 81 --crop_size 8 8 --input_dim 228 --hidden_dims 16 16 --num_classes 2 --batch_size 32 --num_steps 7 --num_workers 0 --learning_rate 1e-4 --weight_decay 1e-5 --dropout 0.5 --max_epochs 250 --checkpoint_interval 10 --seed 42 --checkpoint_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/checkpoints" --log_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/logs" --name "with_cnn_init_v2_rus1_A3" --version "crop8x8_42" --cnn_encode --use_A 3 --init_A_weights 2.09 0 0 --learnable_coef
python /N/slate/tnn3/temp/work/Merra2/GCN_paper/train.py --csv_file /N/scratch/tnn3/TruongNX/graph/prepare_csv/merra_full_enhanced_step18.csv --image_size 61 81 --crop_size 8 8 --input_dim 228 --hidden_dims 16 16 --num_classes 2 --batch_size 32 --num_steps 7 --num_workers 0 --learning_rate 1e-4 --weight_decay 1e-5 --dropout 0.5 --max_epochs 250 --checkpoint_interval 10 --seed 23 --checkpoint_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/checkpoints" --log_dir "/N/scratch/tnn3/TMHOA/GCN_nobias_t18/with_cnn_init_v2_rus1/A_3_sim_learnable/logs" --name "with_cnn_init_v2_rus1_A3" --version "crop8x8_23" --cnn_encode --use_A 3 --init_A_weights 2.09 0 0 --learnable_coef

# Final success message
echo "Results:"
echo "- Experiment 1 (20x20): ./checkpoints/merra2_gcn/crop_20x20_*"
echo "- Experiment 2 (12x12): ./checkpoints/merra2_gcn/crop_12x12_*"
echo "- Experiment 3 (8x8):   ./checkpoints/merra2_gcn/crop_8x8_*"
echo ""
echo "TensorBoard logs:"
echo "- ./logs/merra2_gcn/crop_20x20_*"
echo "- ./logs/merra2_gcn/crop_12x12_*"
echo "- ./logs/merra2_gcn/crop_8x8_*"
echo ""
echo "To view results: tensorboard --logdir=./logs"
echo "=========================================="
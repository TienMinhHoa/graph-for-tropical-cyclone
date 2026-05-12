"""
MERRA2 GCN Training Script

This script trains a Graph Convolutional Network for typhoon detection using MERRA2 data.
Features:
- Automatic pos_weight calculation based on patch distribution
- Configurable crop size with non-overlapping patches
- TensorBoard logging with customizable version names
- Checkpoint saving every 10 epochs
"""

import argparse
import csv
import json
import math
import os
from datetime import datetime
from typing import Tuple, Any, Dict

import numpy as np

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint, Callback
from lightning.pytorch.loggers import TensorBoardLogger, CSVLogger, WandbLogger

from loader import MERRA2DataModule
from model import MERRA2GCN
import wandb
os.environ["WANDB_API_KEY"] = 'b04c84db6730b823abce504356d72ea4c72c8b67'
wandb.login()
# Optimize Tensor Cores usage on A100 GPU
torch.set_float32_matmul_precision('medium')


# Bias is now used as a fixed feature, no longer trainable, so no need for BiasLoggerCallback


def calculate_node_bias_from_data(data_module: MERRA2DataModule) -> torch.Tensor:
    """
    Tính toán tần suất xuất hiện bão trên từng patch từ toàn bộ training data.
    
    Args:
        data_module: MERRA2DataModule đã được setup
        
    Returns:
        patch_bias: Tensor shape (num_patches,) chứa xác suất positive class 
                   cho mỗi patch trên toàn bộ tập train
        
    Note:
        - Với mỗi patch, tính tỷ lệ: p = num_positive / num_total
        - Trả về probability (không phải log-odds), model sẽ tự convert sang logit
    """
    print("=" * 60)
    print("CALCULATING PATCH BIAS FROM TRAINING DATA")
    print("=" * 60)
    
    # Setup data module nếu chưa
    if not hasattr(data_module, 'train_dataset'):
        data_module.setup('fit')
    
    train_loader = data_module.train_dataloader()
    
    # Khởi tạo bộ đếm
    positive_count = None  # (num_patches,)
    total_count = None      # (num_patches,)
    num_patches = None
    
    # Đếm qua tất cả batch
    print("Scanning training data...")
    for batch_idx, batch in enumerate(train_loader):
        x, y, adj_matrices, filenames = batch  # y shape: (batch_size, num_patches)
        
        # Khởi tạo counters ở lần đầu
        if positive_count is None:
            num_patches = y.shape[1]
            positive_count = torch.zeros(num_patches, dtype=torch.float32)
            total_count = torch.zeros(num_patches, dtype=torch.float32)
        
        batch_size = y.shape[0]
        
        # Đếm cho toàn bộ batch
        for i in range(batch_size):
            labels = y[i]  # (num_patches,)
            positive_count += labels.float()
            total_count += 1
        
        if (batch_idx + 1) % 50 == 0:
            print(f"  Processed {batch_idx + 1} batches...")
    
    print(f"Total batches processed: {batch_idx + 1}")
    print(f"Number of patches: {num_patches}")
    print(f"Total samples: {int(total_count[0].item())}")
    
    # Tính tần suất positive class cho mỗi patch
    # patch_frequency shape: (num_patches,)
    patch_frequency = torch.zeros(num_patches, dtype=torch.float32)
    
    # Laplace smoothing parameter để giảm noise
    alpha = 1.0  # Smoothing strength
    
    # Tính tần suất cho từng patch
    for patch_idx in range(num_patches):
        total = total_count[patch_idx].item()
        if total > 0:
            positive = positive_count[patch_idx].item()
            # Apply Laplace smoothing: (positive + alpha) / (total + 2*alpha)
            patch_frequency[patch_idx] = (positive + alpha) / (total + 2 * alpha)
        else:
            # Trường hợp không có data (không nên xảy ra), dùng giá trị mặc định
            patch_frequency[patch_idx] = 0.01
    
    # In thống kê
    print(f"\nPatch frequency statistics:")
    print(f"  Min frequency: {patch_frequency.min().item():.4f}")
    print(f"  Max frequency: {patch_frequency.max().item():.4f}")
    print(f"  Mean frequency: {patch_frequency.mean().item():.4f}")
    print(f"  Std frequency: {patch_frequency.std().item():.4f}")
    
    return patch_frequency  # Trả về xác suất (probability space)


# Configuration constants (now configurable via arguments)
DEFAULT_IMAGE_SIZE = (61, 81)  # Height x Width
DEFAULT_INPUT_DIM = 228 * 20 * 20  # 228 channels x crop_height x crop_width (default 20x20)
DEFAULT_NUM_CLASSES = 2

# Default file paths
DEFAULT_CSV_FILE = '/N/slate/tnn3/temp/work/Merra2/GCN_paper/data/merra_full_enhanced_step2.csv'
DEFAULT_STATS_FILE = '/N/slate/tnn3/temp/work/Merra2/GCN_paper/data/data_statistics.xlsx'


def calculate_auto_pos_weight(
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    crop_size: Tuple[int, int] = (20, 20), 
    stride: Tuple[int, int] = (20, 20)
) -> Tuple[float, int, int, int]:
    """
    Calculate pos_weight automatically based on patch distribution.
    
    In typhoon detection:
    - Only 1 patch per image has typhoon (positive class)
    - All other patches are negative class
    - pos_weight = sqrt(num_negative / num_positive)
    
    Args:
        image_size: Tuple of (height, width) of original image
        crop_size: Tuple of (crop_height, crop_width)
        stride: Tuple of (stride_height, stride_width)
        
    Returns:
        Tuple of (pos_weight, num_patches, num_patches_h, num_patches_w)
    """
    image_height, image_width = image_size
    crop_h, crop_w = crop_size
    stride_h, stride_w = stride
    
    # Calculate number of patches in each dimension
    num_patches_h = (image_height - crop_h) // stride_h + 1
    num_patches_w = (image_width - crop_w) // stride_w + 1
    
    # Total patches
    num_patches = num_patches_h * num_patches_w
    
    # Only 1 positive patch per image, rest are negative
    num_positive = 1
    num_negative = num_patches - 1
    
    # Calculate sqrt-scale pos_weight
    # pos_weight = math.sqrt(num_negative / num_positive)
    pos_weight = (num_negative / num_positive) #dirty fix for loss
    
    return pos_weight, num_patches, num_patches_h, num_patches_w


def print_pos_weight_info(
    args: Any,
    pos_weight: float, 
    num_patches: int, 
    num_patches_h: int, 
    num_patches_w: int
) -> None:
    """Print pos_weight calculation information."""
    print("=" * 60)
    print("AUTO POS_WEIGHT CALCULATION")
    print("=" * 60)
    print(f"Image size: {args.image_size[0]} x {args.image_size[1]}")
    print(f"Crop size: {args.crop_size}")
    print(f"Stride: {args.crop_size} (non-overlapping)")
    print(f"Patches grid: {num_patches_h} x {num_patches_w}")
    print(f"Total patches: {num_patches}")
    print(f"Positive patches per image: 1")
    print(f"Negative patches per image: {num_patches - 1}")
    print(f"Calculated pos_weight: {pos_weight:.4f} (sqrt({num_patches - 1}/1))")
    print("=" * 60)


def create_data_module(args: Any, crop_size: Tuple[int, int]) -> MERRA2DataModule:
    """Create and configure the MERRA2 data module."""
    return MERRA2DataModule(
        csv_file=args.csv_file,
        stats_file=args.stats_file,
        batch_size=args.batch_size,
        num_steps=args.num_steps,
        num_workers=args.num_workers,
        random_state=args.seed,  # Use same seed as L.seed_everything()
        crop_size=crop_size,
        stride=crop_size,  # Non-overlapping patches
    )


def create_model(args: Any, pos_weight: float, patch_bias: torch.Tensor, num_patches: int) -> MERRA2GCN:
    """Create and configure the MERRA2 GCN model."""
    print(f"\nInitializing model with:")
    print(f"  num_patches: {num_patches}")
    print(f"  use_bias: {args.use_bias}")
    
    if patch_bias is not None:
        print(f"  Patch bias statistics (probability):")
        print(f"    Shape: {patch_bias.shape}")
        print(f"    Min: {patch_bias.min().item():.4f}")
        print(f"    Max: {patch_bias.max().item():.4f}")
        print(f"    Mean: {patch_bias.mean().item():.4f}")
        print(f"    Std: {patch_bias.std().item():.4f}")
    
    model = MERRA2GCN(
        input_dim=args.input_dim,
        hidden_dims=args.hidden_dims,
        num_classes=args.num_classes,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        pos_weight=pos_weight,
        num_patches=num_patches,
        patch_bias=patch_bias,      # Pass patch bias (num_patches,) in probability space
        use_bias=args.use_bias,     # Whether to use bias at all
        normalize_adj=True,       # Normalize combined adjacency matrix
        cnn_encode = args.cnn_encode,
        crop_image_size = args.crop_size[0],
        use_A = args.use_A,
        init_A_weights = torch.tensor(args.init_A_weights) if args.init_A_weights is not None else None,
        learnable_coef = args.learnable_coef
    )
    
    print(f"  Successfully initialized model with patch bias as feature")
    
    return model


def create_experiment_components(args: Any, checkpoint_dir: str, log_dir: str, name: str = 'merra2_gcn', version: str = None) -> Tuple[ModelCheckpoint, ModelCheckpoint, TensorBoardLogger, CSVLogger]:
    """Create all experiment components with consistent timestamp."""
    # Generate single timestamp for all components
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if version:
        version_name = f'{version}_A{args.use_A}_{"with_cnn" if args.cnn_encode else "flatten"}_{timestamp}'
    else:
        version_name = f'run_{timestamp}'
    
    # Create checkpoint callback for regular intervals
    checkpoint_path = os.path.join(checkpoint_dir, name, version_name)
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_path,
        filename='epoch-{epoch:02d}-val_loss-{val_loss:.3f}-val_acc-{val_acc:.3f}',
        save_top_k=-1,  # Save all checkpoints
        every_n_epochs=args.checkpoint_interval,
        save_last=True  # Save last epoch
    )
    
    # Create checkpoint callback for best F1 score
    best_f1_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_path,
        filename='best_f1',  # Simple filename, Lightning will add epoch and metric automatically
        monitor='val_f1_class1',  # Monitor F1 score of positive class
        mode='max',
        save_top_k=1,  # Save only the best F1 model
        save_last=False
    )
    
    # Create TensorBoard logger
    tensorboard_logger = TensorBoardLogger(
        save_dir=log_dir,
        name=name,
        version=version_name
    )
    
    wandb_logger = WandbLogger(project="GCN_init_A_v2",
                                name=version_name,
                                save_dir=log_dir)
    # Create CSV logger  
    csv_logger = CSVLogger(save_dir=log_dir, name=name, version=version_name)
    
    return checkpoint_callback, best_f1_checkpoint, tensorboard_logger, csv_logger, wandb_logger


def print_training_info(args: Any, model: MERRA2GCN, pos_weight: float) -> None:
    """Print comprehensive training information."""
    print("=" * 60)
    print("MERRA2 GCN TRAINING CONFIGURATION")
    print("=" * 60)
    print(f"Model: {model.__class__.__name__}")
    print(f"Input dim: {args.input_dim}")
    print(f"Hidden dims: {args.hidden_dims}")
    print(f"Use bias: {args.use_bias}")
    if args.use_bias:
        print(f"  Bias mode: FEATURE (concatenated as input feature)")
        print(f"  Patch bias: Fixed buffer calculated from training data (num_patches,)")
    else:
        print(f"  No bias feature (no parameter/buffer created)")
    print(f"Pos weight: {pos_weight:.4f} (auto-calculated)")
    print(f"Batch size: {args.batch_size}")
    print(f"Num steps: {args.num_steps}")
    print(f"Crop size: {args.crop_size}")
    print(f"Stride: {args.crop_size} (non-overlapping)")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Weight decay: {args.weight_decay}")
    print(f"Dropout: {args.dropout}")
    print(f"Max epochs: {args.max_epochs}")
    print(f"Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print(f"Checkpoints: Every {args.checkpoint_interval} epochs + Best F1 score")
    print(f"Logging: TensorBoard + CSV metrics")
    print("=" * 60)


def print_completion_info(args: Any, checkpoint_dir: str, log_dir: str) -> None:
    """Print training completion information."""
    print("=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)
    print(f"Regular checkpoints saved every {args.checkpoint_interval} epochs in: {checkpoint_dir}")
    print(f"  (Format: epoch-XX-val_loss-X.XXX-val_acc-X.XXX.ckpt)")
    print(f"Last epoch model saved at: {checkpoint_dir}/last.ckpt")
    print(f"Best F1 score model saved in: {checkpoint_dir}")
    print(f"  (Format: best_f1-epoch=XX-val_f1_class1=X.XXX.ckpt)")
    print(f"TensorBoard logs saved at: {log_dir}")
    print(f"CSV metrics saved at: {log_dir}")
    print("=" * 60)


def train_model(args: Any) -> None:
    """Main training function for MERRA2 GCN model."""
    # Set random seeds for reproducibility
    L.seed_everything(args.seed)
    
    # Calculate pos_weight automatically
    pos_weight, num_patches, num_patches_h, num_patches_w = calculate_auto_pos_weight(
        image_size=args.image_size,
        crop_size=args.crop_size, 
        stride=args.crop_size
    )
    
    # Print pos_weight calculation info
    print_pos_weight_info(args, pos_weight, num_patches, num_patches_h, num_patches_w)
    
    # Create data module and prepare data
    data_module = create_data_module(args, args.crop_size)
    data_module.prepare_data()
    
    # Calculate patch bias from training data if requested
    patch_bias = None
    if args.use_bias:
        data_module.setup('fit')  # Setup to access train_dataloader
        patch_bias = calculate_node_bias_from_data(data_module)
        print(f"\nPatch bias calculated from training data")
    else:
        print(f"\nPatch bias feature DISABLED (--use_bias not set)")
    
    # Create model with patch bias
    model = create_model(args, pos_weight, patch_bias, num_patches)
    checkpoint_callback, best_f1_checkpoint, logger, csv_logger, wandb_logger = create_experiment_components(
        args, args.checkpoint_dir, args.log_dir, args.name, args.version
    )
    
    # Create trainer with multiple loggers (TensorBoard + CSV)
    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        callbacks=[checkpoint_callback, best_f1_checkpoint],
        logger=[logger, csv_logger, wandb_logger],  # Multiple loggers: TensorBoard, CSV, and Wandb
        log_every_n_steps=10,
        check_val_every_n_epoch=1,
        enable_progress_bar=True,
        num_sanity_val_steps=0  # Disable sanity check validation
    )
    
    # Print training configuration
    print_training_info(args, model, pos_weight)
    
    # Train and test
    trainer.fit(model, data_module)
    
    # Test with both last checkpoint and best F1 checkpoint
    print("\n" + "="*60)
    print("TESTING WITH LAST CHECKPOINT")
    print("="*60)
    trainer.test(model, data_module, ckpt_path='last')
    
    if best_f1_checkpoint.best_model_path:
        print("\n" + "="*60)
        print("TESTING WITH BEST F1 CHECKPOINT")
        print("="*60)
        print(f"Best F1 checkpoint: {best_f1_checkpoint.best_model_path}")
        
        # Check if file exists before testing
        if os.path.exists(best_f1_checkpoint.best_model_path):
            trainer.test(model, data_module, ckpt_path=best_f1_checkpoint.best_model_path)
        else:
            print(f"Warning: Best F1 checkpoint file not found at: {best_f1_checkpoint.best_model_path}")
            # Try to find the actual best F1 file in the directory
            checkpoint_dir = os.path.dirname(best_f1_checkpoint.best_model_path)
            if os.path.exists(checkpoint_dir):
                files = [f for f in os.listdir(checkpoint_dir) if f.startswith('best_f1') and f.endswith('.ckpt')]
                if files:
                    actual_best_file = os.path.join(checkpoint_dir, files[0])
                    print(f"Found actual best F1 file: {actual_best_file}")
                    trainer.test(model, data_module, ckpt_path=actual_best_file)
                else:
                    print("No best F1 checkpoint files found in directory")
            else:
                print("Checkpoint directory does not exist")
    else:
        print("\n" + "="*60)
        print("NO BEST F1 CHECKPOINT AVAILABLE")
        print("="*60)
        print("No best F1 checkpoint was saved during training")
    
    # Print completion info
    print_completion_info(args, checkpoint_callback.dirpath, logger.log_dir)

    # ======================= PREDICTION PHASE ================================
    print("\n" + "="*60)
    print("STARTING PREDICTIONS (LAST & BEST CHECKPOINTS)")
    print("="*60)
    
    # 1. Lấy đường dẫn các file checkpoint
    last_ckpt_path = os.path.join(checkpoint_callback.dirpath, "last.ckpt")
    
    best_ckpt_path = None
    if best_f1_checkpoint.best_model_path and os.path.exists(best_f1_checkpoint.best_model_path):
        best_ckpt_path = best_f1_checkpoint.best_model_path
    else:
        # Dự phòng tìm lại file trong thư mục nếu biến best_model_path không được set chính xác
        if os.path.exists(checkpoint_callback.dirpath):
            files = [f for f in os.listdir(checkpoint_callback.dirpath) if f.startswith('best_f1') and f.endswith('.ckpt')]
            if files:
                best_ckpt_path = os.path.join(checkpoint_callback.dirpath, files[0])

    # 2. Predict trên tập test của đợt train hiện tại (data_module.test_dataloader)
    print("\n--- PREDICTING ON DEFAULT TEST SET ---")
    if os.path.exists(last_ckpt_path):
        model_last = MERRA2GCN.load_from_checkpoint(last_ckpt_path)
        model_last.predict_save_path = os.path.join(logger.log_dir, 'last_predictions.pt')
        trainer.predict(model_last, dataloaders=data_module.test_dataloader())
        
    if best_ckpt_path and os.path.exists(best_ckpt_path):
        model_best = MERRA2GCN.load_from_checkpoint(best_ckpt_path)
        model_best.predict_save_path = os.path.join(logger.log_dir, 'best_predictions.pt')
        trainer.predict(model_best, dataloaders=data_module.test_dataloader())
        
    # 3. Predict trên tập dữ liệu full 2017_2022
    full_csv_file = "/N/slate/tnn3/temp/work/Merra2/GCN_paper/data/merra_full_enhanced_2017_2022.csv"
    print("\n--- PREDICTING ON FULL DATASET (2017_2022) ---")
    
    if os.path.exists(full_csv_file):
        print(f"Creating DataModule for {full_csv_file}")
        full_data_module = MERRA2DataModule(
            csv_file=full_csv_file,
            stats_file=args.stats_file,
            batch_size=args.batch_size,
            num_steps=args.num_steps,
            num_workers=args.num_workers,
            random_state=args.seed,
            crop_size=args.crop_size,
            stride=args.crop_size,
        )
        full_data_module.setup(stage='test')
        
        if os.path.exists(last_ckpt_path):
            model_last_full = MERRA2GCN.load_from_checkpoint(last_ckpt_path)
            model_last_full.predict_save_path = os.path.join(logger.log_dir, 'full_last_prediction.pt')
            trainer.predict(model_last_full, dataloaders=full_data_module.test_dataloader())
            
        if best_ckpt_path and os.path.exists(best_ckpt_path):
            model_best_full = MERRA2GCN.load_from_checkpoint(best_ckpt_path)
            model_best_full.predict_save_path = os.path.join(logger.log_dir, 'full_best_prediction.pt')
            trainer.predict(model_best_full, dataloaders=full_data_module.test_dataloader())
    else:
        print(f"File không tồn tại: {full_csv_file}. Bỏ qua bước này.")

def create_argument_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser."""
    parser = argparse.ArgumentParser(
        description='Train MERRA2 GCN Model for Typhoon Detection',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data arguments
    data_group = parser.add_argument_group('Data Configuration')
    data_group.add_argument(
        '--csv_file', type=str, 
        default=DEFAULT_CSV_FILE,
        help='Path to CSV file containing MERRA2 data'
    )
    data_group.add_argument(
        '--stats_file', type=str,
        default=DEFAULT_STATS_FILE,
        help='Path to statistics file for data normalization'
    )
    data_group.add_argument(
        '--image_size', type=int, nargs=2, default=[61, 81],
        metavar=('HEIGHT', 'WIDTH'),
        help='Original image size (height, width)'
    )
    data_group.add_argument(
        '--crop_size', type=int, nargs=2, default=[20, 20],
        metavar=('HEIGHT', 'WIDTH'),
        help='Crop size for patches. Stride equals crop_size for non-overlapping patches'
    )
    
    # Model arguments
    model_group = parser.add_argument_group('Model Configuration')
    model_group.add_argument(
        '--input_dim', type=int, default=DEFAULT_INPUT_DIM,
        help='Input feature dimension'
    )
    model_group.add_argument(
        '--hidden_dims', type=int, nargs='+', default=[128, 64],
        help='Hidden layer dimensions for GCN'
    )
    model_group.add_argument(
        '--num_classes', type=int, default=2,
        help='Number of output classes'
    )
    model_group.add_argument(
        '--use_bias', action='store_true',
        help='Enable patch bias feature (as concatenated input). Bias will be calculated from training data. If not set, no bias buffer will be created'
    )
    model_group.add_argument(
        '--cnn_encode', action='store_true',
        help='Enable CNN encoder before GCN',
        default = False
    )
    model_group.add_argument(
        '--use_A', type=int, default=0,
        help='Adjacency combination mode: 0=No A, 1=Cosine, 2=Cosine+spatial, 3=Cosin+spatial+tempral',
    )
    model_group.add_argument(
        '--learnable_coef', action='store_true',
        help='Whether to make adjacency combination coefficients learnable (only applicable if --use_A 3)', 
        default=False)
    model_group.add_argument(
        '--init_A_weights', type=float, nargs='+', default=None,
        help='Initial weights for adjacency combination (only applicable if --use_A 3). Provide 3 values corresponding to cosine, spatial, and temporal adjacency matrices. If not set, equal weights will be used.'
    )

    
    # Training arguments
    train_group = parser.add_argument_group('Training Configuration')
    train_group.add_argument(
        '--batch_size', type=int, default=32,
        help='Batch size for training'
    )
    train_group.add_argument(
        '--num_steps', type=int, default=7,
        help='Number of time steps to use'
    )
    train_group.add_argument(
        '--num_workers', type=int, default=4,
        help='Number of worker processes for data loading'
    )
    train_group.add_argument(
        '--learning_rate', type=float, default=1e-7,
        help='Learning rate for optimizer'
    )
    train_group.add_argument(
        '--weight_decay', type=float, default=0.0,
        help='Weight decay for optimizer'
    )
    train_group.add_argument(
        '--dropout', type=float, default=0.0,
        help='Dropout rate for model'
    )
    train_group.add_argument(
        '--max_epochs', type=int, default=100,
        help='Maximum number of training epochs'
    )
    train_group.add_argument(
        '--checkpoint_interval', type=int, default=10,
        help='Save checkpoint every N epochs'
    )
    
    # System arguments
    system_group = parser.add_argument_group('System Configuration')
    system_group.add_argument(
        '--seed', type=int, default=42,
        help='Random seed for reproducibility'
    )
    
    # Output arguments
    output_group = parser.add_argument_group('Output Configuration')
    output_group.add_argument(
        '--checkpoint_dir', type=str, default='./checkpoints',
        help='Directory to save model checkpoints'
    )
    output_group.add_argument(
        '--log_dir', type=str, default='./logs',
        help='Directory to save TensorBoard logs'
    )
    output_group.add_argument(
        '--name', type=str, default='merra2_gcn',
        help='Experiment name for TensorBoard logger'
    )
    output_group.add_argument(
        '--version', type=str, default=None,
        help='Version name for TensorBoard logger (timestamp will be appended)'
    )
    
    return parser


def main() -> None:
    """Main function to parse arguments and start training."""
    parser = create_argument_parser()
    args = parser.parse_args()
    
    # Convert lists to tuples (required by DataModule)
    args.image_size = tuple(args.image_size)
    args.crop_size = tuple(args.crop_size)
    
    # Create output directories
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # Start training
    train_model(args)


if __name__ == "__main__":
    main()

# Example commands:

# NO BIAS (default - no bias feature at all):
# python train.py --image_size 61 81 --crop_size 20 20 --input_dim 91200 --hidden_dims 128 64 --num_classes 2 --batch_size 32 --num_steps 7 --num_workers 4 --learning_rate 1e-4 --weight_decay 0.0 --dropout 0.0 --max_epochs 100 --checkpoint_interval 10 --seed 42 --checkpoint_dir "./checkpoints" --log_dir "./logs" --name "merra2_gcn" --version "no_bias"

# WITH BIAS FEATURE (calculated from training data - using patch frequency as prior):
# python train.py --image_size 61 81 --crop_size 20 20 --input_dim 91200 --hidden_dims 128 64 --num_classes 2 --batch_size 32 --num_steps 7 --num_workers 4 --learning_rate 1e-4 --weight_decay 0.0 --dropout 0.0 --max_epochs 100 --checkpoint_interval 10 --seed 42 --checkpoint_dir "./checkpoints" --log_dir "./logs" --name "merra2_gcn" --version "bias_from_data" --use_bias
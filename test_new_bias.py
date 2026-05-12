"""
MERRA2 GCN Testing Script for New Bias Model

This script loads a trained checkpoint from model_new_bias and evaluates it on the test set.
It supports all the same configurations as train_new_bias.py but focuses on inference.
"""

import os
import pandas as pd
import argparse
import torch
import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger, CSVLogger
from typing import Tuple, Any

from loader import MERRA2DataModule
from model_new_bias import MERRA2GCN

# Optimize Tensor Cores usage
torch.set_float32_matmul_precision('medium')


# Default file paths
DEFAULT_CSV_FILE = '/N/slate/tnn3/temp/work/Merra2/GCN_paper/data/merra_full_enhanced_step2.csv'
DEFAULT_STATS_FILE = '/N/slate/tnn3/temp/work/Merra2/GCN_paper/data/data_statistics.xlsx'


def create_data_module(args: Any) -> MERRA2DataModule:
    """Create and configure the MERRA2 data module."""
    crop_size = tuple(args.crop_size)
    
    return MERRA2DataModule(
        csv_file=args.csv_file,
        stats_file=args.stats_file,
        batch_size=args.batch_size,
        num_steps=args.num_steps,
        num_workers=args.num_workers,
        random_state=args.seed,
        crop_size=crop_size,
        stride=crop_size,  # Non-overlapping patches
    )


def load_model_from_checkpoint(checkpoint_path: str) -> MERRA2GCN:
    """
    Load model from checkpoint file.
    
    Args:
        checkpoint_path: Path to .ckpt file
        
    Returns:
        Loaded MERRA2GCN model
    """
    print("=" * 60)
    print("LOADING MODEL FROM CHECKPOINT (NEW BIAS)")
    print("=" * 60)
    print(f"Checkpoint: {checkpoint_path}")
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    # Load model from checkpoint
    model = MERRA2GCN.load_from_checkpoint(checkpoint_path)
    
    print(f"Model loaded successfully!")
    print(f"  input_dim: {model.hparams.input_dim}")
    print(f"  hidden_dims: {model.hparams.hidden_dims}")
    print(f"  num_classes: {model.hparams.num_classes}")
    print(f"  num_patches: {model.hparams.num_patches}")
    print(f"  use_bias: {model.hparams.use_bias}")
    print(f"  cnn_encode: {model.hparams.cnn_encode}")
    print(f"  crop_image_size: {model.hparams.crop_image_size}")
    print(f"  use_A: {model.hparams.use_A}", end="")
    
    # Explain use_A value
    use_a_map = {
        0: "Identity (no adjacency)",
        1: "Cosine similarity only",
        2: "Cosine + Spatial",
        3: "Cosine + Spatial + Temporal (all 3)",
        4: "Cosine + Temporal"
    }
    use_a_desc = use_a_map.get(model.hparams.use_A, "Unknown")
    print(f" ({use_a_desc})")
    
    # Print learnable coefficient if available
    if hasattr(model.hparams, 'learnable_coef') and model.hparams.learnable_coef is not None:
        print(f"  learnable_coef: {model.hparams.learnable_coef}")
    
    print("=" * 60)
    
    return model


def test_model(args: Any) -> None:
    """
    Main testing function.
    
    Args:
        args: Command-line arguments
    """
    # Set random seeds for reproducibility
    L.seed_everything(args.seed)
    
    # Create data module
    print("=" * 60)
    print("SETTING UP DATA MODULE")
    print("=" * 60)
    data_module = create_data_module(args)
    data_module.setup(stage='test')
    
    print(f"Test dataset size: {len(data_module.test_dataset)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Number of test batches: {len(data_module.test_dataloader())}")
    print("=" * 60)
    
    # Load model from checkpoint
    model = load_model_from_checkpoint(args.checkpoint_path)
    
    # Create logger
    log_dir = args.log_dir if args.log_dir else os.path.join(os.path.dirname(args.checkpoint_path), 'test_logs')
    os.makedirs(log_dir, exist_ok=True)
    
    version_name = args.version if args.version else f"test_{os.path.basename(os.path.dirname(args.checkpoint_path))}"
    
    tb_logger = TensorBoardLogger(
        save_dir=log_dir,
        name=args.name,
        version=version_name
    )
    
    csv_logger = CSVLogger(
        save_dir=log_dir,
        name=args.name,
        version=version_name
    )
    
    # Create trainer
    trainer = L.Trainer(
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        logger=[tb_logger, csv_logger],
        precision='16-mixed' if torch.cuda.is_available() else 32,
    )
    
    # Run testing
    print("\n" + "=" * 60)
    print("STARTING TEST")
    print("=" * 60)
    
    results = trainer.test(model, datamodule=data_module)
    
    # Print results
    print("\n" + "=" * 60)
    print("TEST RESULTS")
    print("=" * 60)
    for key, value in results[0].items():
        print(f"{key}: {value:.4f}")
    print("=" * 60)
    df = pd.DataFrame(results)
    df.to_csv(f"{log_dir}/test_results.csv", index=False)
    df.to_csv(f"{log_dir}/test_results_new_bias.csv", index=False)
    print(f"\nTest logs saved to: {log_dir}")
    print("Testing completed successfully!")


def create_argument_parser() -> argparse.ArgumentParser:
    """Create and configure argument parser."""
    parser = argparse.ArgumentParser(
        description='Test MERRA2 GCN model (new bias) for typhoon detection',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        '--checkpoint_path',
        type=str,
        required=True,
        help='Path to model checkpoint (.ckpt file)'
    )
    
    # Data arguments
    parser.add_argument(
        '--csv_file',
        type=str,
        default=DEFAULT_CSV_FILE,
        help='Path to CSV file containing data paths and labels'
    )
    
    parser.add_argument(
        '--stats_file',
        type=str,
        default=DEFAULT_STATS_FILE,
        help='Path to Excel file containing normalization statistics'
    )
    
    parser.add_argument(
        '--crop_size',
        type=int,
        nargs=2,
        default=[20, 20],
        help='Crop size for patches (height width)'
    )
    
    # DataLoader arguments
    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size for testing'
    )
    
    parser.add_argument(
        '--num_steps',
        type=int,
        default=7,
        help='Number of time steps in temporal sequence'
    )
    
    parser.add_argument(
        '--num_workers',
        type=int,
        default=4,
        help='Number of data loading workers'
    )
    
    # Logging arguments
    parser.add_argument(
        '--log_dir',
        type=str,
        default=None,
        help='Directory for test logs (default: checkpoint_dir/test_logs)'
    )
    
    parser.add_argument(
        '--name',
        type=str,
        default='merra2_gcn_new_bias_test',
        help='Experiment name for logging'
    )
    
    parser.add_argument(
        '--version',
        type=str,
        default=None,
        help='Version name for logging (default: auto-generated from checkpoint)'
    )
    
    # Other arguments
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    return parser


def main() -> None:
    """Main entry point."""
    parser = create_argument_parser()
    args = parser.parse_args()
    
    # Print configuration
    print("\n" + "=" * 60)
    print("MERRA2 GCN TESTING (NEW BIAS MODEL)")
    print("=" * 60)
    print("Configuration:")
    for arg, value in vars(args).items():
        print(f"  {arg}: {value}")
    print("=" * 60 + "\n")
    
    # Run testing
    test_model(args)


if __name__ == "__main__":
    main()


# Example usage:
# python test_new_bias.py --checkpoint_path /path/to/checkpoint.ckpt --batch_size 32 --num_workers 4

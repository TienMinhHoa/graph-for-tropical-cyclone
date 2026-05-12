"""
MERRA2 GCN Prediction Script for New Bias Model

This script loads a trained checkpoint from model_new_bias and evaluates it on the test set.
It runs inference only and computes the sum of the outputs across the entire dataset.
"""

import os
import argparse
import torch
import lightning as L
from typing import Any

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
    """Load model from checkpoint file."""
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
    print(f"  crop_image_size: {model.hparams.crop_image_size}")
    
    # Print learnable coefficient if available
    if hasattr(model.hparams, 'learnable_coef') and model.hparams.learnable_coef is not None:
        print(f"  learnable_coef: {model.hparams.learnable_coef}")
        
    print("=" * 60)
    
    return model


def predict_model(args: Any) -> None:
    """Main prediction function."""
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
    
    # Configure output path for predict end hook
    model.predict_save_path = args.output_file
    
    # Create trainer (no logger needed for just saving tensors)
    trainer = L.Trainer(
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        logger=False,
        precision='16-mixed' if torch.cuda.is_available() else 32,
    )
    
    # Run prediction
    print("\n" + "=" * 60)
    print("STARTING PREDICTION")
    print("=" * 60)
    
    trainer.predict(model, dataloaders=data_module.test_dataloader())
    
    print("=" * 60)
    print("PREDICTION COMPLETED")
    print("=" * 60)


def create_argument_parser() -> argparse.ArgumentParser:
    """Create and configure argument parser."""
    parser = argparse.ArgumentParser(
        description='Predict MERRA2 GCN model (new bias) to sum outputs over test set.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Path to model checkpoint (.ckpt file)')
    
    # Data arguments
    parser.add_argument('--csv_file', type=str, default=DEFAULT_CSV_FILE)
    parser.add_argument('--stats_file', type=str, default=DEFAULT_STATS_FILE)
    parser.add_argument('--crop_size', type=int, nargs=2, default=[20, 20])
    
    # DataLoader arguments
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_steps', type=int, default=7)
    parser.add_argument('--num_workers', type=int, default=4)
    
    # Output
    parser.add_argument('--output_file', type=str, default='summed_predict_outputs_new_bias.pt', help='Path to save output tensor')
    
    # Set seed
    parser.add_argument('--seed', type=int, default=42)
    
    return parser


def main() -> None:
    """Main entry point."""
    parser = create_argument_parser()
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("MERRA2 GCN PREDICTION (NEW BIAS MODEL)")
    print("=" * 60)
    for arg, value in vars(args).items():
        print(f"  {arg}: {value}")
    print("=" * 60 + "\n")
    
    predict_model(args)


if __name__ == "__main__":
    main()

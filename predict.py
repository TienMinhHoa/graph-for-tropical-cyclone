"""
MERRA2 GCN Prediction Script

This script loads a trained checkpoint and evaluates it on the test set.
It runs inference only and computes the sum of the outputs across the entire dataset.
"""

import os
import argparse
import torch
import lightning as L
from typing import Any

from loader import MERRA2DataModule
from model import MERRA2GCN

# Optimize Tensor Cores usage
torch.set_float32_matmul_precision('medium')

# Default file paths
# DEFAULT_CSV_FILE = '/N/slate/tnn3/temp/work/Merra2/GCN_paper/data/merra_full_enhanced_step2.csv'
DEFAULT_CSV_FILE = '/N/slate/tnn3/temp/work/Merra2/GCN_paper/data/merra_full_enhanced_2017_2022.csv'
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
    print("LOADING MODEL FROM CHECKPOINT")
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
    
    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create trainer (no logger needed for just saving tensors)
    trainer = L.Trainer(
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        logger=False,
        precision='16-mixed' if torch.cuda.is_available() else 32,
    )
    
    # Run prediction for Best Checkpoint
    if args.ckpt_best and os.path.exists(args.ckpt_best):
        print("\n" + "=" * 60)
        print("STARTING PREDICTION (BEST F1 CHECKPOINT)")
        print("=" * 60)
        model_best = load_model_from_checkpoint(args.ckpt_best)
        model_best.predict_save_path = os.path.join(args.output_dir, 'full_predict_best.pt')
        trainer.predict(model_best, dataloaders=data_module.test_dataloader())
        
    # Run prediction for Last Checkpoint
    if args.ckpt_last and os.path.exists(args.ckpt_last):
        print("\n" + "=" * 60)
        print("STARTING PREDICTION (LAST CHECKPOINT)")
        print("=" * 60)
        model_last = load_model_from_checkpoint(args.ckpt_last)
        model_last.predict_save_path = os.path.join(args.output_dir, 'full_predict_last.pt')
        trainer.predict(model_last, dataloaders=data_module.test_dataloader())
    
    print("=" * 60)
    print("PREDICTION COMPLETED")
    print("=" * 60)


def create_argument_parser() -> argparse.ArgumentParser:
    """Create and configure argument parser."""
    parser = argparse.ArgumentParser(
        description='Predict MERRA2 GCN model to sum outputs over test set.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument('--ckpt_best', type=str, required=True, help='Path to best F1 model checkpoint (.ckpt file)')
    parser.add_argument('--ckpt_last', type=str, required=True, help='Path to last model checkpoint (.ckpt file)')
    
    # Data arguments
    parser.add_argument('--csv_file', type=str, default=DEFAULT_CSV_FILE)
    parser.add_argument('--stats_file', type=str, default=DEFAULT_STATS_FILE)
    parser.add_argument('--crop_size', type=int, nargs=2, default=[20, 20])
    
    # DataLoader arguments
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_steps', type=int, default=7)
    parser.add_argument('--num_workers', type=int, default=4)
    
    # Output
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save output tensors')
    
    # Set seed
    parser.add_argument('--seed', type=int, default=42)
    
    return parser


def main() -> None:
    """Main entry point."""
    parser = create_argument_parser()
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("MERRA2 GCN PREDICTION")
    print("=" * 60)
    for arg, value in vars(args).items():
        print(f"  {arg}: {value}")
    print("=" * 60 + "\n")
    
    predict_model(args)


if __name__ == "__main__":
    main()

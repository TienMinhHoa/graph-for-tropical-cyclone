#!/usr/bin/env python3
"""
Compare Test Results Across Multiple Checkpoints

This script reads CSV logs from multiple test runs and creates comparison tables.
Useful for comparing different methods (A0, A1, A2, etc.) or different epochs.
"""

import os
import pandas as pd
import argparse
from pathlib import Path
from typing import List, Dict
import glob


def find_test_log_files(base_dir: str, pattern: str = "**/metrics.csv") -> List[str]:
    """
    Find all test log CSV files matching the pattern.
    
    Args:
        base_dir: Base directory to search in
        pattern: Glob pattern for finding files
        
    Returns:
        List of file paths
    """
    search_path = os.path.join(base_dir, "**", "test_logs", "**", pattern)
    files = glob.glob(search_path, recursive=True)
    return sorted(files)


def parse_log_file(file_path: str) -> Dict:
    """
    Parse a single metrics.csv file.
    
    Args:
        file_path: Path to metrics.csv
        
    Returns:
        Dictionary with parsed metrics
    """
    try:
        df = pd.read_csv(file_path)
        
        # Get the last row (final metrics)
        if len(df) == 0:
            return None
        
        last_row = df.iloc[-1]
        
        # Extract method and version from path
        # Example path: /N/scratch/.../A0/test_logs/merra2_gcn_test/A0_version_A0_20x20_nobias_epoch=99-step=12800/metrics.csv
        path_parts = Path(file_path).parts
        
        # Find method (A0, A1, etc.)
        method = None
        for part in path_parts:
            if part.startswith('A') and len(part) <= 3 and part[1:].isdigit():
                method = part
                break
        
        # Find version info from path
        version = None
        for part in path_parts:
            if 'version_' in part or 'epoch=' in part:
                version = part
                break
        
        # Extract metrics
        metrics = {
            'method': method or 'Unknown',
            'version': version or 'Unknown',
            'file_path': file_path,
            'test_loss': last_row.get('test_loss', None),
            'test_acc': last_row.get('test_acc', None),
            'test_f1_class0': last_row.get('test_f1_class0', None),
            'test_f1_class1': last_row.get('test_f1_class1', None),
            'test_precision_class0': last_row.get('test_precision_class0', None),
            'test_precision_class1': last_row.get('test_precision_class1', None),
            'test_recall_class0': last_row.get('test_recall_class0', None),
            'test_recall_class1': last_row.get('test_recall_class1', None),
        }
        
        return metrics
        
    except Exception as e:
        print(f"Error parsing {file_path}: {e}")
        return None


def create_comparison_table(results: List[Dict], sort_by: str = 'test_acc') -> pd.DataFrame:
    """
    Create a comparison table from results.
    
    Args:
        results: List of result dictionaries
        sort_by: Column to sort by
        
    Returns:
        DataFrame with comparison results
    """
    df = pd.DataFrame(results)
    
    # Sort by specified metric (descending for accuracy, ascending for loss)
    if sort_by == 'test_loss':
        df = df.sort_values(by=sort_by, ascending=True)
    else:
        df = df.sort_values(by=sort_by, ascending=False)
    
    return df


def format_comparison_table(df: pd.DataFrame) -> str:
    """
    Format comparison table for display.
    
    Args:
        df: DataFrame with results
        
    Returns:
        Formatted string
    """
    # Select and rename columns for display
    display_cols = {
        'method': 'Method',
        'version': 'Version',
        'test_loss': 'Loss',
        'test_acc': 'Accuracy',
        'test_f1_class1': 'F1 (Class 1)',
        'test_precision_class1': 'Precision (Class 1)',
        'test_recall_class1': 'Recall (Class 1)',
    }
    
    df_display = df[list(display_cols.keys())].copy()
    df_display.columns = list(display_cols.values())
    
    # Format numeric columns
    numeric_cols = ['Loss', 'Accuracy', 'F1 (Class 1)', 'Precision (Class 1)', 'Recall (Class 1)']
    for col in numeric_cols:
        if col in df_display.columns:
            df_display[col] = df_display[col].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")
    
    return df_display.to_string(index=True)


def main():
    parser = argparse.ArgumentParser(
        description='Compare test results across multiple checkpoints',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--base_dir',
        type=str,
        default='/N/scratch/tnn3/TMHOA/GCN_bias',
        help='Base directory containing test logs'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='test_comparison.csv',
        help='Output CSV file for comparison results'
    )
    
    parser.add_argument(
        '--sort_by',
        type=str,
        default='test_acc',
        choices=['test_loss', 'test_acc', 'test_f1_class1', 'test_precision_class1', 'test_recall_class1'],
        help='Metric to sort by'
    )
    
    parser.add_argument(
        '--method',
        type=str,
        default=None,
        help='Filter by specific method (e.g., A0, A1, A2)'
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("TEST RESULTS COMPARISON")
    print("=" * 80)
    print(f"Base directory: {args.base_dir}")
    print(f"Sort by: {args.sort_by}")
    if args.method:
        print(f"Filter: Method = {args.method}")
    print()
    
    # Find all test log files
    print("Searching for test log files...")
    log_files = find_test_log_files(args.base_dir)
    print(f"Found {len(log_files)} test log files")
    print()
    
    # Parse all log files
    print("Parsing test results...")
    results = []
    for log_file in log_files:
        result = parse_log_file(log_file)
        if result:
            # Apply method filter if specified
            if args.method is None or result['method'] == args.method:
                results.append(result)
    
    print(f"Successfully parsed {len(results)} test results")
    print()
    
    if len(results) == 0:
        print("No results found!")
        return
    
    # Create comparison table
    df = create_comparison_table(results, sort_by=args.sort_by)
    
    # Save to CSV
    df.to_csv(args.output, index=False)
    print(f"✓ Saved comparison table to: {args.output}")
    print()
    
    # Display formatted table
    print("=" * 80)
    print("COMPARISON RESULTS")
    print("=" * 80)
    print(format_comparison_table(df))
    print("=" * 80)
    print()
    
    # Summary statistics by method
    if 'method' in df.columns and len(df['method'].unique()) > 1:
        print("=" * 80)
        print("SUMMARY BY METHOD")
        print("=" * 80)
        
        summary = df.groupby('method').agg({
            'test_loss': ['mean', 'std', 'min'],
            'test_acc': ['mean', 'std', 'max'],
            'test_f1_class1': ['mean', 'std', 'max'],
        }).round(4)
        
        print(summary)
        print("=" * 80)


if __name__ == "__main__":
    main()


# Example usage:
# python compare_results.py --base_dir /N/scratch/tnn3/TMHOA/GCN_bias --sort_by test_acc
# python compare_results.py --method A0
# python compare_results.py --sort_by test_f1_class1 --output best_f1_results.csv

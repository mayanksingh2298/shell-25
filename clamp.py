#!/usr/bin/env python3
"""
Clamp small values in submission.csv to zero.

Usage: python clamp.py <threshold>
Example: python clamp.py 0.1

Reads submission.csv and creates submission_clamped.csv where all values
with absolute value less than the threshold are set to 0.
"""

import sys
import pandas as pd
import numpy as np

def main():
    if len(sys.argv) != 2:
        print("Usage: python clamp.py <threshold>")
        print("Example: python clamp.py 0.1")
        sys.exit(1)
    
    try:
        threshold = float(sys.argv[1])
    except ValueError:
        print(f"Error: '{sys.argv[1]}' is not a valid number")
        sys.exit(1)
    
    if threshold < 0:
        print("Error: Threshold must be non-negative")
        sys.exit(1)
    
    # Read submission file
    try:
        df = pd.read_csv('submission.csv')
        print(f"Loaded submission.csv with shape: {df.shape}")
    except FileNotFoundError:
        print("Error: submission.csv not found")
        sys.exit(1)
    except Exception as e:
        print(f"Error reading submission.csv: {e}")
        sys.exit(1)
    
    # Get blend property columns (all columns except ID)
    blend_cols = [col for col in df.columns if col != 'ID']
    print(f"Found {len(blend_cols)} blend property columns")
    
    # Count values that will be clamped
    original_values = df[blend_cols].values
    mask = np.abs(original_values) < threshold
    num_clamped = np.sum(mask)
    total_values = original_values.size
    
    print(f"Threshold: {threshold}")
    print(f"Values to be clamped: {num_clamped:,} out of {total_values:,} ({num_clamped/total_values*100:.2f}%)")
    
    # Create clamped version
    df_clamped = df.copy()
    
    # Apply clamping to each blend property column
    for col in blend_cols:
        original_col = df_clamped[col].copy()
        df_clamped[col] = np.where(np.abs(df_clamped[col]) < threshold, 0.0, df_clamped[col])
        
        # Count changes in this column
        changes = np.sum(original_col != df_clamped[col])
        if changes > 0:
            print(f"  {col}: {changes} values clamped")
    
    # Save clamped version
    output_file = 'submission_clamped.csv'
    df_clamped.to_csv(output_file, index=False)
    print(f"\nSaved clamped submission to: {output_file}")
    
    # Show some statistics
    print(f"\nStatistics comparison:")
    print(f"Original - Mean: {original_values.mean():.6f}, Std: {original_values.std():.6f}")
    clamped_values = df_clamped[blend_cols].values
    print(f"Clamped  - Mean: {clamped_values.mean():.6f}, Std: {clamped_values.std():.6f}")
    
    # Show zero count
    original_zeros = np.sum(original_values == 0.0)
    clamped_zeros = np.sum(clamped_values == 0.0)
    print(f"Zero values - Original: {original_zeros}, Clamped: {clamped_zeros} (+{clamped_zeros - original_zeros})")

if __name__ == "__main__":
    main() 
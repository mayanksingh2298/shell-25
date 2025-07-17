#!/usr/bin/env python3
"""
Clamp small values in submission.csv to zero.

Usage: python clamp.py <threshold> <column_indices>
Example: python clamp.py 0.1 0        (single column)
Example: python clamp.py 0.1 0,2,4    (multiple columns)

Reads submission.csv and creates submission_clamped.csv where all values
with absolute value less than the threshold are set to 0 in the specified column(s).
Column indices are 0-based among blend property columns (excluding ID).
Use comma-separated values for multiple columns.
"""

import sys
import pandas as pd
import numpy as np

def main():
    if len(sys.argv) != 3:
        print("Usage: python clamp.py <threshold> <column_indices>")
        print("Example: python clamp.py 0.1 0        (single column)")
        print("Example: python clamp.py 0.1 0,2,4    (multiple columns)")
        print("Column indices are 0-based among blend property columns (excluding ID)")
        sys.exit(1)
    
    try:
        threshold = float(sys.argv[1])
    except ValueError:
        print(f"Error: '{sys.argv[1]}' is not a valid number")
        sys.exit(1)
    
    # Parse comma-separated column indices
    try:
        column_indices_str = sys.argv[2].strip()
        if ',' in column_indices_str:
            column_indices = [int(x.strip()) for x in column_indices_str.split(',')]
        else:
            column_indices = [int(column_indices_str)]
    except ValueError:
        print(f"Error: '{sys.argv[2]}' contains invalid integers")
        print("Use comma-separated integers like: 0,2,4")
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
    print(f"Found {len(blend_cols)} blend property columns: {blend_cols}")
    
    # Validate all column indices
    invalid_indices = [idx for idx in column_indices if idx < 0 or idx >= len(blend_cols)]
    if invalid_indices:
        print(f"Error: Column indices {invalid_indices} are out of range. Valid range: 0-{len(blend_cols)-1}")
        sys.exit(1)
    
    # Remove duplicates and sort
    column_indices = sorted(list(set(column_indices)))
    
    # Get the target columns
    target_cols = [blend_cols[idx] for idx in column_indices]
    print(f"Target columns: {target_cols} (indices {column_indices})")
    
    # Create clamped version
    df_clamped = df.copy()
    
    total_clamped = 0
    # Apply clamping to each target column
    for idx, col in zip(column_indices, target_cols):
        original_col = df_clamped[col].copy()
        original_values = original_col.values
        
        # Count values that will be clamped in this column
        mask = np.abs(original_values) < threshold
        num_clamped = np.sum(mask)
        total_values = original_values.size
        
        print(f"\nColumn '{col}' (index {idx}):")
        print(f"  Values to be clamped: {num_clamped:,} out of {total_values:,} ({num_clamped/total_values*100:.2f}%)")
        
        # Apply clamping
        df_clamped[col] = np.where(np.abs(df_clamped[col]) < threshold, 0.0, df_clamped[col])
        
        # Count actual changes
        changes = np.sum(original_col != df_clamped[col])
        print(f"  Values actually clamped: {changes}")
        total_clamped += changes
        
        # Show statistics for this column
        clamped_values = df_clamped[col].values
        print(f"  Original - Mean: {original_values.mean():.6f}, Std: {original_values.std():.6f}")
        print(f"  Clamped  - Mean: {clamped_values.mean():.6f}, Std: {clamped_values.std():.6f}")
        
        # Show zero count for this column
        original_zeros = np.sum(original_values == 0.0)
        clamped_zeros = np.sum(clamped_values == 0.0)
        print(f"  Zero values - Original: {original_zeros}, Clamped: {clamped_zeros} (+{clamped_zeros - original_zeros})")
    
    # Save clamped version
    output_file = f'submission_clamped.csv'
    df_clamped.to_csv(output_file, index=False)
    
    print(f"\n" + "="*50)
    print(f"SUMMARY:")
    print(f"Threshold: {threshold}")
    print(f"Columns processed: {len(target_cols)}")
    print(f"Total values clamped: {total_clamped:,}")
    print(f"Saved clamped submission to: {output_file}")

if __name__ == "__main__":
    main() 
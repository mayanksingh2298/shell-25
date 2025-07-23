#!/usr/bin/env python3
"""
Fixed Clamping Script - Clamps specific rows to zero based on config

This script clamps specific rows in specific columns to zero based on a config
defined at the top of the file. No command line arguments needed.
"""

import pandas as pd
import numpy as np

# =============================================================================
# CONFIGURATION - SPECIFIC ROWS TO CLAMP BY COLUMN
# =============================================================================

CLAMPING_CONFIG = {
    'BlendProperty1': [37, 53, 70, 146, 193, 261, 358, 379, 405, 406, 427, 432, 440],
    'BlendProperty2': [],  # No rows clamped
    'BlendProperty3': [],  # No rows clamped
    'BlendProperty4': [2, 7, 13, 34, 37, 56, 109, 150, 161, 167, 171, 194, 243, 269, 283, 291, 444, 457, 483],
    'BlendProperty5': [6, 53, 87, 158, 187, 500],
    'BlendProperty6': [],  # No rows clamped
    'BlendProperty7': [22, 25, 34, 39, 62, 71, 72, 75, 96, 121, 123, 126, 146, 147, 152, 157, 158, 186, 195, 203, 251, 283, 291, 325, 330, 359, 368, 396, 407, 410, 422, 424, 425, 433, 436, 440, 450, 459, 463, 475, 490],
    'BlendProperty8': [5, 6, 11, 20, 33, 38, 71, 88, 97, 127, 136, 138, 142, 171, 175, 185, 195, 237, 241, 256, 270, 274, 301, 303, 321, 329, 339, 363, 365, 401, 405, 432, 435, 471, 478],
    # 'BlendProperty9': [23, 24, 56, 69, 81, 98, 99, 113, 120, 134, 147, 149, 164, 182, 214, 222, 237, 241, 242, 250, 271, 273, 277, 289, 292, 354, 358, 359, 363, 374, 389, 402, 408, 410, 421, 454, 458, 460, 463, 467, 472, 493],
    'BlendProperty9': [], # directly do 0.12 clamping
    'BlendProperty10': []  # No rows clamped
}

# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    """Main function to apply fixed clamping based on config"""
    
    print("🔧 FIXED CLAMPING SCRIPT")
    print("="*50)
    
    # Read submission file
    try:
        df = pd.read_csv('submission.csv')
        print(f"Loaded submission.csv with shape: {df.shape}")
    except FileNotFoundError:
        print("Error: submission.csv not found")
        return
    except Exception as e:
        print(f"Error reading submission.csv: {e}")
        return
    
    # Validate that all columns in config exist in the dataframe
    missing_cols = [col for col in CLAMPING_CONFIG.keys() if col not in df.columns]
    if missing_cols:
        print(f"Error: Columns {missing_cols} not found in submission.csv")
        print(f"Available columns: {list(df.columns)}")
        return
    
    # Create clamped version
    df_clamped = df.copy()
    
    total_clamped = 0
    total_rows_processed = 0
    
    print(f"\nApplying fixed clamping based on config...")
    print("-" * 50)
    
    # Apply clamping for each column
    for col, row_ids in CLAMPING_CONFIG.items():
        if not row_ids:  # Skip if no rows to clamp
            print(f"{col}: No rows to clamp")
            continue
        
        print(f"\n{col}:")
        print(f"  Rows to clamp: {len(row_ids)}")
        
        # Validate that all row IDs exist
        max_row_id = df['ID'].max()
        invalid_rows = [rid for rid in row_ids if rid > max_row_id]
        if invalid_rows:
            print(f"  Warning: Row IDs {invalid_rows} exceed maximum row ID ({max_row_id})")
            row_ids = [rid for rid in row_ids if rid <= max_row_id]
        
        if not row_ids:
            print(f"  No valid rows to clamp")
            continue
        
        # Get original values for these rows
        original_values = []
        clamped_count = 0
        
        for row_id in row_ids:
            # Find the row with this ID
            row_mask = df['ID'] == row_id
            if row_mask.any():
                original_val = df.loc[row_mask, col].iloc[0]
                original_values.append(original_val)
                
                # Apply clamping
                df_clamped.loc[row_mask, col] = 0.0
                clamped_count += 1
                total_clamped += 1
            else:
                print(f"    Warning: Row ID {row_id} not found")
        
        total_rows_processed += len(row_ids)
        
        if original_values:
            print(f"  Rows actually clamped: {clamped_count}")
            print(f"  Original values range: [{min(original_values):.6f}, {max(original_values):.6f}]")
            print(f"  Original values mean: {np.mean(original_values):.6f}")
            print(f"  Row IDs: {row_ids}")
    
    # Save clamped version
    output_file = 'submission_clamped_fixed.csv'
    df_clamped.to_csv(output_file, index=False)
    
    print(f"\n" + "="*50)
    print(f"SUMMARY:")
    print(f"Total rows processed: {total_rows_processed}")
    print(f"Total values clamped: {total_clamped}")
    print(f"Saved clamped submission to: {output_file}")
    
    # Show summary by column
    print(f"\nClamping summary by column:")
    for col, row_ids in CLAMPING_CONFIG.items():
        if row_ids:
            print(f"  {col}: {len(row_ids)} rows clamped")
        else:
            print(f"  {col}: 0 rows clamped")

if __name__ == "__main__":
    main() 
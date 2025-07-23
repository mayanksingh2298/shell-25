import pandas as pd
import numpy as np
import sys

final_path = "final.csv" # path to non clamped final file
base_path = "final_base1.csv" # path to clamped final file
base2_path = "final_base2.csv" # another clamped and old final file for extra squeeze
output_path = "final_anal_output.csv"


# Read the files
df_final = pd.read_csv(final_path)
df_base = pd.read_csv(base_path)
df_base2 = pd.read_csv(base2_path)

property_cols = [col for col in df_final.columns if col.startswith("BlendProperty")]

# Build output columns
output_cols = ["ID"]
for i in range(1, 11):
    output_cols.extend([
        f"BlendProperty{i}_final",
        f"BlendProperty{i}_base",
        f"BlendProperty{i}_base2"
    ])

# Build output DataFrame
out_rows = []

for idx in range(len(df_final)):
    row_id = df_final.loc[idx, "ID"]
    row = {"ID": row_id}
    any_zero = False
    any_zero_in_base = False
    for i, prop in enumerate(property_cols, 1):
        v_final = df_final.loc[idx, prop]
        v_base = df_base.loc[idx, prop]
        v_base2 = df_base2.loc[idx, prop]
        row[f"BlendProperty{i}_final"] = v_final
        row[f"BlendProperty{i}_base"] = v_base
        row[f"BlendProperty{i}_base2"] = v_base2
        if v_final == 0 or v_base == 0 or v_base2 == 0:
            any_zero = True
        if v_base == 0:
            any_zero_in_base = True
    row["_any_zero"] = any_zero
    row["_any_zero_in_base"] = any_zero_in_base
    out_rows.append(row)

out_df = pd.DataFrame(out_rows)

# First filter: any property is 0 in any file
mask_any_zero = out_df["_any_zero"]

# Second filter: for each property, find indices where property is 0 in base or base2, get min/max of abs(final), include all rows where abs(final) is in [min, max]
mask_minmax = np.zeros(len(out_df), dtype=bool)
for i in range(1, 11):
    prop = f"BlendProperty{i}"
    zero_idx = ((df_base[prop] == 0) | (df_base2[prop] == 0)).values
    if not np.any(zero_idx):
        continue
    abs_final = np.abs(df_final[prop].values)
    min_abs = abs_final[zero_idx].min()
    max_abs = abs_final[zero_idx].max()
    # For all rows, check if abs(final) is in [min_abs, max_abs]
    mask = (abs_final >= min_abs) & (abs_final <= max_abs)
    mask_minmax |= mask

    print(f"Property {i} | min_abs: {min_abs} | max_abs: {max_abs}")

# Union of both filters
mask = mask_any_zero | mask_minmax

# Additional filter: exclude rows where base has any zero values
mask = mask & ~out_df["_any_zero_in_base"]

# Write output
out_df.loc[mask, output_cols].to_csv(output_path, index=False) 
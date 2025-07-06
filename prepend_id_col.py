import pandas as pd
import sys

def prepend_id_column(input_file, output_file=None):
    """
    Prepends an ID column to a CSV file.
    
    Args:
        input_file (str): Path to the input CSV file
        output_file (str, optional): Path to the output CSV file. If None, overwrites the input file.
    """
    # Read the input CSV file
    df = pd.read_csv(input_file)
    
    # Create a new ID column (starting from 1)
    df.insert(0, 'ID', range(1, len(df) + 1))
    
    # Determine the output file path
    if output_file is None:
        output_file = input_file
    
    # Save the modified dataframe to the output file
    df.to_csv(output_file, index=False)
    print(f"Added ID column to {len(df)} rows and saved to {output_file}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python prepend_id_col.py input_file.csv [output_file.csv]")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    prepend_id_column(input_file, output_file)

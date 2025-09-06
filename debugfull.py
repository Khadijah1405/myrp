#!/usr/bin/env python3
"""
Simple debug script to check for missing values in CSV file
"""

import pandas as pd

def check_missing_data(csv_path):
    print(f"Analyzing missing data in: {csv_path}")
    print("=" * 60)
    
    # Load CSV with different strategies to see what's happening
    print("1. Loading with default pandas settings:")
    df_default = pd.read_csv(csv_path, low_memory=False)
    
    print("2. Loading with keep_default_na=False:")
    df_no_na = pd.read_csv(csv_path, low_memory=False, keep_default_na=False)
    
    print(f"\nDataset shape: {df_default.shape[0]} rows, {df_default.shape[1]} columns")
    
    # Focus on the clinical columns we care about
    clinical_columns = [
        'Chief Complaint',
        'History of Present Illness', 
        'Past Medical History',
        'Physical Exam',
        'Pertinent Results',
        'hcup_primary_description'
    ]
    
    print("\n=== MISSING DATA ANALYSIS ===")
    for col in clinical_columns:
        if col in df_default.columns:
            # Default pandas loading
            default_na = df_default[col].isna().sum()
            default_empty = (df_default[col] == '').sum()
            
            # No default NaN loading
            no_na_na = df_no_na[col].isna().sum()
            no_na_empty = (df_no_na[col] == '').sum()
            
            print(f"\n{col}:")
            print(f"  Default loading: {default_na} NaN, {default_empty} empty strings")
            print(f"  No auto-NaN:     {no_na_na} NaN, {no_na_empty} empty strings")
            
            # Show some actual values to debug
            if default_na > 0 or no_na_empty > 0:
                print(f"  Sample non-null values:")
                sample_vals = df_no_na[col].dropna().head(3).tolist()
                for i, val in enumerate(sample_vals):
                    val_preview = str(val)[:80] + "..." if len(str(val)) > 80 else str(val)
                    print(f"    [{i+1}]: '{val_preview}'")
        else:
            print(f"\n{col}: COLUMN NOT FOUND")
    
    # Check for completely empty rows
    print(f"\n=== ROW ANALYSIS ===")
    clinical_cols_present = [col for col in clinical_columns if col in df_default.columns]
    
    if clinical_cols_present:
        # Rows where ALL clinical columns are empty/null
        all_empty_mask = df_default[clinical_cols_present].isna().all(axis=1)
        all_empty_count = all_empty_mask.sum()
        print(f"Rows with ALL clinical fields empty: {all_empty_count}")
        
        # Rows where ANY clinical column is empty/null
        any_empty_mask = df_default[clinical_cols_present].isna().any(axis=1)
        any_empty_count = any_empty_mask.sum()
        print(f"Rows with ANY clinical field empty: {any_empty_count}")
        
        # Show which rows have issues
        if any_empty_count > 0:
            print(f"\nFirst 10 problematic row indices: {df_default[any_empty_mask].index[:10].tolist()}")
    
    # Check what pandas considers as NaN by default
    print(f"\n=== PANDAS DEFAULT NaN VALUES ===")
    print("By default, pandas treats these as NaN:")
    print("['', '#N/A', '#N/A N/A', '#NA', '-1.#IND', '-1.#QNAN', '-NaN', '-nan',")
    print(" '1.#IND', '1.#QNAN', '<NA>', 'N/A', 'NA', 'NULL', 'NaN', 'None',")
    print(" 'n/a', 'nan', 'null']")
    
    return df_default, df_no_na

# Run the analysis
if __name__ == "__main__":
    csv_file = "textfinal_hcup_categories_FIXED.csv"
    
    try:
        df_default, df_no_na = check_missing_data(csv_file)
        print(f"\nAnalysis complete. Use df_default and df_no_na to investigate further.")
    except FileNotFoundError:
        print(f"Error: File '{csv_file}' not found.")
    except Exception as e:
        print(f"Error reading file: {e}")
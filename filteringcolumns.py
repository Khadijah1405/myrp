#!/usr/bin/env python3
"""
STEP 1: Data Preparation for Medical Diagnosis Prediction
- Filters columns to remove information leakage
- Cleans data and creates train/val/test splits
- Prepares data for QA formatting
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def main():
    print("🏥 STEP 1: DATA PREPARATION FOR MEDICAL DIAGNOSIS")
    print("=" * 60)
    
    # Input file
    input_file = "textfinal_hcup_categories_FIXED.csv"
    
    print(f"Loading dataset from: {input_file}")
    
    # Load dataset with proper handling of mixed types
    try:
        df = pd.read_csv(input_file, low_memory=False)
        print(f"✓ Loaded dataset with shape: {df.shape}")
    except FileNotFoundError:
        print(f"❌ Error: {input_file} not found!")
        print("Please make sure the file exists in the current directory.")
        return
    
    print(f"Original columns ({len(df.columns)}): {list(df.columns)}")
    
    # STEP 1.1: Filter columns to keep only relevant ones (no information leakage)
    print(f"\n📋 STEP 1.1: Filtering columns...")
    
    # Essential input features (no information leakage)
    input_columns = [
        'subject_id',           # Patient ID
        'hadm_id',             # Hospital admission ID
        'Sex',  
        'Service',             # Admitting service
        'Allergies',          # Known allergies               # Patient sex
        'Chief Complaint',     # Main complaint
        'History of Present Illness',  # Current illness history
        'Past Medical History', # Previous medical history
        'Physical Exam',       # Physical examination findings
        'Pertinent Results',
        'Brief Hospital Course',
        'Medications on Admission'   # Lab/imaging results

    ]
    
    # Target variables
    target_columns = [
        'hcup_primary_description',  # This is our main target
        'hcup_primary_category'      # Secondary target (numeric)
    ]
    
    # Combine columns to keep
    columns_to_keep = input_columns + target_columns
    
    # Filter to existing columns
    available_columns = [col for col in columns_to_keep if col in df.columns]
    missing_columns = set(columns_to_keep) - set(available_columns)
    
    if missing_columns:
        print(f"⚠️  Warning: Missing columns: {missing_columns}")
    
    # Filter dataframe
    df_filtered = df[available_columns].copy()
    
    print(f"✓ Filtered to {len(df_filtered.columns)} columns")
    print(f"Kept columns: {list(df_filtered.columns)}")
    
    # STEP 1.2: Clean and validate data
    print(f"\n🧹 STEP 1.2: Cleaning data...")
    
    print(f"Initial dataset size: {len(df_filtered):,}")
    
    # Remove rows without target diagnosis
    df_clean = df_filtered.dropna(subset=['hcup_primary_description']).copy()
    print(f"After removing missing targets: {len(df_clean):,}")
    
    # Fill missing text fields with empty string
    text_columns = ['Chief Complaint', 'History of Present Illness', 
                   'Past Medical History', 'Physical Exam', 'Pertinent Results', 'Allergies']
    
    for col in text_columns:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].fillna('')
            # Basic text cleaning
            df_clean[col] = df_clean[col].astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
    
    # Show target distribution
    print(f"\n📊 Target diagnosis distribution (top 10):")
    target_counts = df_clean['hcup_primary_description'].value_counts()
    for i, (diagnosis, count) in enumerate(target_counts.head(10).items(), 1):
        print(f"  {i:2d}. {diagnosis} ({count:,} cases)")
    
    print(f"\nTotal unique diagnoses: {len(target_counts)}")
    
    # STEP 1.3: Create train/validation/test splits
    print(f"\n🔄 STEP 1.3: Creating dataset splits...")
    
    # Split by patients to avoid data leakage
    unique_patients = df_clean['subject_id'].unique()
    print(f"Total unique patients: {len(unique_patients):,}")
    
    # First split: train+val vs test (85% vs 15%)
    train_val_patients, test_patients = train_test_split(
        unique_patients, test_size=0.15, random_state=42
    )
    
    # Second split: train vs val (70% vs 15% of total)
    train_patients, val_patients = train_test_split(
        train_val_patients, test_size=0.176, random_state=42  # 0.15/0.85 ≈ 0.176
    )
    
    # Create dataset splits
    train_df = df_clean[df_clean['subject_id'].isin(train_patients)].copy()
    val_df = df_clean[df_clean['subject_id'].isin(val_patients)].copy()
    test_df = df_clean[df_clean['subject_id'].isin(test_patients)].copy()
    
    print(f"Dataset splits:")
    print(f"  Train: {len(train_df):,} samples ({len(train_patients):,} patients)")
    print(f"  Val:   {len(val_df):,} samples ({len(val_patients):,} patients)")
    print(f"  Test:  {len(test_df):,} samples ({len(test_patients):,} patients)")
    
    # STEP 1.4: Save processed datasets
    print(f"\n💾 STEP 1.4: Saving processed datasets...")
    
    train_df.to_csv('train_dataset.csv', index=False)
    val_df.to_csv('val_dataset.csv', index=False)
    test_df.to_csv('test_dataset.csv', index=False)
    
    print(f"✓ Saved train_dataset.csv ({len(train_df):,} samples)")
    print(f"✓ Saved val_dataset.csv ({len(val_df):,} samples)")
    print(f"✓ Saved test_dataset.csv ({len(test_df):,} samples)")
    
    # Summary
    print(f"\n🎉 STEP 1 COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"✓ Data cleaned and filtered")
    print(f"✓ Target: hcup_primary_description ({len(target_counts)} unique values)")
    print(f"✓ Train/Val/Test splits created")
    print(f"✓ Ready for Step 2: QA Formatting")
    print(f"\nNext: Run 'python step2_qa_formatting.py'")

if __name__ == "__main__":
    main()
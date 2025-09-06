import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import json
from collections import Counter
import re

def clean_text(text):
    """Clean and normalize text fields."""
    if pd.isna(text) or text == '' or str(text).lower() in ['nan', 'none', 'unknown']:
        return ""
    
    # Convert to string and basic cleaning
    text = str(text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters that might interfere
    text = re.sub(r'[^\w\s\.,;:()\-/]', '', text)
    return text.strip()

def create_patient_context(row):
    """
    Create comprehensive patient context from discharge summary sections.
    Based on your MIMIC-IV data structure.
    """
    
    # Extract and clean key sections
    chief_complaint = clean_text(row.get('Chief Complaint', ''))
    history_present = clean_text(row.get('History of Present Illness', ''))
    past_medical = clean_text(row.get('Past Medical History', ''))
    physical_exam = clean_text(row.get('Physical Exam', ''))
    pertinent_results = clean_text(row.get('Pertinent Results', ''))
    brief_course = clean_text(row.get('Brief Hospital Course', ''))
    
    # Additional context
    sex = clean_text(row.get('Sex', ''))
    service = clean_text(row.get('Service', ''))
    allergies = clean_text(row.get('Allergies', ''))
    
    # Build patient summary - prioritize most diagnostic sections
    context_parts = []
    
    if sex:
        context_parts.append(f"Patient Sex: {sex}")
    
    if service:
        context_parts.append(f"Service: {service}")
    
    if chief_complaint:
        context_parts.append(f"Chief Complaint: {chief_complaint}")
    
    if history_present:
        context_parts.append(f"History of Present Illness: {history_present}")
    
    if past_medical:
        context_parts.append(f"Past Medical History: {past_medical}")
    
    if allergies and allergies.lower() not in ['nkda', 'no known drug allergies']:
        context_parts.append(f"Allergies: {allergies}")
    
    if physical_exam:
        context_parts.append(f"Physical Exam: {physical_exam}")
    
    if pertinent_results:
        context_parts.append(f"Pertinent Results: {pertinent_results}")
    
    if brief_course:
        context_parts.append(f"Hospital Course: {brief_course}")
    
    return "\n\n".join(context_parts)

def prepare_llama_training_data(csv_file, top_n_categories=100):
    """
    Prepare your MIMIC-IV HCUP data for LLaMA fine-tuning.
    """
    
    print("🔄 Loading MIMIC-IV data...")
    # Handle mixed types warning
    df = pd.read_csv(csv_file, low_memory=False)
    
    print(f"📊 Raw Data Overview:")
    print(f"   Total samples: {len(df):,}")
    print(f"   Unique patients: {df['subject_id'].nunique():,}")
    print(f"   Unique admissions: {df['hadm_id'].nunique():,}")
    
    # Get top N categories
    category_counts = df['hcup_primary_category'].value_counts()
    top_categories = category_counts.head(top_n_categories).index.tolist()
    
    print(f"\n🎯 Category Selection:")
    print(f"   Top {top_n_categories} categories cover: {category_counts.head(top_n_categories).sum():,} samples")
    print(f"   Coverage: {category_counts.head(top_n_categories).sum()/len(df)*100:.1f}%")
    print(f"   Remaining samples: {len(df) - category_counts.head(top_n_categories).sum():,}")
    
    # Create target variable
    df['target_category'] = df['hcup_primary_category'].apply(
        lambda x: x if x in top_categories else "Other_Rare_Condition"
    )
    
    # Count final distribution
    final_counts = df['target_category'].value_counts()
    print(f"\n📋 Final Dataset:")
    print(f"   Total categories: {len(final_counts)} ({top_n_categories} specific + 1 'Other')")
    print(f"   'Other' category: {final_counts.get('Other_Rare_Condition', 0):,} samples")
    
    # Show top categories
    print(f"\n🔝 Top 10 categories in final dataset:")
    for i, (category, count) in enumerate(final_counts.head(10).items()):
        percentage = count/len(df)*100
        print(f"   {i+1:2d}. {category}: {count:,} samples ({percentage:.1f}%)")
    
    def create_qa_format(row):
        """
        Convert MIMIC-IV record to QA format for fine-tuning.
        """
        # Create comprehensive patient context
        patient_info = create_patient_context(row)
        
        # Medical diagnosis question
        question = "Based on the following patient information, what is the primary diagnosis category?"
        
        # Format as instruction-following format (Alpaca style)
        qa_pair = {
            "instruction": question,
            "input": patient_info,
            "output": row['target_category']
        }
        
        return qa_pair
    
    # Check for missing critical data
    print(f"\n🔍 Data Quality Check:")
    critical_columns = ['Chief Complaint', 'History of Present Illness', 'hcup_primary_category']
    
    for col in critical_columns:
        missing = df[col].isna().sum()
        empty = (df[col] == '').sum() if col in df.columns else 0
        print(f"   {col}: {missing:,} missing, {empty:,} empty")
    
    # Remove rows with completely missing diagnosis info
    before_filtering = len(df)
    df = df[df['hcup_primary_category'].notna()]
    df = df[df['hcup_primary_category'] != '']
    
    print(f"   Filtered out {before_filtering - len(df):,} rows with missing diagnosis")
    print(f"   Remaining samples: {len(df):,}")
    
    # Create QA pairs
    print(f"\n🔄 Creating QA format...")
    qa_data = []
    skipped = 0
    
    for idx, row in df.iterrows():
        try:
            qa_pair = create_qa_format(row)
            
            # Basic quality check - ensure we have some patient info
            if len(qa_pair['input'].strip()) < 50:  # Very minimal content
                skipped += 1
                continue
                
            qa_data.append(qa_pair)
            
            if len(qa_data) % 10000 == 0:
                print(f"   Processed {len(qa_data):,} samples...")
                
        except Exception as e:
            print(f"   Error processing row {idx}: {e}")
            skipped += 1
            continue
    
    print(f"   Created {len(qa_data):,} QA pairs")
    print(f"   Skipped {skipped:,} samples due to insufficient data")
    
    # Convert to DataFrame for easier handling
    qa_df = pd.DataFrame(qa_data)
    
    # Final category distribution check
    final_target_counts = qa_df['output'].value_counts()
    print(f"\n📊 Final QA Dataset Categories:")
    print(f"   Total categories: {len(final_target_counts)}")
    print(f"   Smallest category: {final_target_counts.min():,} samples")
    print(f"   Largest category: {final_target_counts.max():,} samples")
    
    # Stratified split to maintain class distribution
    print(f"\n🔄 Creating train/validation/test splits...")
    
    try:
        # First split: 70% train, 30% temp
        train_df, temp_df = train_test_split(
            qa_df, 
            test_size=0.3, 
            stratify=qa_df['output'], 
            random_state=42
        )
        
        # Second split: 15% val, 15% test from the 30% temp
        val_df, test_df = train_test_split(
            temp_df, 
            test_size=0.5, 
            stratify=temp_df['output'], 
            random_state=42
        )
        
        print(f"📊 Split Results:")
        print(f"   Training set: {len(train_df):,} samples ({len(train_df)/len(qa_df)*100:.1f}%)")
        print(f"   Validation set: {len(val_df):,} samples ({len(val_df)/len(qa_df)*100:.1f}%)")
        print(f"   Test set: {len(test_df):,} samples ({len(test_df)/len(qa_df)*100:.1f}%)")
        
    except ValueError as e:
        print(f"⚠️ Error in stratified split (likely due to rare categories): {e}")
        print("   Using random split instead...")
        
        # Fallback to random split
        train_df, temp_df = train_test_split(qa_df, test_size=0.3, random_state=42)
        val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)
        
        print(f"   Training set: {len(train_df):,} samples")
        print(f"   Validation set: {len(val_df):,} samples")
        print(f"   Test set: {len(test_df):,} samples")
    
    # Save datasets in JSONL format (required for most fine-tuning frameworks)
    print(f"\n💾 Saving datasets...")
    train_df.to_json('mimic_train_data.jsonl', orient='records', lines=True)
    val_df.to_json('mimic_val_data.jsonl', orient='records', lines=True)
    test_df.to_json('mimic_test_data.jsonl', orient='records', lines=True)
    
    # Also save as regular JSON for easier inspection
    train_df.head(100).to_json('sample_train_data.json', orient='records', indent=2)
    
    print(f"   ✅ mimic_train_data.jsonl - {len(train_df):,} samples")
    print(f"   ✅ mimic_val_data.jsonl - {len(val_df):,} samples") 
    print(f"   ✅ mimic_test_data.jsonl - {len(test_df):,} samples")
    print(f"   ✅ sample_train_data.json - 100 sample records for inspection")
    
    # Generate category mapping
    category_mapping = {cat: idx for idx, cat in enumerate(sorted(final_target_counts.index))}
    with open('category_mapping.json', 'w') as f:
        json.dump(category_mapping, f, indent=2)
    
    print(f"   ✅ category_mapping.json - {len(category_mapping)} categories")
    
    # Generate training statistics
    generate_training_stats(train_df, val_df, test_df, category_mapping)
    
    return train_df, val_df, test_df

def generate_training_stats(train_df, val_df, test_df, category_mapping):
    """
    Generate detailed statistics for training planning.
    """
    print(f"\n📊 DETAILED TRAINING STATISTICS:")
    print(f"="*70)
    
    # Class distribution in training set
    train_counts = train_df['output'].value_counts()
    
    print(f"Training set class distribution (top 15):")
    for i, (category, count) in enumerate(train_counts.head(15).items()):
        percentage = count/len(train_df)*100
        print(f"  {i+1:2d}. {category[:50]:<50} {count:>6,} samples ({percentage:4.1f}%)")
    
    if len(train_counts) > 15:
        print(f"  ... and {len(train_counts)-15} more categories")
    
    # Calculate class weights for handling imbalance
    total_samples = len(train_df)
    n_classes = len(train_counts)
    class_weights = {}
    
    for category, count in train_counts.items():
        weight = total_samples / (n_classes * count)
        class_weights[category] = weight
    
    # Save class weights
    with open('class_weights.json', 'w') as f:
        json.dump(class_weights, f, indent=2)
    
    print(f"\n⚖️ Class Imbalance Analysis:")
    min_samples = train_counts.min()
    max_samples = train_counts.max()
    print(f"   Smallest class: {min_samples:,} samples")
    print(f"   Largest class: {max_samples:,} samples") 
    print(f"   Imbalance ratio: {max_samples/min_samples:.1f}:1")
    print(f"   Class weights saved to 'class_weights.json'")
    
    # Text length analysis
    print(f"\n📝 Input Text Length Analysis:")
    input_lengths = train_df['input'].str.len()
    print(f"   Average input length: {input_lengths.mean():.0f} characters")
    print(f"   Median input length: {input_lengths.median():.0f} characters")
    print(f"   90th percentile: {input_lengths.quantile(0.9):.0f} characters")
    print(f"   Max input length: {input_lengths.max():,} characters")
    
    # Save comprehensive statistics
    stats = {
        "dataset_summary": {
            "train_samples": len(train_df),
            "val_samples": len(val_df),
            "test_samples": len(test_df),
            "total_categories": len(category_mapping),
            "imbalance_ratio": float(max_samples/min_samples)
        },
        "text_statistics": {
            "avg_input_length": float(input_lengths.mean()),
            "median_input_length": float(input_lengths.median()),
            "p90_input_length": float(input_lengths.quantile(0.9)),
            "max_input_length": int(input_lengths.max())
        },
        "class_distribution": train_counts.to_dict()
    }
    
    with open('dataset_statistics.json', 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"   ✅ Comprehensive statistics saved to 'dataset_statistics.json'")

def create_fine_tuning_config():
    """
    Generate optimized configuration for LLaMA fine-tuning on medical data.
    """
    config = {
        "model_name": "meta-llama/Llama-2-7b-chat-hf",
        "dataset": {
            "train_file": "mimic_train_data.jsonl",
            "validation_file": "mimic_val_data.jsonl", 
            "test_file": "mimic_test_data.jsonl",
            "text_column": "input",
            "label_column": "output"
        },
        "training_args": {
            "output_dir": "./mimic_diagnosis_model",
            "num_train_epochs": 3,
            "per_device_train_batch_size": 2,  # Reduce if memory issues
            "per_device_eval_batch_size": 4,
            "gradient_accumulation_steps": 8,  # Effective batch size = 2 * 8 = 16
            "learning_rate": 2e-4,
            "warmup_ratio": 0.03,
            "weight_decay": 0.01,
            "logging_steps": 100,
            "evaluation_strategy": "steps",
            "eval_steps": 500,
            "save_steps": 1000,
            "save_total_limit": 3,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "dataloader_pin_memory": False,
            "fp16": True  # Use mixed precision for memory efficiency
        },
        "peft_config": {  # LoRA configuration for efficient fine-tuning
            "task_type": "CAUSAL_LM",
            "r": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "lora_dropout": 0.1,
            "bias": "none"
        },
        "data_collator": {
            "type": "DataCollatorForLanguageModeling",
            "mlm": False  # Causal language modeling
        }
    }
    
    with open('fine_tuning_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"⚙️ Optimized fine-tuning configuration saved to 'fine_tuning_config.json'")

def show_sample_data(train_df):
    """
    Display sample formatted data for inspection.
    """
    print(f"\n👀 SAMPLE FORMATTED DATA:")
    print(f"="*70)
    
    sample = train_df.iloc[0]
    
    print(f"📋 Sample Input (truncated):")
    print("-" * 50)
    input_text = sample['input']
    if len(input_text) > 500:
        print(input_text[:500] + "...")
    else:
        print(input_text)
    
    print(f"\n🎯 Expected Output:")
    print("-" * 20)
    print(f"Category: {sample['output']}")
    
    print(f"\n💡 Full QA Format:")
    print("-" * 30)
    print(f"Instruction: {sample['instruction']}")
    print(f"Input length: {len(sample['input']):,} characters")
    print(f"Output: {sample['output']}")

if __name__ == "__main__":
    print("🏥 MIMIC-IV Diagnosis Prediction - Data Preparation")
    print("="*70)
    print("Processing MIMIC-IV discharge summaries for LLaMA fine-tuning...")
    
    try:
        # Main preparation - using top 100 categories
        train_df, val_df, test_df = prepare_llama_training_data(
            "textfinal_hcup_categories_FIXED.csv", 
            top_n_categories=100
        )
        
        # Show sample data
        show_sample_data(train_df)
        
        # Generate training configuration
        create_fine_tuning_config()
        
        print(f"\n✅ DATA PREPARATION COMPLETE!")
        print(f"="*70)
        print(f"📁 Generated Files:")
        print(f"   • mimic_train_data.jsonl - Training data")
        print(f"   • mimic_val_data.jsonl - Validation data")
        print(f"   • mimic_test_data.jsonl - Test data")
        print(f"   • category_mapping.json - Category labels")
        print(f"   • class_weights.json - For handling imbalance")
        print(f"   • dataset_statistics.json - Comprehensive stats")
        print(f"   • fine_tuning_config.json - Training configuration")
        print(f"   • sample_train_data.json - First 100 samples for inspection")
        
        print(f"\n🚀 NEXT STEPS:")
        print(f"   1. Inspect 'sample_train_data.json' to verify formatting")
        print(f"   2. Set up your fine-tuning environment")
        print(f"   3. Start with a small pilot run (1000 samples)")
        print(f"   4. Scale to full training")
        
    except Exception as e:
        print(f"❌ Error during preparation: {e}")
        print(f"   Check your CSV file and column names")
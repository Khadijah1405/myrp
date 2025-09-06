#!/usr/bin/env python3
"""
Random Sample Creator for Medical Diagnosis Inference Testing
Creates a small random subset from the full dataset for quick inference testing
"""

import json
import random
import os
from datetime import datetime

def create_random_sample(input_file: str, output_file: str, sample_size: int = 30, seed: int = 42):
    """
    Create a random sample from the input dataset
    
    Args:
        input_file: Path to the full dataset (.jsonl file)
        output_file: Path for the sample dataset
        sample_size: Number of samples to extract (default: 30)
        seed: Random seed for reproducible sampling (default: 42)
    """
    
    print(f"🎲 Creating random sample from {input_file}")
    print("=" * 60)
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"❌ Error: Input file '{input_file}' not found!")
        print("Available files in current directory:")
        for file in os.listdir('.'):
            if file.endswith('.jsonl'):
                print(f"  - {file}")
        return False
    
    # Load the full dataset
    print(f"📖 Loading data from {input_file}...")
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            all_data = [json.loads(line) for line in f]
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return False
    
    total_samples = len(all_data)
    print(f"✓ Loaded {total_samples:,} total samples")
    
    # Validate sample size
    if sample_size > total_samples:
        print(f"⚠️  Requested sample size ({sample_size}) is larger than total data ({total_samples})")
        sample_size = total_samples
        print(f"   Using all available samples: {sample_size}")
    
    # Set random seed for reproducible sampling
    random.seed(seed)
    
    # Create random sample
    print(f"🎯 Creating random sample of {sample_size} rows...")
    sampled_data = random.sample(all_data, sample_size)
    
    # Save the sample
    print(f"💾 Saving sample to {output_file}...")
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            for item in sampled_data:
                json.dump(item, f, ensure_ascii=False)
                f.write('\n')
        
        print(f"✓ Sample saved successfully!")
        
    except Exception as e:
        print(f"❌ Error saving sample: {e}")
        return False
    
    # Display sample information
    print("\n📊 Sample Information:")
    print("-" * 40)
    print(f"Original dataset: {total_samples:,} samples")
    print(f"Sample size: {sample_size} samples")
    print(f"Sample ratio: {sample_size/total_samples*100:.1f}%")
    print(f"Random seed: {seed}")
    print(f"Output file: {output_file}")
    
    # Show a few sample diagnoses
    print(f"\n🔬 Sample Target Diagnoses:")
    print("-" * 40)
    for i, item in enumerate(sampled_data[:5]):
        target = item.get('target_diagnosis', 'Unknown')
        subject_id = item.get('subject_id', 'Unknown')
        print(f"{i+1:2d}. Subject {subject_id}: {target}")
    
    if len(sampled_data) > 5:
        print(f"    ... and {len(sampled_data) - 5} more samples")
    
    print(f"\n🎉 Random sample creation completed!")
    print(f"✓ You can now run inference on '{output_file}'")
    
    return True

def analyze_dataset(input_file: str):
    """Analyze the dataset to show basic statistics"""
    
    print(f"\n📈 Dataset Analysis: {input_file}")
    print("=" * 50)
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = [json.loads(line) for line in f]
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return
    
    print(f"Total samples: {len(data):,}")
    
    # Analyze target diagnoses
    if data and 'target_diagnosis' in data[0]:
        diagnoses = [item['target_diagnosis'] for item in data if 'target_diagnosis' in item]
        unique_diagnoses = set(diagnoses)
        
        print(f"Unique diagnoses: {len(unique_diagnoses):,}")
        
        # Most common diagnoses
        from collections import Counter
        diagnosis_counts = Counter(diagnoses)
        
        print(f"\n🏆 Most Common Diagnoses:")
        print("-" * 40)
        for diagnosis, count in diagnosis_counts.most_common(10):
            print(f"{count:3d}x  {diagnosis}")
    
    # Analyze data structure
    if data:
        sample_item = data[0]
        print(f"\n🔍 Data Structure:")
        print("-" * 30)
        for key in sample_item.keys():
            print(f"  - {key}")

def main():
    """Main function to create random samples"""
    
    print("🎲 RANDOM SAMPLE CREATOR FOR MEDICAL INFERENCE")
    print("=" * 60)
    print(f"Created at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Configuration
    input_file = "test_qa_format_clean.jsonl"  # Your original dataset
    output_file = "1000test_qa_format.jsonl"  # Random sample output
    sample_size = 1000
    random_seed = 42  # For reproducible results
    
    # Alternative input files to check
    alternative_files = [
        "test_inference_1000.jsonl",
        "inference_test.jsonl", 
        "medical_inference.jsonl",
        "diagnosis_test.jsonl"
    ]
    
    # Find the input file
    found_file = None
    for file in alternative_files:
        if os.path.exists(file):
            found_file = file
            break
    
    if found_file:
        input_file = found_file
        print(f"📁 Found input file: {input_file}")
    else:
        print("🔍 Looking for .jsonl files in current directory...")
        jsonl_files = [f for f in os.listdir('.') if f.endswith('.jsonl')]
        
        if jsonl_files:
            print("Available .jsonl files:")
            for i, file in enumerate(jsonl_files, 1):
                print(f"  {i}. {file}")
            
            try:
                choice = input(f"\nEnter file number (1-{len(jsonl_files)}) or press Enter for '{jsonl_files[0]}': ").strip()
                if choice:
                    input_file = jsonl_files[int(choice) - 1]
                else:
                    input_file = jsonl_files[0]
                print(f"Selected: {input_file}")
            except (ValueError, IndexError):
                input_file = jsonl_files[0]
                print(f"Using default: {input_file}")
        else:
            print("❌ No .jsonl files found in current directory!")
            print("Please ensure your dataset file is in the current directory.")
            return
    
    # Show current configuration
    print(f"\n⚙️  Configuration:")
    print(f"   Input file: {input_file}")
    print(f"   Output file: {output_file}")
    print(f"   Sample size: {sample_size}")
    print(f"   Random seed: {random_seed}")
    
    # Analyze the full dataset first
    analyze_dataset(input_file)
    
    # Ask for confirmation
    print(f"\n❓ Create random sample? (y/n): ", end="")
    response = input().strip().lower()
    
    if response in ['y', 'yes', '']:
        # Create the random sample
        success = create_random_sample(
            input_file=input_file,
            output_file=output_file,
            sample_size=sample_size,
            seed=random_seed
        )
        
        if success:
            print(f"\n🚀 Next Steps:")
            print(f"1. Update your inference script to use: '{output_file}'")
            print(f"2. Run: python your_inference_script.py")
            print(f"3. The inference should complete much faster with only {sample_size} samples")
            
            # Show how to modify the inference script
            print(f"\n💡 To use this sample in your inference script, change:")
            print(f"   input_file = 'test_inference_1000.jsonl'")
            print(f"   ↓")
            print(f"   input_file = '{output_file}'")
        
    else:
        print("❌ Sample creation cancelled.")

if __name__ == "__main__":
    main()
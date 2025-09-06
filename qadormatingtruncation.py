#!/usr/bin/env python3
"""
STEP 2: Improved QA Formatting for Medical Diagnosis Inference
- Creates diverse, high-quality question-answer pairs
- Better prompts that encourage precise medical terminology
- Formats data for Unsloth Llama 3 8B
- Target: hcup_primary_description
"""

import pandas as pd
import json
import random
import os
from typing import List, Dict

def format_patient_context(row: pd.Series) -> str:
    """Token-optimized patient context formatting (no markdown)"""
    
    context_parts = []
    
    # Token-optimized field names (shorter, no markdown)
    fields = [
        ('Sex', 'Gender'),
        ('Allergies', 'Allergies'),
        ('Service', 'Service'),
        ('Chief Complaint', 'Chief Complaint'),
        ('History of Present Illness', 'History of Present Illness'),
        ('Past Medical History', 'Past Medical History'),
        ('Physical Exam', 'Physical Exam'),
        ('Pertinent Results', 'Labs/Imaging'),
        ('Medications on Admission', 'Admission Meds'),
    ]
    
    for field, display_name in fields:
        if field in row.index and pd.notna(row[field]) and str(row[field]).strip():
            value = str(row[field]).strip()
            
            # Skip if value is too short or meaningless
            if len(value) > 3 and value.lower() not in ['none', 'n/a', 'unknown', '']:
                context_parts.append(f"{display_name}: {value}")  # No markdown formatting
    
    return "\n".join(context_parts)

def create_inference_prompt(row: pd.Series, prompt_variant: int = 0) -> Dict:
    """Create a single inference prompt for Llama 3 with improved prompts"""
    
    # IMPROVED: More specific, medical-focused question templates
    question_templates = [
        "Based on this clinical presentation, what is the primary diagnosis?",
        "What is the most likely diagnosis for this patient?",
        "Given the clinical findings, what diagnosis best explains this case?",
        "What primary diagnosis would you assign based on this clinical data?",
        "Analyze this case and provide the primary diagnosis.",
        "What is your diagnostic assessment for this patient?",
        "Based on the symptoms and clinical findings, what is the diagnosis?",
        "What diagnosis best fits this clinical presentation?",
        "Given this patient's presentation, what is your primary diagnosis?",
        "What is the most appropriate diagnosis for this case?",
        "Evaluate this clinical case and determine the primary diagnosis.",
        "What diagnosis accounts for this patient's clinical presentation?",
        "Based on the available clinical information, what is your diagnosis?",
        "What primary medical condition does this patient have?",
        "Given the clinical evidence, what is the correct diagnosis?",
        "What diagnosis explains this patient's symptoms and findings?",
        "Analyze the clinical data and provide your diagnostic conclusion.",
        "What is the primary diagnosis that fits this clinical scenario?",
        "Based on this medical case, what is your diagnostic impression?",
        "What diagnosis would you make for this patient presentation?"
    ]
    
    # IMPROVED: More specific system prompts that encourage precise medical terminology
    system_prompts = [
        "You are an experienced physician specializing in internal medicine. Analyze the clinical presentation and provide a precise primary diagnosis using standard medical terminology. Respond with the specific medical condition name.",
        
        "You are a diagnostic expert with extensive clinical experience. Based on the patient data, determine the primary diagnosis. Use accurate medical terminology and be specific about the condition.",
        
        "You are a board-certified internist. Review the clinical information and provide your primary diagnosis. Use precise medical language and standard diagnostic terminology.",
        
        "You are a skilled diagnostician. Analyze the clinical presentation and determine the most likely primary diagnosis. Provide the specific medical diagnosis using proper terminology.",
        
        "You are an attending physician conducting rounds. Based on this patient's presentation, state your primary diagnosis using standard medical terminology.",
        
        "You are a medical consultant. Evaluate the clinical data and provide a precise primary diagnosis. Use specific medical terminology appropriate for the condition.",
        
        "You are an experienced emergency medicine physician. Based on the clinical presentation, determine the primary diagnosis using accurate medical terminology.",
        
        "You are a chief resident presenting a case. Based on the clinical findings, provide the primary diagnosis using proper medical language and terminology."
    ]
    
    # IMPROVED: Medical reasoning prompts (alternative approach)
    reasoning_templates = [
        "Review this patient case step by step:\n1. What are the key clinical findings?\n2. What is the most likely primary diagnosis?\n\nProvide your diagnosis:",
        
        "Clinical reasoning for this case:\n- Chief complaint and symptoms suggest...\n- Physical exam and lab results indicate...\n- Primary diagnosis:",
        
        "Differential diagnosis approach:\n1. Consider the presenting symptoms\n2. Evaluate the clinical findings\n3. Determine the most likely diagnosis\n\nYour primary diagnosis:",
    ]
    
    # Select prompts based on variant for diversity
    system_prompt = system_prompts[prompt_variant % len(system_prompts)]
    
    # 80% simple questions, 20% reasoning-based for variety
    if prompt_variant % 5 == 0:  # Every 5th prompt uses reasoning
        question = reasoning_templates[prompt_variant % len(reasoning_templates)]
    else:
        question = question_templates[prompt_variant % len(question_templates)]
    
    # Format patient context
    patient_context = format_patient_context(row)
    
    # Token-optimized user prompt (minimal formatting)
    user_content = f"{question}\n\n{patient_context}"
    
    # Create Llama 3 chat format
    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user", 
            "content": user_content
        }
    ]
    
    # Get target (hcup_primary_description)
    target_diagnosis = str(row['hcup_primary_description']).strip()
    
    return {
        'messages': messages,
        'target_diagnosis': target_diagnosis,
        'subject_id': int(row['subject_id']),
        'hadm_id': int(row['hadm_id']),
        'system_prompt': system_prompt,
        'question': question
    }

def create_training_format(row: pd.Series, prompt_variant: int = 0) -> Dict:
    """Create training format with assistant response for fine-tuning"""
    
    # Get the inference format first
    prompt_data = create_inference_prompt(row, prompt_variant)
    
    # Add assistant response for training
    target_diagnosis = prompt_data['target_diagnosis']
    
    # IMPROVED: Streamlined response templates (no unnecessary words)
    response_templates = [
        target_diagnosis,  # Direct answer
        f"Primary diagnosis: {target_diagnosis}",
        f"Diagnosis: {target_diagnosis}",
        f"The diagnosis is {target_diagnosis}",
        f"This patient has {target_diagnosis}",
        f"{target_diagnosis}",
        f"Clinical diagnosis: {target_diagnosis}",
        f"Most likely diagnosis: {target_diagnosis}"
    ]
    
    assistant_response = response_templates[prompt_variant % len(response_templates)]
    
    # Add assistant message for training
    prompt_data['messages'].append({
        "role": "assistant",
        "content": assistant_response
    })
    
    return prompt_data

def format_dataset_for_inference(df: pd.DataFrame, output_file: str, include_training_format: bool = False) -> List[Dict]:
    """Format entire dataset for inference or training"""
    
    print(f"Formatting {len(df)} samples for {'training' if include_training_format else 'inference'}...")
    
    formatted_data = []
    
    for idx, row in df.iterrows():
        try:
            # Use different prompt variants for diversity
            if include_training_format:
                prompt_data = create_training_format(row, prompt_variant=idx)
            else:
                prompt_data = create_inference_prompt(row, prompt_variant=idx)
                
            formatted_data.append(prompt_data)
            
            if (len(formatted_data)) % 1000 == 0:
                print(f"  Processed {len(formatted_data):,} samples...")
                
        except Exception as e:
            print(f"Error processing row {idx}: {e}")
            continue
    
    # Save to JSONL format
    with open(output_file, 'w', encoding='utf-8') as f:
        for data in formatted_data:
            f.write(json.dumps(data, ensure_ascii=False) + '\n')
    
    print(f"✓ Saved {len(formatted_data):,} prompts to {output_file}")
    
    return formatted_data

def analyze_prompts(formatted_data: List[Dict], dataset_name: str):
    """Analyze the diversity and quality of generated prompts"""
    
    print(f"\n📊 {dataset_name} Analysis:")
    print("-" * 40)
    
    # Count unique system prompts and questions
    system_prompts = [data['system_prompt'] for data in formatted_data]
    questions = [data['question'] for data in formatted_data]
    
    unique_systems = len(set(system_prompts))
    unique_questions = len(set(questions))
    
    print(f"Total prompts: {len(formatted_data):,}")
    print(f"Unique system prompts: {unique_systems}")
    print(f"Unique questions: {unique_questions}")
    
    # Show sample questions
    unique_question_list = list(set(questions))
    print(f"\nSample questions:")
    for i, q in enumerate(unique_question_list[:3], 1):
        print(f"  {i}. {q}")
    
    # Show target distribution
    targets = [data['target_diagnosis'] for data in formatted_data]
    target_counts = pd.Series(targets).value_counts()
    
    print(f"\nTarget diagnosis stats:")
    print(f"  Unique diagnoses: {len(target_counts)}")
    print(f"  Most common: {target_counts.index[0]} ({target_counts.iloc[0]} cases)")
    print(f"  Average per diagnosis: {len(targets) / len(target_counts):.1f}")

def show_sample_prompts(formatted_data: List[Dict]):
    """Show sample prompts for quality checking"""
    
    print(f"\n📄 Sample Prompt Examples:")
    print("=" * 60)
    
    # Show 2 different examples
    for i, sample in enumerate(formatted_data[:2], 1):
        print(f"\n--- Example {i} ---")
        print(f"SYSTEM: {sample['messages'][0]['content'][:150]}...")
        print(f"USER: {sample['messages'][1]['content'][:200]}...")
        if len(sample['messages']) > 2:  # Training format
            print(f"ASSISTANT: {sample['messages'][2]['content']}")
        print(f"TARGET: {sample['target_diagnosis']}")

def main():
    print("🤖 IMPROVED QA FORMATTING FOR MEDICAL DIAGNOSIS")
    print("=" * 70)
    
    # Check if processed datasets exist
    required_files = ['train_dataset_clean.csv', 'val_dataset_clean.csv', 'test_dataset_clean.csv']
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print(f"❌ Error: Missing required files: {missing_files}")
        print("Please run the preprocessing script first!")
        return
    
    # Load processed datasets
    print("📂 Loading processed datasets...")
    
    train_df = pd.read_csv('train_dataset_clean.csv')
    val_df = pd.read_csv('val_dataset_clean.csv')
    test_df = pd.read_csv('test_dataset_clean.csv')
    
    print(f"✓ Train: {len(train_df):,} samples")
    print(f"✓ Val:   {len(val_df):,} samples")
    print(f"✓ Test:  {len(test_df):,} samples")
    
    # Verify target column exists
    target_col = 'hcup_primary_description'
    if target_col not in train_df.columns:
        print(f"❌ Error: Target column '{target_col}' not found!")
        print(f"Available columns: {list(train_df.columns)}")
        return
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Format datasets
    print(f"\n🔄 STEP 2.1: Formatting training set (with assistant responses)...")
    train_formatted = format_dataset_for_inference(
        train_df, 'train_qa_format_clean.jsonl', include_training_format=True
    )
    
    print(f"\n🔄 STEP 2.2: Formatting validation set (inference only)...")
    val_formatted = format_dataset_for_inference(
        val_df, 'val_qa_format_clean.jsonl', include_training_format=False
    )
    
    print(f"\n🔄 STEP 2.3: Formatting test set (inference only)...")
    test_formatted = format_dataset_for_inference(
        test_df, 'test_qa_format_clean.jsonl', include_training_format=False
    )
    
    # Analyze generated prompts
    print(f"\n📊 STEP 2.4: Analyzing prompt quality...")
    analyze_prompts(train_formatted, "Training Set")
    analyze_prompts(val_formatted, "Validation Set")
    analyze_prompts(test_formatted, "Test Set")
    
    # Show sample prompts
    show_sample_prompts(train_formatted)
    
    # Summary
    print(f"\n🎉 STEP 2 COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print(f"✓ Training format: train_qa_format_clean.jsonl ({len(train_formatted):,} samples)")
    print(f"✓ Val inference: val_qa_format_clean.jsonl ({len(val_formatted):,} samples)")
    print(f"✓ Test inference: test_qa_format_clean.jsonl ({len(test_formatted):,} samples)")
    print(f"✓ Target: {target_col}")
    print(f"✓ Token-optimized prompts (no unnecessary markdown)")
    print(f"✓ Brief Hospital Course removed (prevents leakage)")
    print(f"✓ 20 question variants + 3 reasoning templates")
    print(f"✓ 8 specialized system prompts")
    print(f"✓ Streamlined response templates")
    print(f"\nToken optimizations:")
    print(f"  - Removed markdown formatting (**bold**, ##headers)")
    print(f"  - Shortened some field names (Labs/Imaging, Admission Meds)")
    print(f"  - Kept full names for HPI and PMH (important sections)")
    print(f"  - Minimal prompt structure")
    print(f"  - Direct response templates")
    print(f"  - Estimated 50-100 tokens saved per sample")
    print(f"\nNext: Use train_qa_format_clean.jsonl for fine-tuning")

if __name__ == "__main__":
    main()
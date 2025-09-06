#!/usr/bin/env python3
"""
Simple Dataset Creator for Medical CCS Training
Step 1: Clean dataset creation with train/validation split only
Uses your specified clinical section extraction and discharge section removal
"""

import pandas as pd
import re
import json
import os
from sklearn.model_selection import train_test_split
from typing import List, Dict

def remove_discharge_sections(text):
    """Remove discharge-related sections that cause label leakage"""
    if pd.isna(text) or text == '':
        return text
    
    text = str(text)
    
    # Define patterns to remove (case-insensitive, multiline)
    discharge_patterns = [
        r'Discharge Medications?:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Discharge Diagnosis:.*?(?=\n\n|\n[A-Z][a-z]+:|$)', 
        r'Discharge Instructions?:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Follow-?up Instructions?:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Discharge Disposition:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Discharge Condition:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Discharge Summary:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        # Also remove assessment/plan which often contains diagnosis
        r'Assessment and Plan:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Assessment/Plan:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
        r'Plan:.*?(?=\n\n|\n[A-Z][a-z]+:|$)',
    ]
    
    cleaned_text = text
    for pattern in discharge_patterns:
        cleaned_text = re.sub(pattern, '', cleaned_text, flags=re.IGNORECASE | re.DOTALL)
    
    # Clean up extra whitespace
    cleaned_text = re.sub(r'\n\s*\n', '\n\n', cleaned_text)
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text)
    
    return cleaned_text.strip()

def extract_clinical_sections(clinical_text: str) -> str:
    """Extract clinical sections with priority weighting"""
    
    section_char_limits = {
        'Chief Complaint': 300,
        'History of Present Illness': 2000,
        'Physical Exam': 1300,
        'Past Medical History': 1100,
        'Pertinent Results': 1300   
    }

    # Find sections
    sections_found = {}
    for section_name in section_char_limits.keys():
        patterns = [
            f"{section_name}:",
            f"**{section_name}**:",
            f"{section_name.upper()}:",
            # Handle abbreviated forms
            f"CC:" if section_name == "Chief Complaint" else None,
            f"HPI:" if section_name == "History of Present Illness" else None,
            f"PMH:" if section_name == "Past Medical History" else None,
            f"PE:" if section_name == "Physical Exam" else None,
        ]
        patterns = [p for p in patterns if p is not None]
        
        for pattern in patterns:
            # Look for section content
            match = re.search(
                f"{re.escape(pattern)}(.*?)(?=(?:{'|'.join(re.escape(s+':') for s in section_char_limits.keys())})|$)", 
                clinical_text, 
                re.IGNORECASE | re.DOTALL
            )
            if match:
                content = match.group(1).strip()
                if content and len(content) > 10:
                    sections_found[section_name] = content[:section_char_limits[section_name]]
                break
    
    # Build output in priority order
    priority_sections = [
        'Chief Complaint',
        'History of Present Illness', 
        'Pertinent Results',
        'Physical Exam',
        'Past Medical History'
    ]
    
    clinical_parts = []
    
    for section in priority_sections:
        if section in sections_found:
            content = sections_found[section]
            section_text = f"{section}: {content}"
            clinical_parts.append(section_text)
    
    if clinical_parts:
        return " | ".join(clinical_parts)
    else:
        # Fallback to simple cleaning (no truncation)
        clean = re.sub(r'\*\*([^*]+)\*\*', r'\1', clinical_text)
        return clean

def create_qa_format(clinical_text: str, target_diagnosis: str, prompt_variant: int = 0) -> str:
    """Create QA format for training with improved medical prompts"""
    
    # Improved system prompts based on your templates but simplified
    system_prompts = [
        "You are an experienced physician specializing in internal medicine. Analyze the clinical presentation and provide a precise primary diagnosis using standard medical terminology.",
        "You are a diagnostic expert with extensive clinical experience. Based on the patient data, determine the primary diagnosis using accurate medical terminology.",
        "You are a board-certified internist. Review the clinical information and provide your primary diagnosis using precise medical language.",
        "You are a skilled diagnostician. Analyze the clinical presentation and determine the most likely primary diagnosis using proper medical terminology."
    ]
    
    # Improved question templates based on your examples
    question_templates = [
        "Based on this clinical presentation, what is the primary diagnosis?",
        "What is the most likely diagnosis for this patient?",
        "Given the clinical findings, what diagnosis best explains this case?",
        "What primary diagnosis would you assign based on this clinical data?",
        "Analyze this case and provide the primary diagnosis."
    ]
    
    # Select prompts based on variant
    system_prompt = system_prompts[prompt_variant % len(system_prompts)]
    question = question_templates[prompt_variant % len(question_templates)]
    
    # Simplified response format (no unnecessary templates)
    return f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

{question}

Patient Record:
{clinical_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{target_diagnosis}<|eot_id|>"""

class MedicalDatasetCreator:
    """Simple dataset creator for medical CCS training"""
    
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.df = None
        
    def load_data(self):
        """Load the CSV data"""
        print(f"Loading data from: {self.csv_path}")
        self.df = pd.read_csv(self.csv_path)
        print(f"Loaded {len(self.df)} records")
        
    def process_records(self) -> List[Dict]:
        """Process records into training format"""
        
        text_columns = [
            'Chief Complaint', 'History of Present Illness', 
            'Past Medical History', 'Physical Exam', 
            'Pertinent Results'
        ]
        
        processed_data = []
        skipped = {'no_target': 0, 'no_text': 0, 'too_short': 0}
        
        print("Processing records...")
        
        for idx, row in self.df.iterrows():
            # Get target diagnosis
            target = row.get('hcup_primary_description', '')
            if pd.isna(target) or not str(target).strip():
                skipped['no_target'] += 1
                continue
                
            target = str(target).strip()
            
            # Build clinical text from available columns
            clinical_components = []
            for field in text_columns:
                if field in self.df.columns and pd.notna(row.get(field)):
                    content = str(row[field]).strip()
                    if content and content.lower() not in ['nan', 'none', '', 'not available', 'n/a']:
                        clinical_components.append(f"**{field}**: {content}")
            
            if not clinical_components:
                skipped['no_text'] += 1
                continue
            
            # Combine and clean clinical text
            raw_clinical_text = "\n\n".join(clinical_components)
            
            # Remove discharge sections first
            cleaned_text = remove_discharge_sections(raw_clinical_text)
            
            # Extract relevant clinical sections
            processed_clinical_text = extract_clinical_sections(cleaned_text)
            
            if len(processed_clinical_text) < 100:
                skipped['too_short'] += 1
                continue
            
            # Create QA format with prompt variant for diversity
            prompt_variant = idx % 4  # Cycle through 4 different prompt styles
            qa_text = create_qa_format(processed_clinical_text, target, prompt_variant)
            
            processed_record = {
                'subject_id': int(row['subject_id']) if pd.notna(row['subject_id']) else None,
                'hadm_id': int(row['hadm_id']) if pd.notna(row['hadm_id']) else None,
                'clinical_text': processed_clinical_text,
                'target': target,
                'qa_format': qa_text,
                'text_length': len(processed_clinical_text),
                'prompt_variant': prompt_variant
            }
            
            processed_data.append(processed_record)
            
            if (idx + 1) % 500 == 0:
                print(f"Processed {idx + 1}/{len(self.df)} records...")
        
        print(f"Processing complete:")
        print(f"  Valid records: {len(processed_data)}")
        print(f"  Skipped - no target: {skipped['no_target']}")
        print(f"  Skipped - no text: {skipped['no_text']}")
        print(f"  Skipped - too short: {skipped['too_short']}")
        
        return processed_data
    
    def create_train_val_split(self, processed_data: List[Dict], val_split: float = 0.15):
        """Create train/validation split"""
        
        print(f"Creating train/validation split ({val_split:.1%} validation)...")
        
        # Split the data
        train_data, val_data = train_test_split(
            processed_data,
            test_size=val_split,
            random_state=42,
            shuffle=True
        )
        
        print(f"Split complete:")
        print(f"  Training samples: {len(train_data)}")
        print(f"  Validation samples: {len(val_data)}")
        
        # Show target distribution in training set
        train_targets = [item['target'] for item in train_data]
        target_counts = pd.Series(train_targets).value_counts()
        
        print(f"\nTop 10 target categories in training set:")
        for target, count in target_counts.head(10).items():
            print(f"  {target}: {count}")
        
        return train_data, val_data
    
    def save_datasets(self, train_data: List[Dict], val_data: List[Dict], output_dir: str = "./datasets"):
        """Save training and validation datasets"""
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Save as JSON files
        train_file = os.path.join(output_dir, "train_dataset.json")
        val_file = os.path.join(output_dir, "val_dataset.json")
        
        with open(train_file, 'w') as f:
            json.dump(train_data, f, indent=2)
        
        with open(val_file, 'w') as f:
            json.dump(val_data, f, indent=2)
        
        print(f"\nDatasets saved:")
        print(f"  Training: {train_file}")
        print(f"  Validation: {val_file}")
        
        # Save summary statistics
        summary = {
            'total_records': len(train_data) + len(val_data),
            'train_records': len(train_data),
            'val_records': len(val_data),
            'unique_targets': len(set([item['target'] for item in train_data + val_data])),
            'avg_text_length': sum([item['text_length'] for item in train_data + val_data]) / (len(train_data) + len(val_data)),
            'target_distribution': pd.Series([item['target'] for item in train_data]).value_counts().head(20).to_dict()
        }
        
        summary_file = os.path.join(output_dir, "dataset_summary.json")
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"  Summary: {summary_file}")
        
        return train_file, val_file, summary_file
    
    def run_complete_pipeline(self, val_split: float = 0.15, output_dir: str = "./datasets"):
        """Run the complete dataset creation pipeline"""
        
        print("MEDICAL CCS DATASET CREATION PIPELINE")
        print("=" * 50)
        
        # Load data
        self.load_data()
        
        # Process records
        processed_data = self.process_records()
        
        if not processed_data:
            print("No valid records found!")
            return False
        
        # Create train/val split
        train_data, val_data = self.create_train_val_split(processed_data, val_split)
        
        # Save datasets
        train_file, val_file, summary_file = self.save_datasets(train_data, val_data, output_dir)
        
        print(f"\nDataset creation completed successfully!")
        print(f"Ready for training with {len(train_data)} training samples and {len(val_data)} validation samples")
        
        return True

def main():
    """Main function"""
    
    # Configuration
    csv_file = "textfinal_hcup_categories_FIXEDsmall.csv"  # Update with your file
    output_directory = "./medical_datasets"
    validation_split = 0.15  # 15% for validation
    
    print("SIMPLE MEDICAL CCS DATASET CREATOR")
    print(f"Input CSV: {csv_file}")
    print(f"Output directory: {output_directory}")
    print(f"Validation split: {validation_split:.1%}")
    
    # Check if input file exists
    if not os.path.exists(csv_file):
        print(f"Error: Input file '{csv_file}' not found!")
        print("Please update the csv_file variable with the correct path.")
        return False
    
    # Create dataset
    creator = MedicalDatasetCreator(csv_file)
    success = creator.run_complete_pipeline(validation_split, output_directory)
    
    if success:
        print("\n" + "="*50)
        print("NEXT STEPS:")
        print("1. Check the generated datasets in:", output_directory)
        print("2. Use train_dataset.json for fine-tuning")
        print("3. Use val_dataset.json for validation during training")
        print("4. Check dataset_summary.json for statistics")
    
    return success

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
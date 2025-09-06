import pandas as pd
import re
import numpy as np
from typing import Dict, List, Optional, Tuple
import gc
import os

class EnhancedMIMICProcessor:
    """
    Enhanced processor for MIMIC-IV discharge summaries with flexible section detection
    and comprehensive content extraction.
    """
    
    def __init__(self):
        # Define comprehensive section patterns with multiple variations
        self.section_patterns = {
            'chief_complaint': [
                r'Chief Complaint:\s*(.*?)(?=Major Surgical|History of Present|Past Medical|Social History|Physical Exam|Brief Hospital|$)',
            ],
            'procedures': [
                r'Major Surgical or Invasive Procedure[s]?:\s*(.*?)(?=History of Present|Past Medical|Social History|Physical Exam|Brief Hospital|$)',
            ],
            'history_present_illness': [
                r'History of Present Illness:\s*(.*?)(?=Past Medical History|Social History|Family History|Physical Exam|Pertinent Results|Brief Hospital|Review of Systems|$)',
            ],
            'past_medical_history': [
                r'Past Medical History:\s*(.*?)(?=Social History|Family History|Physical Exam|Pertinent Results|Brief Hospital|Review of Systems|$)',
                r'PMH:\s*(.*?)(?=PSH|Social History|Family History|Physical Exam|Pertinent Results|Brief Hospital|$)',
            ],
            'past_surgical_history': [
                r'PSH[-\s]*(.*?)(?=ALL|Social History|Family History|Physical Exam|Pertinent Results|Brief Hospital|$)',
                r'Past Surgical History:\s*(.*?)(?=Social History|Family History|Physical Exam|Pertinent Results|Brief Hospital|$)',
            ],
            'allergies': [
                r'Allergies?:\s*(.*?)(?=Attending|Social History|Family History|Physical Exam|Brief Hospital|$)',
                r'ALL[-\s]*:\s*(.*?)(?=Social History|Family History|Physical Exam|Brief Hospital|$)',
                r'Patient recorded as having\s*(.*?)(?=Attending|Social History|Family History|$)',
            ],
            'social_history': [
                r'Social History:\s*(.*?)(?=Family History|Physical Exam|Pertinent Results|Brief Hospital|$)',
            ],
            'family_history': [
                r'Family History:\s*(.*?)(?=Physical Exam|Pertinent Results|Brief Hospital|$)',
            ],
            'review_of_systems': [
                r'Review of Systems:\s*(.*?)(?=Past Medical|Physical Exam|Pertinent Results|Brief Hospital|$)',
            ],
            'physical_exam': [
                r'Physical Exam:\s*(.*?)(?=ON DISCHARGE|Pertinent Results|Brief Hospital|Medications|Discharge|$)',
                r'PHYSICAL EXAMINATION:\s*(.*?)(?=Pertinent Results|Brief Hospital|Medications|Discharge|$)',
            ],
            'physical_exam_admission': [
                r'ON ADMISSION[:\s]*(.*?)(?=ON DISCHARGE|DISCHARGE|Pertinent Results|Brief Hospital|$)',
                r'ADMISSION[:\s]*(?:PHYSICAL EXAMINATION:)?\s*(.*?)(?=DISCHARGE|ON DISCHARGE|Pertinent Results|Brief Hospital|$)',
            ],
            'physical_exam_discharge': [
                r'ON DISCHARGE[:\s]*(?:PHYSICAL EXAMINATION:)?\s*(.*?)(?=Pertinent Results|Brief Hospital|Medications|$)',
                r'DISCHARGE[:\s]*(?:PHYSICAL EXAMINATION:)?\s*(.*?)(?=Pertinent Results|Brief Hospital|Medications|$)',
            ],
            'pertinent_results': [
                r'Pertinent Results:\s*(.*?)(?=Brief Hospital|Medications|Discharge|IMAGING|$)',
            ],
            'imaging_studies': [
                r'IMAGING/STUDIES:\s*(.*?)(?=Brief Hospital|Medications|Discharge|$)',
            ],
            'hospital_course': [
                r'Brief Hospital Course:\s*(.*?)(?=Medications on Admission|Discharge Medications|Discharge Disposition|Medications|$)',
            ],
            'admission_medications': [
                r'Medications on Admission:\s*(.*?)(?=Discharge Medications|Discharge Disposition|Discharge Diagnosis|$)',
            ],
            'discharge_medications': [
                r'Discharge Medications:\s*(.*?)(?=Discharge Disposition|Discharge Diagnosis|Discharge Condition|$)',
            ],
            'discharge_disposition': [
                r'Discharge Disposition:\s*(.*?)(?=Discharge Diagnosis|Discharge Condition|Discharge Instructions|$)',
            ],
            'discharge_diagnosis': [
                r'Discharge Diagnosis:\s*(.*?)(?=Discharge Condition|Discharge Instructions|Followup|$)',
                r'PRIMARY:\s*(.*?)(?=SECONDARY|Discharge Condition|Discharge Instructions|$)',
            ],
            'secondary_diagnosis': [
                r'SECONDARY:\s*(.*?)(?=Discharge Condition|Discharge Instructions|Followup|$)',
            ],
            'discharge_condition': [
                r'Discharge Condition:\s*(.*?)(?=Discharge Instructions|Followup|$)',
            ],
            'discharge_instructions': [
                r'Discharge Instructions:\s*(.*?)(?=Followup Instructions|Best wishes|$)',
            ],
            'followup_instructions': [
                r'Followup Instructions:\s*(.*?)$',
            ],
            'attending_physician': [
                r'Attending:\s*(.*?)(?=\.|Chief Complaint|$)',
            ],
            'service': [
                r'Service:\s*(.*?)(?=Allergies|Chief Complaint|$)',
            ],
        }
        
        # Define what constitutes "empty" content
        self.empty_indicators = [
            '___', '[REDACTED]', 'N/A', 'None', 'Not applicable', '',
            'none', 'unknown', 'not available', 'no known allergies',
            'no known allergies / adverse drug reactions',
            'patient recorded as having no known allergies to drugs'
        ]
        
        # Vital signs patterns
        self.vital_patterns = {
            'temperature': [
                r'(?:temp|T|temperature)[:\s]*(\d+\.?\d*)\s*°?[CF]?',
                r'(\d{2,3}\.?\d*)\s*°?[CF]?\s*(?=\s+\d+/\d+|\s+\d{2,3}\s)',  # In VS sequence
            ],
            'blood_pressure': [
                r'(?:BP|blood pressure)[:\s]*(\d+/\d+)',
                r'(\d{2,3}/\d{2,3})(?=\s+\d+\s|\s*$)',  # In VS sequence
            ],
            'heart_rate': [
                r'(?:HR|heart rate|pulse)[:\s]*(\d+)',
                r'(?:\d+/\d+\s+)(\d{2,3})(?=\s+\d+\s|\s*$)',  # After BP in sequence
            ],
            'respiratory_rate': [
                r'(?:RR|respiratory rate|resp)[:\s]*(\d+)',
                r'(?:\d+/\d+\s+\d+\s+)(\d{1,2})(?=\s+\d+|\s*$)',  # In VS sequence
            ],
            'oxygen_saturation': [
                r'(?:O2|oxygen|sat)[:\s]*(\d+)%?',
                r'(\d{2,3})%?\s*(?:RA|on RA|room air)',
            ],
        }
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text content."""
        if pd.isna(text) or text == '':
            return ''
        
        text = str(text)
        
        # Remove excessive whitespace and newlines
        text = re.sub(r'\n+', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        
        # Replace privacy placeholders with more readable format
        text = re.sub(r'_{3,}', '[REDACTED]', text)
        
        # Clean up formatting
        text = re.sub(r'\s*:\s*', ': ', text)
        text = re.sub(r'\s*,\s*', ', ', text)
        text = re.sub(r'\s*\.\s*', '. ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def is_section_empty(self, content: str) -> bool:
        """Check if a section is effectively empty."""
        if not content or content.strip() == '':
            return True
        
        # Clean content for checking
        clean_content = self.clean_text(content)
        clean_content = re.sub(r'\[REDACTED\]', '', clean_content).strip()
        
        # Check if it's just empty indicators
        if clean_content.lower() in [x.lower() for x in self.empty_indicators]:
            return True
        
        # Check if it's very short and likely meaningless
        if len(clean_content) < 5 and not any(char.isalnum() for char in clean_content):
            return True
            
        # Check for common empty patterns
        if re.match(r'^[\s\-_\.]+$', clean_content):
            return True
        
        return False
    
    def extract_section(self, text: str, section_name: str) -> Tuple[str, bool]:
        """Extract a section using multiple patterns and return content with empty flag."""
        if section_name not in self.section_patterns:
            return '', True
        
        patterns = self.section_patterns[section_name]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
            
            if match:
                # Get the captured group if it exists, otherwise the whole match
                if match.groups():
                    content = match.group(1).strip()
                else:
                    content = match.group(0).strip()
                
                # Clean the content
                cleaned_content = self.clean_text(content)
                is_empty = self.is_section_empty(cleaned_content)
                
                if not is_empty:  # Return first non-empty match
                    return cleaned_content, False
        
        return '', True
    
    def extract_vital_signs(self, text: str) -> Dict[str, str]:
        """Extract vital signs from text using multiple patterns."""
        vitals = {}
        
        if not text:
            return vitals
        
        # First, look for VS: pattern (like "VS: 98.5 142/65 95 18 98RA")
        vs_pattern = r'VS[:\s]+([\d\s/\.]+(?:RA|%)?)'
        vs_match = re.search(vs_pattern, text, re.IGNORECASE)
        
        if vs_match:
            vs_string = vs_match.group(1)
            # Extract numbers and patterns from VS string
            numbers = re.findall(r'\d+(?:\.\d+)?(?:/\d+)?', vs_string)
            
            if len(numbers) >= 3:
                # Common order: Temp, BP, HR, RR, O2
                vitals['temperature'] = numbers[0] if len(numbers) > 0 else ''
                
                # Look for BP pattern (contains /)
                bp_candidates = [n for n in numbers if '/' in n]
                if bp_candidates:
                    vitals['blood_pressure'] = bp_candidates[0]
                    bp_index = numbers.index(bp_candidates[0])
                    remaining_numbers = numbers[bp_index + 1:]
                    
                    if len(remaining_numbers) >= 1:
                        vitals['heart_rate'] = remaining_numbers[0]
                    if len(remaining_numbers) >= 2:
                        vitals['respiratory_rate'] = remaining_numbers[1]
                    if len(remaining_numbers) >= 3:
                        vitals['oxygen_saturation'] = remaining_numbers[2]
        
        # Also try individual patterns for any missing vitals
        for vital_name, patterns in self.vital_patterns.items():
            if vital_name not in vitals or not vitals[vital_name]:
                for pattern in patterns:
                    match = re.search(pattern, text, re.IGNORECASE)
                    if match:
                        vitals[vital_name] = match.group(1)
                        break
        
        return vitals
    
    def extract_demographics(self, text: str) -> Dict[str, str]:
        """Extract demographic information."""
        demographics = {}
        
        # Age patterns
        age_patterns = [
            r'(\d{1,3})\s*(?:year|yr|y)[-\s]*old',
            r'(\d{1,3})\s*y/?o',
            r'Age:\s*(\d{1,3})',
        ]
        
        for pattern in age_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                demographics['age'] = match.group(1)
                break
        
        # Sex
        sex_match = re.search(r'Sex:\s*([MF])', text, re.IGNORECASE)
        if sex_match:
            demographics['sex'] = sex_match.group(1)
        
        # Service
        service_match = re.search(r'Service:\s*([A-Z]+)', text, re.IGNORECASE)
        if service_match:
            demographics['service'] = service_match.group(1)
        
        return demographics
    
    def process_single_text(self, text: str) -> Dict[str, str]:
        """Process a single discharge summary text."""
        result = {}
        
        if pd.isna(text) or text == '':
            return result
        
        # Extract all sections, but only keep non-empty ones
        for section_name in self.section_patterns.keys():
            content, is_empty = self.extract_section(text, section_name)
            if not is_empty:  # Only add non-empty sections
                result[section_name] = content
        
        # Extract vital signs from physical exam sections
        physical_text = ''
        for section in ['physical_exam', 'physical_exam_admission', 'physical_exam_discharge']:
            if section in result:
                physical_text += ' ' + result[section]
        
        vitals = self.extract_vital_signs(physical_text)
        for vital_name, value in vitals.items():
            if value:  # Only add non-empty vitals
                result[f'vital_{vital_name}'] = value
        
        # Extract demographics
        demographics = self.extract_demographics(text)
        for demo_name, value in demographics.items():
            if value:  # Only add non-empty demographics
                result[f'demo_{demo_name}'] = value
        
        return result
    
    def get_all_possible_columns(self, input_file: str, sample_size: int = 1000) -> List[str]:
        """Get all possible columns by sampling the data."""
        print("Analyzing data structure to determine all possible columns...")
        
        all_columns = set()
        processed_count = 0
        
        # Sample rows to determine all possible columns
        for chunk in pd.read_csv(input_file, chunksize=100):
            for _, row in chunk.iterrows():
                if processed_count >= sample_size:
                    break
                
                text = row.get('text', '')
                processed = self.process_single_text(text)
                all_columns.update(processed.keys())
                processed_count += 1
            
            if processed_count >= sample_size:
                break
        
        # Sort columns logically
        base_columns = ['subject_id', 'hadm_id', 'seq_num', 'icd_code', 'icd_version', 'long_title']
        section_columns = [col for col in sorted(all_columns) if not col.startswith(('vital_', 'demo_'))]
        vital_columns = [col for col in sorted(all_columns) if col.startswith('vital_')]
        demo_columns = [col for col in sorted(all_columns) if col.startswith('demo_')]
        
        final_columns = base_columns + section_columns + vital_columns + demo_columns
        
        print(f"Found {len(all_columns)} possible extracted columns")
        print(f"Sections: {len(section_columns)}, Vitals: {len(vital_columns)}, Demographics: {len(demo_columns)}")
        
        return final_columns
    
    def process_chunk(self, chunk: pd.DataFrame) -> pd.DataFrame:
        """Process a chunk of data."""
        print(f"Processing chunk with {len(chunk)} rows...")
        
        # Process each row
        all_extracted_data = []
        
        for idx, row in chunk.iterrows():
            text = row.get('text', '')
            processed = self.process_single_text(text)
            
            # Combine original row data with extracted data
            combined_row = row.to_dict()
            combined_row.update(processed)
            all_extracted_data.append(combined_row)
        
        # Convert to DataFrame
        result_df = pd.DataFrame(all_extracted_data)
        
        return result_df
    
    def process_file(self, input_file: str, output_file: str, chunk_size: int = 1000):
        """Process the entire file in chunks."""
        print(f"Starting processing of {input_file}")
        print(f"Chunk size: {chunk_size}")
        
        # Get total number of rows for progress tracking
        total_rows = sum(1 for _ in open(input_file)) - 1  # -1 for header
        print(f"Total rows to process: {total_rows}")
        
        # Determine all possible columns
        all_columns = self.get_all_possible_columns(input_file)
        
        processed_rows = 0
        chunk_num = 0
        
        # Process in chunks
        for chunk in pd.read_csv(input_file, chunksize=chunk_size):
            chunk_num += 1
            print(f"\nProcessing chunk {chunk_num}...")
            print(f"Progress: {processed_rows}/{total_rows} ({processed_rows/total_rows*100:.1f}%)")
            
            # Process the chunk
            processed_chunk = self.process_chunk(chunk)
            
            # Ensure all columns are present (fill missing with empty string)
            for col in all_columns:
                if col not in processed_chunk.columns:
                    processed_chunk[col] = ''
            
            # Reorder columns
            processed_chunk = processed_chunk[all_columns]
            
            # Write to output file
            if chunk_num == 1:
                # First chunk - write with header
                processed_chunk.to_csv(output_file, index=False, mode='w')
            else:
                # Subsequent chunks - append without header
                processed_chunk.to_csv(output_file, index=False, mode='a', header=False)
            
            processed_rows += len(chunk)
            
            # Clean up memory
            del processed_chunk, chunk
            gc.collect()
            
            print(f"Chunk {chunk_num} completed and saved")
        
        print(f"\nProcessing complete! Processed {processed_rows} total rows")
        return processed_rows
    
    def create_summary_report(self, output_file: str, sample_size: int = 10000):
        """Create a summary report of the processed data."""
        print("Creating summary report...")
        
        # Read a sample of the processed data
        try:
            sample_df = pd.read_csv(output_file, nrows=sample_size)
        except:
            sample_df = pd.read_csv(output_file)  # Read all if sample fails
        
        # Calculate completion rates for each section
        stats = []
        section_columns = [col for col in sample_df.columns if col not in 
                          ['subject_id', 'hadm_id', 'seq_num', 'icd_code', 'icd_version', 'long_title', 'text']]
        
        for col in section_columns:
            if col in sample_df.columns:
                total_count = len(sample_df)
                non_empty_count = (sample_df[col].notna() & (sample_df[col] != '')).sum()
                
                stats.append({
                    'section': col,
                    'completion_rate': non_empty_count / total_count,
                    'non_empty_count': non_empty_count,
                    'total_count': total_count
                })
        
        stats_df = pd.DataFrame(stats).sort_values('completion_rate', ascending=False)
        
        # Save summary
        summary_file = output_file.replace('.csv', '_summary.csv')
        stats_df.to_csv(summary_file, index=False)
        
        print(f"Summary report saved to {summary_file}")
        print("\nMost complete sections:")
        print(stats_df.head(15)[['section', 'completion_rate']].to_string(index=False))
        
        return stats_df

def main():
    """Main function to process MIMIC-IV data."""
    print("Enhanced MIMIC-IV Discharge Summary Processor")
    print("=" * 50)
    
    # Configuration
    input_file = "compact_merged_200_rows.csv"  # Replace with your file path
    output_file = "processed_mimic_enhanced_neu.csv"
    chunk_size = 1000  # Smaller chunks for better memory management
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found!")
        print("Please make sure the file path is correct.")
        return
    
    # Initialize processor
    processor = EnhancedMIMICProcessor()
    
    try:
        # Process the file
        processed_rows = processor.process_file(input_file, output_file, chunk_size)
        
        # Create summary report
        processor.create_summary_report(output_file)
        
        print(f"\n{'='*50}")
        print("PROCESSING COMPLETE!")
        print(f"Input file: {input_file}")
        print(f"Output file: {output_file}")
        print(f"Total rows processed: {processed_rows}")
        print(f"Chunk size used: {chunk_size}")
        print("\nKey improvements:")
        print("- Only non-empty sections are included")
        print("- Multiple heading variations are handled")
        print("- Flexible pattern matching")
        print("- Demographics and vitals extraction")
        print("- Comprehensive section coverage")
        
    except Exception as e:
        print(f"Error during processing: {e}")
        print("Try reducing the chunk_size if you're running out of memory.")

if __name__ == "__main__":
    main()
import pandas as pd
import re

def parse_medical_text_dynamic(text):
    """
    Dynamically parse medical text and extract ALL key-value pairs
    """
    # Dictionary to store extracted data
    extracted_data = {}
    
    # Fields to ignore as specified
    ignore_fields = [
        'Name:', 'Unit No:', 'Admission Date:', 'Discharge Date:', 
        'Date of Birth:', 'Attending:', 'Followup Instructions:', 
        'Social History:', 'Family History:'
    ]
    
    # Clean the text - remove extra whitespace and normalize
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Find all potential field headers (words followed by colon)
    # This regex looks for patterns like "Word:" or "Word Word:" at the start of lines or after whitespace
    field_pattern = r'(?:^|\s)([A-Za-z][A-Za-z\s\(\)\/\-&]*?):\s*'
    
    # Find all matches
    matches = list(re.finditer(field_pattern, text, re.MULTILINE))
    
    # Process each field
    for i, match in enumerate(matches):
        field_name = match.group(1).strip()
        field_with_colon = field_name + ':'
        
        # Skip ignored fields
        if field_with_colon in ignore_fields:
            continue
            
        # Find the start position of the content
        start_pos = match.end()
        
        # Find the end position (start of next field or end of text)
        if i + 1 < len(matches):
            end_pos = matches[i + 1].start()
        else:
            end_pos = len(text)
        
        # Extract the content
        content = text[start_pos:end_pos].strip()
        
        # Clean up the content
        content = re.sub(r'\s+', ' ', content).strip()
        content = re.sub(r'[.,;:]+$', '', content).strip()
        
        # Only add if content is not empty
        if content:
            # Clean field name for column header
            clean_field_name = field_name.strip()
            extracted_data[clean_field_name] = content
    
    return extracted_data

def parse_medical_text_hybrid(text):
    """
    Hybrid approach: Use predefined patterns for known fields, 
    then dynamically extract any remaining fields
    """
    # Dictionary to store extracted data
    extracted_data = {}
    
    # Fields to ignore as specified
    ignore_fields = [
        'Name:', 'Unit No:', 'Admission Date:', 'Discharge Date:', 
        'Date of Birth:', 'Attending:', 'Followup Instructions:', 
        'Social History:', 'Family History:'
    ]
    
    # Clean the text - remove extra whitespace and normalize
    text = re.sub(r'\s+', ' ', text).strip()
    
    # First, use predefined patterns for critical fields that need special handling
    critical_patterns = {
        'Sex': r'Sex:\s*([^\n\r]+?)(?=\s*Service:|$)',
        'Service': r'Service:\s*([^\n\r]+?)(?=\s*Allergies:|$)',
        'Allergies': r'Allergies:\s*(.*?)(?=\s*Attending:|Chief Complaint:|$)',
        'Chief Complaint': r'Chief Complaint:\s*(.*?)(?=\s*Major Surgical|$)',
        'Major Surgical or Invasive Procedure': r'Major Surgical or Invasive Procedure:\s*(.*?)(?=\s*History of Present Illness:|$)',
        'History of Present Illness': r'History of Present Illness:\s*(.*?)(?=\s*Past Medical History:|$)',
        'Past Medical History': r'Past Medical History:\s*(.*?)(?=\s*Physical Exam:|Social History:|$)',
        'Physical Exam': r'Physical Exam:\s*(.*?)(?=\s*Pertinent Results:|Discharge:|$)',
        'Pertinent Results': r'Pertinent Results:\s*(.*?)(?=\s*Brief Hospital Course:|$)',
        'Brief Hospital Course': r'Brief Hospital Course:\s*(.*?)(?=\s*Medications on Admission:|$)',
        'Medications on Admission': r'Medications on Admission:\s*(.*?)(?=\s*Discharge Medications:|$)',
        'Discharge Medications': r'Discharge Medications:\s*(.*?)(?=\s*Discharge Disposition:|$)',
        'Discharge Disposition': r'Discharge Disposition:\s*(.*?)(?=\s*Discharge Diagnosis:|$)',
        'Discharge Diagnosis': r'Discharge Diagnosis:\s*(.*?)(?=\s*Discharge Condition:|$)',
        'Discharge Condition': r'Discharge Condition:\s*(.*?)(?=\s*Discharge Instructions:|$)',
        'Discharge Instructions': r'Discharge Instructions:\s*(.*?)(?=\s*Followup Instructions:|$)'
    }
    
    # Extract using predefined patterns
    extracted_fields = set()
    for field, pattern in critical_patterns.items():
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            value = match.group(1).strip()
            value = re.sub(r'\s+', ' ', value).strip()
            value = re.sub(r'[.,;:]+$', '', value).strip()
            extracted_data[field] = value
            extracted_fields.add(field + ':')
    
    # Now dynamically extract any remaining fields
    field_pattern = r'(?:^|\s)([A-Za-z][A-Za-z\s\(\)\/\-&]*?):\s*'
    matches = list(re.finditer(field_pattern, text, re.MULTILINE))
    
    for i, match in enumerate(matches):
        field_name = match.group(1).strip()
        field_with_colon = field_name + ':'
        
        # Skip if already extracted or in ignore list
        if field_with_colon in ignore_fields or field_with_colon in extracted_fields:
            continue
            
        # Find content boundaries
        start_pos = match.end()
        if i + 1 < len(matches):
            end_pos = matches[i + 1].start()
        else:
            end_pos = len(text)
        
        # Extract and clean content
        content = text[start_pos:end_pos].strip()
        content = re.sub(r'\s+', ' ', content).strip()
        content = re.sub(r'[.,;:]+$', '', content).strip()
        
        # Only add if content is not empty and field name is reasonable
        if content and len(field_name) > 1 and len(field_name) < 50:
            extracted_data[field_name] = content
    
    return extracted_data

def process_medical_records(input_file, output_file, extraction_method='hybrid'):
    """
    Process the medical records CSV and create a new CSV with extracted fields
    
    extraction_method: 'hybrid' (recommended), 'dynamic', or 'predefined'
    """
    # Try to read the CSV file
    try:
        df = pd.read_csv(input_file)
        print("Successfully read as comma-separated CSV")
    except:
        try:
            df = pd.read_csv(input_file, sep='\t')
            print("Successfully read as tab-separated CSV")
        except Exception as e:
            print(f"Error reading file: {e}")
            return None
    
    # Create a list to store all extracted data
    extracted_records = []
    
    # Process each record
    for index, row in df.iterrows():
        # Get the original data
        record_data = {
            'subject_id': row['subject_id'],
            'hadm_id': row['hadm_id'],
            'seq_num': row['seq_num'],
            'icd_code': row['icd_code'],
            'icd_version': row['icd_version'],
            'long_title': row['long_title']
        }
        
        # Extract data from the text column
        if pd.notna(row['text']):
            if extraction_method == 'dynamic':
                extracted_data = parse_medical_text_dynamic(row['text'])
            elif extraction_method == 'hybrid':
                extracted_data = parse_medical_text_hybrid(row['text'])
            else:  # predefined only
                extracted_data = parse_medical_text_predefined(row['text'])
            
            record_data.update(extracted_data)
        
        extracted_records.append(record_data)
    
    # Create new DataFrame
    new_df = pd.DataFrame(extracted_records)
    
    # Fill NaN values with empty strings for better readability
    new_df = new_df.fillna('')
    
    # Save to new CSV
    new_df.to_csv(output_file, index=False)
    print(f"Processed {len(extracted_records)} records and saved to {output_file}")
    
    # Print statistics
    print(f"\nExtraction Statistics:")
    print(f"Total columns created: {len(new_df.columns)}")
    print(f"Original columns: 6 (subject_id, hadm_id, seq_num, icd_code, icd_version, long_title)")
    print(f"Extracted medical fields: {len(new_df.columns) - 6}")
    
    return new_df

def parse_medical_text_predefined(text):
    """
    Original predefined-only extraction for comparison
    """
    extracted_data = {}
    ignore_fields = [
        'Name:', 'Unit No:', 'Admission Date:', 'Discharge Date:', 
        'Date of Birth:', 'Attending:', 'Followup Instructions:', 
        'Social History:', 'Family History:'
    ]
    
    text = re.sub(r'\s+', ' ', text).strip()
    
    patterns = {
        'Sex': r'Sex:\s*([^\n\r]+?)(?=\s*Service:|$)',
        'Service': r'Service:\s*([^\n\r]+?)(?=\s*Allergies:|$)',
        'Allergies': r'Allergies:\s*(.*?)(?=\s*Attending:|Chief Complaint:|$)',
        'Chief Complaint': r'Chief Complaint:\s*(.*?)(?=\s*Major Surgical|$)',
        'Major Surgical or Invasive Procedure': r'Major Surgical or Invasive Procedure:\s*(.*?)(?=\s*History of Present Illness:|$)',
        'History of Present Illness': r'History of Present Illness:\s*(.*?)(?=\s*Past Medical History:|$)',
        'Past Medical History': r'Past Medical History:\s*(.*?)(?=\s*Physical Exam:|Social History:|$)',
        'Physical Exam': r'Physical Exam:\s*(.*?)(?=\s*Pertinent Results:|Discharge:|$)',
        'Pertinent Results': r'Pertinent Results:\s*(.*?)(?=\s*Brief Hospital Course:|$)',
        'Brief Hospital Course': r'Brief Hospital Course:\s*(.*?)(?=\s*Medications on Admission:|$)',
        'Medications on Admission': r'Medications on Admission:\s*(.*?)(?=\s*Discharge Medications:|$)',
        'Discharge Medications': r'Discharge Medications:\s*(.*?)(?=\s*Discharge Disposition:|$)',
        'Discharge Disposition': r'Discharge Disposition:\s*(.*?)(?=\s*Discharge Diagnosis:|$)',
        'Discharge Diagnosis': r'Discharge Diagnosis:\s*(.*?)(?=\s*Discharge Condition:|$)',
        'Discharge Condition': r'Discharge Condition:\s*(.*?)(?=\s*Discharge Instructions:|$)',
        'Discharge Instructions': r'Discharge Instructions:\s*(.*?)(?=\s*Followup Instructions:|$)'
    }
    
    for field, pattern in patterns.items():
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            value = match.group(1).strip()
            value = re.sub(r'\s+', ' ', value).strip()
            value = re.sub(r'[.,;:]+$', '', value).strip()
            extracted_data[field] = value
        else:
            extracted_data[field] = ''
    
    return extracted_data

# Example usage
if __name__ == "__main__":
    input_file = 'compact_merged_200_rows.csv'
    output_file = 'd_processed_medical_records.csv'
    
    try:
        # Use hybrid method (recommended) - combines predefined patterns with dynamic extraction
        result_df = process_medical_records(input_file, output_file, extraction_method='hybrid')
        
        print("\nColumns in the new CSV:")
        for col in result_df.columns:
            print(f"- {col}")
        
        print(f"\nFirst record sample (showing non-empty fields only):")
        for col in result_df.columns:
            if col in result_df.columns and len(str(result_df.iloc[0][col])) > 0:
                value = str(result_df.iloc[0][col])
                display_value = value[:100] + "..." if len(value) > 100 else value
                print(f"{col}: {display_value}")
        
        # Optional: Show what fields were found across all records
        print(f"\nAll unique medical fields found across all records:")
        medical_fields = [col for col in result_df.columns if col not in 
                         ['subject_id', 'hadm_id', 'seq_num', 'icd_code', 'icd_version', 'long_title']]
        for field in sorted(medical_fields):
            non_empty_count = (result_df[field] != '').sum()
            print(f"- {field} (found in {non_empty_count}/{len(result_df)} records)")
        
    except Exception as e:
        print(f"Error processing file: {e}")
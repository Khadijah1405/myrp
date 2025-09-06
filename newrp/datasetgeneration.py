import pandas as pd
import re

def clean_extracted_value(value):
    """
    Clean extracted values by removing unwanted characters and formatting
    """
    if not value or pd.isna(value):
        return ''
    
    # Convert to string
    value = str(value).strip()
    
    # Remove lines that are just formatting characters
    lines = value.split('\n')
    cleaned_lines = []
    
    for line in lines:
        line = line.strip()
        # Skip lines that are mostly formatting characters
        if re.match(r'^[_=\-\*\+\#\|~`]{3,}$', line):
            continue
        # Skip empty lines
        if not line:
            continue
        # Remove leading/trailing formatting characters from each line
        line = re.sub(r'^[_=\-\*\+\#\|~`\s]+', '', line)
        line = re.sub(r'[_=\-\*\+\#\|~`\s]+$', '', line)
        
        if line:  # Only add non-empty lines
            cleaned_lines.append(line)
    
    # Join cleaned lines back together
    cleaned_value = ' '.join(cleaned_lines)
    
    # Additional cleaning
    # Remove multiple consecutive spaces
    cleaned_value = re.sub(r'\s+', ' ', cleaned_value)
    
    # Remove standalone formatting characters scattered in text
    cleaned_value = re.sub(r'\s+[_=\-\*\+\#\|~`]+\s+', ' ', cleaned_value)
    
    # Remove formatting characters at the beginning and end
    cleaned_value = re.sub(r'^[_=\-\*\+\#\|~`\s]+', '', cleaned_value)
    cleaned_value = re.sub(r'[_=\-\*\+\#\|~`\s]+$', '', cleaned_value)
    
    # Remove trailing punctuation if it's excessive
    cleaned_value = re.sub(r'[.,;:]+$', '', cleaned_value).strip()
    
    return cleaned_value

def parse_medical_text(text):
    """
    Parse medical text and extract key-value pairs with enhanced cleaning
    """
    # Dictionary to store extracted data
    extracted_data = {}
    
    # Fields to ignore as specified - REMOVED "Family History:" from here
    ignore_fields = [
        'Name:', 'Unit No:', 'Admission Date:', 'Discharge Date:', 
        'Date of Birth:', 'Attending:', 'Followup Instructions:', 
        'Social History:'
    ]
    
    # Clean the text - remove extra whitespace and normalize
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Define patterns for different sections - ADDED Family History pattern
    patterns = {
        'Sex:': r'Sex:\s*([^\n\r]+?)(?=\s*Service:|$)',
        'Service:': r'Service:\s*([^\n\r]+?)(?=\s*Allergies:|$)',
        'Allergies:': r'Allergies:\s*(.*?)(?=\s*Attending:|Chief Complaint:|$)',
        'Chief Complaint:': r'Chief Complaint:\s*(.*?)(?=\s*Major Surgical|$)',
        'Major Surgical or Invasive Procedure:': r'Major Surgical or Invasive Procedure:\s*(.*?)(?=\s*History of Present Illness:|$)',
        'History of Present Illness:': r'History of Present Illness:\s*(.*?)(?=\s*Past Medical History:|$)',
        'Past Medical History:': r'Past Medical History:\s*(.*?)(?=\s*Physical Exam:|Social History:|Family History:|$)',
        'Family History:': r'Family History:\s*(.*?)(?=\s*Physical Exam:|Pertinent Results:|$)',
        'Physical Exam:': r'Physical Exam:\s*(.*?)(?=\s*Pertinent Results:|Discharge:|$)',
        'Pertinent Results:': r'Pertinent Results:\s*(.*?)(?=\s*Brief Hospital Course:|$)',
        'Brief Hospital Course:': r'Brief Hospital Course:\s*(.*?)(?=\s*Medications on Admission:|$)',
        'Medications on Admission:': r'Medications on Admission:\s*(.*?)(?=\s*Discharge Medications:|$)',
        'Discharge Medications:': r'Discharge Medications:\s*(.*?)(?=\s*Discharge Disposition:|$)',
        'Discharge Disposition:': r'Discharge Disposition:\s*(.*?)(?=\s*Discharge Diagnosis:|$)',
        'Discharge Diagnosis:': r'Discharge Diagnosis:\s*(.*?)(?=\s*Discharge Condition:|$)',
        'Discharge Condition:': r'Discharge Condition:\s*(.*?)(?=\s*Discharge Instructions:|$)',
        'Discharge Instructions:': r'Discharge Instructions:\s*(.*?)(?=\s*Followup Instructions:|$)'
    }
    
    # Extract data for each pattern
    for field, pattern in patterns.items():
        if field not in ignore_fields:
            match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
            if match:
                value = match.group(1).strip()
                # Apply enhanced cleaning
                cleaned_value = clean_extracted_value(value)
                extracted_data[field.replace(':', '')] = cleaned_value
            else:
                extracted_data[field.replace(':', '')] = ''
    
    return extracted_data

# Read the CSV file
def process_medical_records(input_file, output_file):
    """
    Process the medical records CSV and create a new CSV with extracted fields
    Updated to handle discharge summary CSV format
    """
    # Try to read the CSV file - first try comma-separated, then tab-separated
    try:
        df = pd.read_csv(input_file)  # Default comma-separated CSV
        print("Successfully read as comma-separated CSV")
    except:
        try:
            df = pd.read_csv(input_file, sep='\t')  # Tab-separated
            print("Successfully read as tab-separated CSV")
        except Exception as e:
            print(f"Error reading file: {e}")
            return None
    
    # Print column names to verify structure
    print(f"Columns found in CSV: {list(df.columns)}")
    
    # Create a list to store all extracted data
    extracted_records = []
    
    # Process each record
    for index, row in df.iterrows():
        print(f"Processing record {index + 1}/{len(df)}")
        
        # Get the original data - updated for discharge summary format
        record_data = {
            'note_id': row['note_id'],
            'subject_id': row['subject_id'],
            'hadm_id': row['hadm_id'],
            'note_type': row['note_type'],
            'note_seq': row['note_seq'],
            'charttime': row['charttime'],
            'storetime': row['storetime']
        }
        
        # Extract data from the text column
        if pd.notna(row['text']):
            extracted_data = parse_medical_text(row['text'])
            record_data.update(extracted_data)
        
        extracted_records.append(record_data)
    
    # Create new DataFrame
    new_df = pd.DataFrame(extracted_records)
    
    # Additional cleaning pass - clean any remaining formatting in all extracted columns
    # Updated to exclude the new column names
    extracted_columns = [col for col in new_df.columns if col not in 
                        ['note_id', 'subject_id', 'hadm_id', 'note_type', 'note_seq', 'charttime', 'storetime']]
    
    for col in extracted_columns:
        new_df[col] = new_df[col].apply(clean_extracted_value)
    
    # Save to new CSV
    new_df.to_csv(output_file, index=False)
    print(f"Processed {len(extracted_records)} records and saved to {output_file}")
    
    return new_df

def preview_cleaning_results(df, num_samples=3):
    """
    Preview the cleaning results by showing before/after samples
    Updated to exclude the new column names
    """
    print("\n" + "="*50)
    print("CLEANING RESULTS PREVIEW")
    print("="*50)
    
    # Updated to exclude the new column names
    extracted_columns = [col for col in df.columns if col not in 
                        ['note_id', 'subject_id', 'hadm_id', 'note_type', 'note_seq', 'charttime', 'storetime']]
    
    for i in range(min(num_samples, len(df))):
        print(f"\nRecord {i+1}:")
        print("-" * 30)
        for col in extracted_columns:
            value = str(df.iloc[i][col])
            if value and len(value) > 0:
                # Show truncated value
                display_value = value[:150] + "..." if len(value) > 150 else value
                print(f"{col}: {display_value}")
        print()

# Example usage
if __name__ == "__main__":
    # Replace with your actual discharge summary CSV file path
    input_file = 'discharge.csv'  # Change this to your discharge summary CSV file name
    output_file = 'discharge_records_cleanfull.csv'
    
    try:
        # Process the file
        result_df = process_medical_records(input_file, output_file)
        
        # Display the columns in the new CSV
        print("\nColumns in the new CSV:")
        for col in result_df.columns:
            print(f"- {col}")
        
        # Preview cleaning results
        preview_cleaning_results(result_df)
        
        print(f"\nCleaned data saved to: {output_file}")
        
    except Exception as e:
        print(f"Error processing file: {e}")
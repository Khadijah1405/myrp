import json
import uuid
import re
import os

# Configuration
MAX_CHUNK_SIZE = 2000
OVERLAP_SIZE = 200
BOUNDARY_CHARS = ".\n!?;)"
MIN_CHUNK_SIZE = 200

# Clinical sections to split
SPLIT_FIELDS = {
    "History_of_Present_Illness", 
    "Past_Medical_History",
    "Physical_Exam",
    "Pertinent_Results",
    "Brief_Hospital_Course",
    "Discharge_Instructions"
}

# Global mapping for hadm_id to sequential numbers
hadm_id_mapping = {}
next_sequence_number = 1

def get_sequence_number(hadm_id):
    """Get or create sequential number for hadm_id"""
    global next_sequence_number
    if hadm_id not in hadm_id_mapping:
        hadm_id_mapping[hadm_id] = next_sequence_number
        next_sequence_number += 1
    return hadm_id_mapping[hadm_id]

def split_text(text, max_size=MAX_CHUNK_SIZE, overlap=OVERLAP_SIZE):
    """Improved text splitting that preserves 100% of content"""
    if len(text) <= max_size:
        return [text]
    
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = min(start + max_size, text_length)
        
        # Find natural boundary within acceptable range
        boundary = end
        if end < text_length:
            # Look for boundaries in order of preference
            best_boundary = -1
            for boundary_char in BOUNDARY_CHARS:
                pos = text.rfind(boundary_char, start + int(max_size * 0.7), end)
                if pos > best_boundary and pos > start:
                    best_boundary = pos + 1
            
            if best_boundary > start:
                boundary = best_boundary
            else:
                # Fallback to word boundary
                space_pos = text.rfind(' ', start + int(max_size * 0.8), end)
                if space_pos > start:
                    boundary = space_pos + 1
        
        # Extract chunk
        chunk = text[start:boundary].strip()
        
        # Only add non-empty chunks
        if chunk:
            chunks.append(chunk)
        
        # Move start position ensuring we don't skip content
        if boundary >= text_length:
            break
        
        # Calculate overlap for next chunk
        next_start = max(boundary - overlap, start + 1)
        
        # Ensure we make progress and don't create infinite loops
        if next_start <= start:
            next_start = start + 1
        
        start = next_start
    
    return chunks

def create_base_structure(record):
    """Create base structure with metadata first"""
    demo = record['demographics']
    sequence_num = get_sequence_number(record['hadm_id'])
    
    base_structure = {
        "metadata": {
            "patient_id": record['subject_id'],
            "admission_id": record['hadm_id'],
            "sex": demo['Sex'],
            "service": demo['Service'],
            "sequence_number": sequence_num
        },
        "heading": "",  # Will be set by specific functions
        "content": "",  # Will be set by specific functions
        "id": ""       # Will be set by specific functions
    }
    return base_structure

def create_diagnoses_chunk(record):
    """Create formatted diagnoses chunk"""
    base = create_base_structure(record)
    
    diagnoses = [
        f"{i}. {dx['long_title']} (ICD{dx['icd_version']}: {dx['icd_code']})"
        for i, dx in enumerate(record['diagnoses'], 1)
    ]
    
    # Add primary diagnosis to metadata
    primary_dx = ""
    if record['diagnoses']:
        primary_dx = record['diagnoses'][0]['long_title']
        base["metadata"]["primary_diagnosis"] = primary_dx
    
    # Create optimized RAG structure
    return {
        "id": str(uuid.uuid4()),
        "text": f"diagnoses: {primary_dx} | Details: " + "\n".join(diagnoses),
        "metadata": base["metadata"] | {"heading": "diagnoses"}
    }

def create_demographics_chunk(record):
    """Create demographics chunk"""
    base = create_base_structure(record)
    demo = record['demographics']
    
    # Create optimized RAG structure
    return {
        "id": str(uuid.uuid4()),
        "text": f"demographics: Sex: {demo['Sex']} | Service: {demo['Service']}",
        "metadata": base["metadata"] | {"heading": "demographics"}
    }

def process_clinical_field(record, field, content):
    """Process clinical fields with improved chunking"""
    chunks = []
    
    if field in SPLIT_FIELDS and len(content) > MAX_CHUNK_SIZE:
        content_chunks = split_text(content)
        
        # Verify content preservation
        reconstructed = "".join(content_chunks)
        if len(reconstructed.replace(" ", "").replace("\n", "")) < len(content.replace(" ", "").replace("\n", "")):
            print(f"Warning: Potential content loss in {field}. Using single chunk.")
            content_chunks = [content]
        
        for i, chunk_text in enumerate(content_chunks):
            base = create_base_structure(record)
            chunk_id = str(uuid.uuid4())
            
            # Create optimized RAG structure
            chunks.append({
                "id": chunk_id,
                "text": f"{field.lower()}: {chunk_text}",
                "metadata": base["metadata"] | {
                    "heading": field.lower(),
                    "chunk_index": i,
                    "total_chunks": len(content_chunks)
                }
            })
    else:
        base = create_base_structure(record)
        chunk_id = str(uuid.uuid4())
        
        # Create optimized RAG structure
        chunks.append({
            "id": chunk_id,
            "text": f"{field.lower()}: {content}",
            "metadata": base["metadata"] | {"heading": field.lower()}
        })
    
    return chunks

def verify_content_preservation(original_records, all_chunks):
    """Comprehensive content verification"""
    print("Verifying content preservation...")
    
    # Count original content
    original_content = {}
    for record in original_records:
        hadm_id = record['hadm_id']
        original_content[hadm_id] = {}
        
        # Count clinical data
        clinical_data = record.get('clinical_data', {})
        for field, content in clinical_data.items():
            if content and isinstance(content, str):
                original_content[hadm_id][field] = len(content.strip())
    
    # Count chunked content
    chunked_content = {}
    for chunk in all_chunks:
        hadm_id = chunk['metadata']['admission_id']
        heading = chunk['metadata']['heading']  # Now stored in metadata
        
        if hadm_id not in chunked_content:
            chunked_content[hadm_id] = {}
        if heading not in chunked_content[hadm_id]:
            chunked_content[hadm_id][heading] = 0
        
        # Extract content from text field (removing heading prefix)
        text_content = chunk['text'].split(':', 1)[1].strip() if ':' in chunk['text'] else chunk['text']
        chunked_content[hadm_id][heading] += len(text_content.strip())
    
    # Compare
    issues = []
    for hadm_id, fields in original_content.items():
        for field, orig_len in fields.items():
            chunked_len = chunked_content.get(hadm_id, {}).get(field.lower(), 0)
            if chunked_len < orig_len * 0.95:  # Allow 5% variance for whitespace
                issues.append(f"HADM {hadm_id}, field {field}: {orig_len} -> {chunked_len}")
    
    if issues:
        print(f"Content preservation issues found in {len(issues)} cases:")
        for issue in issues[:10]:  # Show first 10
            print(f"  {issue}")
        if len(issues) > 10:
            print(f"  ... and {len(issues) - 10} more")
        return False
    else:
        print("Content preservation verified successfully!")
        return True

def process_record(record):
    """Process a single patient record"""
    chunks = []
    
    # Core metadata chunks
    chunks.append(create_demographics_chunk(record))
    
    # Diagnoses chunk if exists
    if 'diagnoses' in record and record['diagnoses']:
        chunks.append(create_diagnoses_chunk(record))
    
    # Clinical data chunks
    clinical_data = record.get('clinical_data', {})
    for field, content in clinical_data.items():
        if content and isinstance(content, str) and content.strip():
            field_chunks = process_clinical_field(record, field, content)
            chunks.extend(field_chunks)
    
    return chunks

def chunk_clinical_data(input_file, output_file):
    """Main chunking function with optimized RAG structure"""
    global hadm_id_mapping, next_sequence_number
    
    print(f"Loading {input_file}...")
    with open(input_file, 'r') as f:
        records = json.load(f)
    
    total_records = len(records)
    print(f"Processing {total_records} records...")
    
    # Reset global counters
    hadm_id_mapping = {}
    next_sequence_number = 1
    
    all_chunks = []
    for i, record in enumerate(records):
        if i % 100 == 0:
            print(f"Processing record {i+1}/{total_records}")
        
        try:
            record_chunks = process_record(record)
            all_chunks.extend(record_chunks)
        except Exception as e:
            print(f"Error processing record {i+1} (HADM: {record.get('hadm_id', 'unknown')}): {e}")
            continue
    
    print(f"Generated {len(all_chunks)} chunks from {total_records} records")
    print(f"Created {len(hadm_id_mapping)} unique HADM ID mappings")
    
    # Verify content preservation
    verify_ok = verify_content_preservation(records, all_chunks)
    
    # Save to JSON
    print(f"Saving to {output_file}...")
    with open(output_file, 'w') as f:
        json.dump(all_chunks, f, indent=2)
    
    # Save HADM ID mapping for reference
    mapping_file = output_file.replace('.json', '_hadm_mapping.json')
    with open(mapping_file, 'w') as f:
        json.dump(hadm_id_mapping, f, indent=2)
    
    print(f"Chunking complete! HADM ID mapping saved to {mapping_file}")
    print(f"Optimized RAG structure: id | text | metadata")

# Configuration
INPUT_FILE = "clinical_data.json"
OUTPUT_FILE = "fullmetaopp_clinical_chunks.json"

if __name__ == "__main__":
    chunk_clinical_data(INPUT_FILE, OUTPUT_FILE)
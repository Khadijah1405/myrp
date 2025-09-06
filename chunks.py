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

def split_text(text, max_size=MAX_CHUNK_SIZE, overlap=OVERLAP_SIZE):
    """Text splitting that preserves 100% of content"""
    if len(text) <= max_size:
        return [text]
    
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = min(start + max_size, text_length)
        
        # Preserve clinical context by finding natural boundaries
        boundary = end
        if end < text_length:
            # Prioritize clinical boundaries
            for boundary_char in BOUNDARY_CHARS:
                pos = text.rfind(boundary_char, start + int(max_size * 0.8), end)
                if pos != -1:
                    boundary = pos + 1  # Include boundary character
                    break
            
            # Fallback to word boundary if needed
            if boundary == end:
                space_pos = text.rfind(' ', start + int(max_size * 0.9), end)
                if space_pos != -1:
                    boundary = space_pos + 1
        
        # Ensure we don't create micro-chunks
        if boundary - start < MIN_CHUNK_SIZE and start > 0:
            # Merge with previous chunk instead of creating a small fragment
            chunks[-1] = chunks[-1] + text[start:boundary]
            start = boundary
            continue
        
        # Add chunk (preserving all content)
        chunk = text[start:boundary]
        chunks.append(chunk)
        
        # Next start with overlap (but never skip content)
        start = max(boundary - overlap, start + 1)  # Ensure progress
    
    return chunks

def create_diagnoses_chunk(record):
    """Create formatted diagnoses chunk without redundant headers"""
    diagnoses = [
        f"{i}. {dx['long_title']} (ICD{dx['icd_version']}: {dx['icd_code']})"
        for i, dx in enumerate(record['diagnoses'], 1)
    ]
    
    return {
        "id": str(uuid.uuid4()),
        "content": "\n".join(diagnoses),
        "chunk_type": "diagnoses",
        "patient_id": record['subject_id'],
        "admission_id": record['hadm_id'],
        "sex": record['demographics']['Sex'],
        "service": record['demographics']['Service'],
        "metadata": {
            "primary_diagnosis": record['diagnoses'][0]['long_title'] if record['diagnoses'] else ""
        }
    }

def create_demographics_chunk(record):
    """Create demographics chunk with top-level fields"""
    demo = record['demographics']
    return {
        "id": str(uuid.uuid4()),
        "content": f"Sex: {demo['Sex']}\nService: {demo['Service']}",
        "chunk_type": "demographics",
        "patient_id": record['subject_id'],
        "admission_id": record['hadm_id'],
        "sex": demo['Sex'],
        "service": demo['Service'],
        "metadata": {}
    }

def process_clinical_field(record, field, content):
    """Process clinical fields with minimal metadata"""
    chunks = []
    demo = record['demographics']
    
    if field in SPLIT_FIELDS and len(content) > MAX_CHUNK_SIZE:
        content_chunks = split_text(content)
        for i, chunk_text in enumerate(content_chunks):
            chunks.append({
                "id": str(uuid.uuid4()),
                "content": chunk_text,
                "chunk_type": field.lower(),
                "patient_id": record['subject_id'],
                "admission_id": record['hadm_id'],
                "sex": demo['Sex'],
                "service": demo['Service'],
                "metadata": {
                    "chunk_index": i, 
                    "total_chunks": len(content_chunks)
                }
            })
    else:
        chunks.append({
            "id": str(uuid.uuid4()),
            "content": content,
            "chunk_type": field.lower(),
            "patient_id": record['subject_id'],
            "admission_id": record['hadm_id'],
            "sex": demo['Sex'],
            "service": demo['Service'],
            "metadata": {}
        })
    
    return chunks

def verify_content_preservation(original, chunks):
    """Ensure no content loss during chunking"""
    reconstructed = "".join(chunk['content'] for chunk in chunks)
    return reconstructed == original

def process_record(record):
    """Process a single patient record with optimized structure"""
    chunks = []
    demo = record['demographics']
    
    # Core metadata chunks
    chunks.append(create_demographics_chunk(record))
    
    # Diagnoses chunk if exists
    if 'diagnoses' in record and record['diagnoses']:
        chunks.append(create_diagnoses_chunk(record))
    
    # Clinical data chunks
    clinical_data = record.get('clinical_data', {})
    for field, content in clinical_data.items():
        if content and isinstance(content, str):
            field_chunks = process_clinical_field(record, field, content)
            
            # Verify no content loss for this field
            if not verify_content_preservation(content, field_chunks):
                # Fallback: keep as single chunk if verification fails
                print(f"Content verification failed for {field}. Using fallback.")
                field_chunks = [{
                    "id": str(uuid.uuid4()),
                    "content": content,
                    "chunk_type": field.lower(),
                    "patient_id": record['subject_id'],
                    "admission_id": record['hadm_id'],
                    "sex": demo['Sex'],
                    "service": demo['Service'],
                    "metadata": {"fallback_used": True}
                }]
            
            chunks.extend(field_chunks)
    
    return chunks

def chunk_clinical_data(input_file, output_file):
    """Main chunking function with optimized structure"""
    print(f"Loading {input_file}...")
    with open(input_file, 'r') as f:
        records = json.load(f)
    
    total_records = len(records)
    print(f"Processing {total_records} records...")
    
    all_chunks = []
    for i, record in enumerate(records):
        if i % 100 == 0:
            print(f"Processing record {i+1}/{total_records}")
        record_chunks = process_record(record)
        all_chunks.extend(record_chunks)
    
    # Final verification
    total_original_length = sum(len(content) for record in records 
                               for content in record.get('clinical_data', {}).values() 
                               if isinstance(content, str))
    
    total_chunked_length = sum(len(chunk['content']) for chunk in all_chunks)
    
    print(f"Original content length: {total_original_length:,} characters")
    print(f"Chunked content length: {total_chunked_length:,} characters")
    
    if total_chunked_length < total_original_length:
        print("Warning: Potential content loss detected!")
    else:
        print("Content preservation verified")
    
    print(f"Generated {len(all_chunks)} chunks")
    
    # Save to JSON
    print(f"Saving to {output_file}...")
    with open(output_file, 'w') as f:
        json.dump(all_chunks, f, indent=2)
    
    print("Chunking complete with optimized structure")

# Configuration
INPUT_FILE = "clinical_data.json"
OUTPUT_FILE = "full_preserved_clinical_chunks.json"

if __name__ == "__main__":
    chunk_clinical_data(INPUT_FILE, OUTPUT_FILE)
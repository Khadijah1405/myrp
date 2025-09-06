import json

def extract_sample_from_valid_json(input_file: str, output_file: str, sample_size: int = 20):
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("JSON must be an array of objects at the top level.")

    sample = data[:sample_size]

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(sample, f, indent=2)

    print(f"✅ Sample of {sample_size} records written to: {output_file}")

# Example usage
input_file = 'preprocessed_clinical_chunks.json'
output_file = 'samplechunks.json'
extract_sample_from_valid_json(input_file, output_file, sample_size=5)

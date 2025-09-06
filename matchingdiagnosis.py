import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
from typing import Tuple, List
import warnings
warnings.filterwarnings('ignore')

def preprocess_text(text):
    """
    Preprocess text for better matching by cleaning and normalizing
    """
    if pd.isna(text) or text == '':
        return ''
    
    # Convert to lowercase
    text = str(text).lower()
    
    # Remove special characters and extra whitespace
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    
    # Strip whitespace
    text = text.strip()
    
    return text

def find_best_match(query_text, category_descriptions, vectorizer, category_vectors, threshold=0.1):
    """
    Find the best matching category description for a given query text
    
    Args:
        query_text: Text to match (diagnosis)
        category_descriptions: List of category descriptions
        vectorizer: Fitted TF-IDF vectorizer
        category_vectors: Pre-computed TF-IDF vectors for categories
        threshold: Minimum similarity score to consider a match
    
    Returns:
        tuple: (best_match_text, similarity_score)
    """
    if not query_text or query_text.strip() == '':
        return '', 0.0
    
    # Vectorize the query text
    query_vector = vectorizer.transform([query_text])
    
    # Compute cosine similarities
    similarities = cosine_similarity(query_vector, category_vectors).flatten()
    
    # Find the best match
    best_idx = np.argmax(similarities)
    best_score = similarities[best_idx]
    
    # Return the best match if it meets the threshold
    if best_score >= threshold:
        return category_descriptions[best_idx], best_score
    else:
        return '', 0.0

def combine_diagnoses(primary, secondary):
    """
    Combine primary and secondary diagnoses for better matching
    """
    primary = str(primary) if not pd.isna(primary) else ''
    secondary = str(secondary) if not pd.isna(secondary) else ''
    
    # Combine non-empty diagnoses
    combined = []
    if primary.strip():
        combined.append(primary.strip())
    if secondary.strip():
        combined.append(secondary.strip())
    
    return ' '.join(combined)

def match_categories_to_diagnoses(current_csv_path, categories_csv_path, output_csv_path=None):
    """
    Main function to match category descriptions to diagnoses using cosine similarity
    
    Args:
        current_csv_path: Path to the current CSV file with diagnoses
        categories_csv_path: Path to the categories CSV file
        output_csv_path: Path for output CSV (optional, defaults to adding '_matched' suffix)
    """
    
    print("🔄 Loading CSV files...")
    
    # Load the CSV files
    try:
        current_df = pd.read_csv(current_csv_path)
        categories_df = pd.read_csv(categories_csv_path)
    except Exception as e:
        print(f"❌ Error loading CSV files: {e}")
        return None
    
    print(f"✅ Loaded {len(current_df)} rows from current CSV")
    print(f"✅ Loaded {len(categories_df)} categories")
    
    # Display column information
    print(f"\n📊 Current CSV columns: {list(current_df.columns)}")
    print(f"📋 Categories CSV columns: {list(categories_df.columns)}")
    
    # Check for required columns - try different variations
    category_description_col = None
    possible_category_cols = ['category_description', 'category description', 'Category_Description', 'Category Description']
    
    for col in categories_df.columns:
        if col in possible_category_cols:
            category_description_col = col
            break
    
    if not category_description_col:
        print("❌ Error: Category description column not found in categories CSV")
        print(f"Available columns: {list(categories_df.columns)}")
        print(f"Looking for one of: {possible_category_cols}")
        return None
    
    print(f"✅ Using category column: '{category_description_col}'")
    
    # Try to identify diagnosis columns
    diagnosis_columns = []
    possible_primary_cols = ['Primary_Diagnosis', 'primary diagnosis', 'primary_diagnosis', 'diagnosis_primary', 'primary']
    possible_secondary_cols = ['Secondary_Diagnosis', 'secondary diagnosis', 'secondary_diagnosis', 'diagnosis_secondary', 'secondary']
    
    primary_col = None
    secondary_col = None
    
    # Find primary diagnosis column
    for col in current_df.columns:
        if col.lower() in [c.lower() for c in possible_primary_cols]:
            primary_col = col
            break
    
    # Find secondary diagnosis column
    for col in current_df.columns:
        if col.lower() in [c.lower() for c in possible_secondary_cols]:
            secondary_col = col
            break
    
    print(f"\n🔍 Identified columns:")
    print(f"   Primary diagnosis: {primary_col}")
    print(f"   Secondary diagnosis: {secondary_col}")
    
    if not primary_col and not secondary_col:
        print("❌ Error: Could not find diagnosis columns")
        print("Please ensure your CSV has columns like 'primary diagnosis' or 'secondary diagnosis'")
        return None
    
    print("\n🧹 Preprocessing text data...")
    
    # Preprocess category descriptions
    categories_df['processed_description'] = categories_df[category_description_col].apply(preprocess_text)
    
    # Remove empty categories
    categories_df = categories_df[categories_df['processed_description'] != ''].reset_index(drop=True)
    
    print(f"✅ {len(categories_df)} valid categories after preprocessing")
    
    # Preprocess diagnosis data
    current_df['processed_primary'] = ''
    current_df['processed_secondary'] = ''
    
    if primary_col:
        current_df['processed_primary'] = current_df[primary_col].apply(preprocess_text)
    
    if secondary_col:
        current_df['processed_secondary'] = current_df[secondary_col].apply(preprocess_text)
    
    print("\n🤖 Training TF-IDF vectorizer...")
    
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 3),  # Use unigrams, bigrams, and trigrams
        stop_words='english',
        lowercase=True,
        min_df=1,  # Include terms that appear in at least 1 document
        max_df=0.95  # Exclude terms that appear in more than 95% of documents
    )
    
    # Fit vectorizer on category descriptions
    category_descriptions = categories_df['processed_description'].tolist()
    category_vectors = vectorizer.fit_transform(category_descriptions)
    
    print("✅ TF-IDF vectorizer trained")
    
    print("\n🎯 Finding best matches...")
    
    # Initialize result columns - only primary and secondary matches
    current_df['primary_match'] = ''
    current_df['primary_match_score'] = 0.0
    current_df['secondary_match'] = ''
    current_df['secondary_match_score'] = 0.0
    
    # Find matches for individual diagnoses only
    for idx, row in current_df.iterrows():
        if idx % 100 == 0:
            print(f"   Processing row {idx + 1}/{len(current_df)}")
        
        # Match primary diagnosis
        if row['processed_primary']:
            match, score = find_best_match(
                row['processed_primary'], 
                category_descriptions, 
                vectorizer, 
                category_vectors
            )
            current_df.at[idx, 'primary_match'] = match
            current_df.at[idx, 'primary_match_score'] = score
        
        # Match secondary diagnosis
        if row['processed_secondary']:
            match, score = find_best_match(
                row['processed_secondary'], 
                category_descriptions, 
                vectorizer, 
                category_vectors
            )
            current_df.at[idx, 'secondary_match'] = match
            current_df.at[idx, 'secondary_match_score'] = score
    
    # Clean up temporary columns
    columns_to_drop = ['processed_primary', 'processed_secondary']
    current_df = current_df.drop(columns=columns_to_drop)
    
    print("✅ Matching completed!")
    
    # Print statistics
    primary_matches = len(current_df[current_df['primary_match'] != ''])
    secondary_matches = len(current_df[current_df['secondary_match'] != ''])
    
    print(f"\n📈 Matching Statistics:")
    print(f"   Total rows processed: {len(current_df)}")
    print(f"   Primary diagnosis matches: {primary_matches} ({primary_matches/len(current_df)*100:.1f}%)")
    print(f"   Secondary diagnosis matches: {secondary_matches} ({secondary_matches/len(current_df)*100:.1f}%)")
    
    # Show average match scores
    avg_primary_score = current_df[current_df['primary_match_score'] > 0]['primary_match_score'].mean()
    avg_secondary_score = current_df[current_df['secondary_match_score'] > 0]['secondary_match_score'].mean()
    
    print(f"\n🎯 Average Match Scores:")
    print(f"   Primary diagnosis: {avg_primary_score:.3f}")
    print(f"   Secondary diagnosis: {avg_secondary_score:.3f}")
    
    # Save results
    if not output_csv_path:
        output_csv_path = current_csv_path.replace('.csv', '_matched.csv')
    
    current_df.to_csv(output_csv_path, index=False)
    print(f"\n💾 Results saved to: {output_csv_path}")
    
    # Show sample results
    print(f"\n📋 Sample Results:")
    
    # Show primary diagnosis matches
    primary_sample = current_df[current_df['primary_match'] != ''].head(3)
    if not primary_sample.empty:
        print("   Primary Diagnosis Matches:")
        for idx, row in primary_sample.iterrows():
            primary_text = row[primary_col] if primary_col else 'N/A'
            print(f"     Row {idx + 1}: '{primary_text}' → '{row['primary_match']}' (Score: {row['primary_match_score']:.3f})")
    
    # Show secondary diagnosis matches
    secondary_sample = current_df[current_df['secondary_match'] != ''].head(3)
    if not secondary_sample.empty:
        print("   Secondary Diagnosis Matches:")
        for idx, row in secondary_sample.iterrows():
            secondary_text = row[secondary_col] if secondary_col else 'N/A'
            print(f"     Row {idx + 1}: '{secondary_text}' → '{row['secondary_match']}' (Score: {row['secondary_match_score']:.3f})")
    
    return current_df

# Main execution
if __name__ == "__main__":
    # File paths
    current_csv = "discharge_small_clean1.csv"
    categories_csv = "final_hcup_mappings.csv"
    output_csv = "discharge_small_clean1_matched.csv"
    
    print("🚀 Starting CSV Category Matching Process")
    print("=" * 60)
    
    # Run the matching process
    result_df = match_categories_to_diagnoses(
        current_csv_path=current_csv,
        categories_csv_path=categories_csv,
        output_csv_path=output_csv
    )
    
    if result_df is not None:
        print("\n🎉 Process completed successfully!")
        print(f"📄 Output file: {output_csv}")
        print("\nNew columns added:")
        print("  - matched_category: Best matching category for combined diagnosis")
        print("  - match_score: Cosine similarity score for combined match")
        print("  - primary_match: Best matching category for primary diagnosis")
        print("  - primary_match_score: Score for primary diagnosis match")
        print("  - secondary_match: Best matching category for secondary diagnosis")
        print("  - secondary_match_score: Score for secondary diagnosis match")
    else:
        print("\n❌ Process failed. Please check the error messages above.")
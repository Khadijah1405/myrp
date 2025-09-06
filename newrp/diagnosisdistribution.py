import pandas as pd
import numpy as np
from collections import Counter
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_diagnosis_distribution(csv_file):
    """
    Analyze diagnosis distribution in large MIMIC-IV dataset to check for overfitting risk.
    """
    print("Loading dataset...")
    df = pd.read_csv(csv_file)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Total samples: {len(df)}")
    
    # Analyze discharge diagnosis distribution
    diagnoses = df['Discharge Diagnosis'].dropna()
    print(f"Non-null diagnoses: {len(diagnoses)}")
    
    # Count exact diagnosis matches
    diagnosis_counts = Counter(diagnoses)
    unique_diagnoses = len(diagnosis_counts)
    
    print(f"\n=== EXACT DIAGNOSIS ANALYSIS ===")
    print(f"Unique diagnoses: {unique_diagnoses}")
    print(f"Average samples per diagnosis: {len(diagnoses) / unique_diagnoses:.2f}")
    
    # Show most common diagnoses
    print(f"\nTop 20 most frequent diagnoses:")
    for i, (diagnosis, count) in enumerate(diagnosis_counts.most_common(20)):
        percentage = (count / len(diagnoses)) * 100
        truncated = diagnosis[:80] + "..." if len(diagnosis) > 80 else diagnosis
        print(f"{i+1:2d}. ({count:4d} | {percentage:5.2f}%) {truncated}")
    
    # Analyze diagnosis frequency distribution
    counts = list(diagnosis_counts.values())
    print(f"\n=== FREQUENCY DISTRIBUTION ===")
    print(f"Diagnoses appearing once: {sum(1 for c in counts if c == 1)} ({sum(1 for c in counts if c == 1)/unique_diagnoses*100:.1f}%)")
    print(f"Diagnoses appearing 2-5 times: {sum(1 for c in counts if 2 <= c <= 5)} ({sum(1 for c in counts if 2 <= c <= 5)/unique_diagnoses*100:.1f}%)")
    print(f"Diagnoses appearing 6-20 times: {sum(1 for c in counts if 6 <= c <= 20)} ({sum(1 for c in counts if 6 <= c <= 20)/unique_diagnoses*100:.1f}%)")
    print(f"Diagnoses appearing >20 times: {sum(1 for c in counts if c > 20)} ({sum(1 for c in counts if c > 20)/unique_diagnoses*100:.1f}%)")
    
    # Calculate diversity metrics
    max_count = max(counts)
    min_count = min(counts)
    median_count = np.median(counts)
    
    print(f"\n=== DIVERSITY METRICS ===")
    print(f"Most frequent diagnosis appears: {max_count} times ({max_count/len(diagnoses)*100:.2f}%)")
    print(f"Least frequent diagnosis appears: {min_count} times")
    print(f"Median frequency: {median_count}")
    
    # Overfitting risk assessment
    print(f"\n=== OVERFITTING RISK ASSESSMENT ===")
    
    # Check for extremely high frequency diagnoses
    high_freq_threshold = len(diagnoses) * 0.05  # 5% of data
    high_freq_diagnoses = [d for d, c in diagnosis_counts.items() if c > high_freq_threshold]
    
    if high_freq_diagnoses:
        print(f"⚠️  HIGH RISK: {len(high_freq_diagnoses)} diagnoses appear in >5% of cases:")
        for diagnosis in high_freq_diagnoses[:5]:
            count = diagnosis_counts[diagnosis]
            pct = count/len(diagnoses)*100
            print(f"   - {count} times ({pct:.1f}%): {diagnosis[:60]}...")
    
    # Check diversity
    if unique_diagnoses < 100:
        print(f"⚠️  MEDIUM RISK: Only {unique_diagnoses} unique diagnoses for {len(diagnoses)} samples")
    elif unique_diagnoses > 1000:
        print(f"✅ LOW RISK: Good diversity with {unique_diagnoses} unique diagnoses")
    else:
        print(f"⚠️  MEDIUM RISK: Moderate diversity with {unique_diagnoses} unique diagnoses")
    
    # Check for memorization risk
    single_occurrence = sum(1 for c in counts if c == 1)
    if single_occurrence > unique_diagnoses * 0.7:
        print(f"✅ LOW MEMORIZATION RISK: {single_occurrence} diagnoses appear only once")
    else:
        print(f"⚠️  MEMORIZATION RISK: Only {single_occurrence} diagnoses appear once")
    
    return diagnosis_counts

def analyze_diagnosis_similarity(diagnoses_sample):
    """
    Analyze semantic similarity between diagnoses to detect near-duplicates.
    """
    print(f"\n=== SEMANTIC SIMILARITY ANALYSIS ===")
    
    # Take sample for analysis (computational efficiency)
    sample_size = min(1000, len(diagnoses_sample))
    sample_diagnoses = list(diagnoses_sample)[:sample_size]
    
    print(f"Analyzing similarity for {sample_size} diagnoses...")
    
    # Vectorize diagnoses
    vectorizer = TfidfVectorizer(max_features=500, stop_words='english', ngram_range=(1,2))
    try:
        diagnosis_vectors = vectorizer.fit_transform(sample_diagnoses)
        
        # Cluster similar diagnoses
        n_clusters = min(50, len(sample_diagnoses)//10)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = kmeans.fit_predict(diagnosis_vectors)
        
        # Analyze clusters
        cluster_sizes = Counter(clusters)
        print(f"Found {len(cluster_sizes)} clusters")
        print(f"Average cluster size: {np.mean(list(cluster_sizes.values())):.2f}")
        
        # Show largest clusters (potential similar diagnoses)
        print(f"\nLargest clusters (potential similar diagnoses):")
        for cluster_id, size in cluster_sizes.most_common(5):
            if size > 3:  # Only show clusters with multiple diagnoses
                cluster_diagnoses = [sample_diagnoses[i] for i, c in enumerate(clusters) if c == cluster_id]
                print(f"\nCluster {cluster_id} ({size} diagnoses):")
                for diag in cluster_diagnoses[:3]:  # Show first 3
                    print(f"  - {diag[:80]}...")
                    
    except Exception as e:
        print(f"Similarity analysis failed: {e}")

def recommend_strategies(diagnosis_counts):
    """
    Recommend strategies based on diagnosis distribution analysis.
    """
    print(f"\n=== RECOMMENDATIONS ===")
    
    counts = list(diagnosis_counts.values())
    unique_diagnoses = len(diagnosis_counts)
    total_samples = sum(counts)
    
    # Strategy recommendations
    print(f"📊 DATASET CHARACTERISTICS:")
    print(f"   - {total_samples:,} total samples")
    print(f"   - {unique_diagnoses:,} unique diagnoses")
    print(f"   - Average {total_samples/unique_diagnoses:.1f} samples per diagnosis")
    
    if unique_diagnoses > 10000:
        print(f"\n🎯 RECOMMENDED APPROACH: Multi-Class Classification with Grouping")
        print(f"   1. Group similar diagnoses into broader categories")
        print(f"   2. Use hierarchical classification (primary -> specific)")
        print(f"   3. Consider diagnosis code mapping (ICD-10)")
        
    elif unique_diagnoses > 1000:
        print(f"\n🎯 RECOMMENDED APPROACH: Direct Multi-Class Classification")
        print(f"   1. Filter out diagnoses with <5 samples")
        print(f"   2. Use class weighting for imbalanced classes")
        print(f"   3. Consider focal loss for rare classes")
        
    else:
        print(f"\n🎯 RECOMMENDED APPROACH: Standard Multi-Class Classification")
        print(f"   1. Direct fine-tuning should work well")
        print(f"   2. Use stratified splitting")
        
    # Data split recommendations
    print(f"\n📈 DATA SPLITTING STRATEGY:")
    if total_samples > 100000:
        print(f"   - Train: 70% ({int(total_samples*0.7):,} samples)")
        print(f"   - Validation: 15% ({int(total_samples*0.15):,} samples)")
        print(f"   - Test: 15% ({int(total_samples*0.15):,} samples)")
    else:
        print(f"   - Train: 80% ({int(total_samples*0.8):,} samples)")
        print(f"   - Validation: 10% ({int(total_samples*0.1):,} samples)")
        print(f"   - Test: 10% ({int(total_samples*0.1):,} samples)")
    
    print(f"\n🚀 FINE-TUNING RECOMMENDATIONS:")
    print(f"   - Start with smaller model (7B parameters)")
    print(f"   - Use LoRA fine-tuning (more stable)")
    print(f"   - Learning rate: 1e-5 to 5e-5")
    print(f"   - Batch size: 4-8 per GPU")
    print(f"   - Monitor validation loss carefully")

# Usage
if __name__ == "__main__":
    # Update this path to your full dataset
    csv_file = "fulldatasetphysical.csv"
    
    try:
        # Main analysis
        diagnosis_counts = analyze_diagnosis_distribution(csv_file)
        
        # Similarity analysis on sample
        sample_diagnoses = list(diagnosis_counts.keys())[:1000]
        analyze_diagnosis_similarity(sample_diagnoses)
        
        # Recommendations
        recommend_strategies(diagnosis_counts)
        
    except FileNotFoundError:
        print(f"File not found: {csv_file}")
        print("Please update the csv_file path to your actual dataset location")
    except Exception as e:
        print(f"Analysis failed: {e}")
        print("Please check your data format and file path")
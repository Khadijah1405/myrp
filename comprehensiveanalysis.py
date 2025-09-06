import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

def analyze_category_distribution(csv_file_path):
    """
    Comprehensive analysis of HCUP category distribution for ML project planning.
    """
    # Read the data
    df = pd.read_csv(csv_file_path)
    hcup_column = df['hcup_primary_category']
    
    # Basic statistics
    total_samples = len(df)
    unique_categories = len(hcup_column.unique())
    
    print("="*70)
    print("HCUP CATEGORY DISTRIBUTION ANALYSIS")
    print("="*70)
    print(f"Total samples: {total_samples:,}")
    print(f"Unique categories: {unique_categories}")
    print(f"Average samples per category: {total_samples/unique_categories:.1f}")
    
    # Get value counts
    category_counts = hcup_column.value_counts()
    
    # Distribution analysis
    print(f"\nDISTRIBUTION STATISTICS:")
    print(f"Most frequent category: {category_counts.iloc[0]:,} samples ({category_counts.iloc[0]/total_samples*100:.1f}%)")
    print(f"Median category size: {category_counts.median():.0f} samples")
    print(f"Categories with <10 samples: {sum(category_counts < 10)}")
    print(f"Categories with <50 samples: {sum(category_counts < 50)}")
    print(f"Categories with <100 samples: {sum(category_counts < 100)}")
    print(f"Categories with <500 samples: {sum(category_counts < 500)}")
    
    return df, category_counts

def pareto_analysis(category_counts, total_samples):
    """
    Perform Pareto analysis to find optimal category cutoffs.
    """
    print(f"\n{'='*70}")
    print("PARETO ANALYSIS - CUMULATIVE COVERAGE")
    print("="*70)
    
    cumulative_counts = category_counts.cumsum()
    cumulative_percentages = (cumulative_counts / total_samples) * 100
    
    # Key thresholds
    thresholds = [50, 100, 200, 300, 500]
    
    for threshold in thresholds:
        if threshold <= len(category_counts):
            coverage = cumulative_percentages.iloc[threshold-1]
            print(f"Top {threshold:3d} categories cover: {coverage:5.1f}% of all samples")
    
    # Find categories needed for different coverage levels
    coverage_targets = [70, 80, 90, 95]
    for target in coverage_targets:
        categories_needed = sum(cumulative_percentages < target) + 1
        if categories_needed <= len(category_counts):
            actual_coverage = cumulative_percentages.iloc[categories_needed-1]
            print(f"Need {categories_needed:3d} categories for {target}% coverage (actual: {actual_coverage:.1f}%)")

def suggest_frequency_based_groupings(category_counts, total_samples):
    """
    Suggest different frequency-based grouping strategies.
    """
    print(f"\n{'='*70}")
    print("FREQUENCY-BASED GROUPING SUGGESTIONS")
    print("="*70)
    
    # Different minimum frequency thresholds
    thresholds = [100, 200, 500, 1000, 2000]
    
    for min_freq in thresholds:
        kept_categories = category_counts[category_counts >= min_freq]
        remaining_samples = kept_categories.sum()
        coverage = (remaining_samples / total_samples) * 100
        
        print(f"\nMinimum {min_freq:4d} samples per category:")
        print(f"  - Keep {len(kept_categories):3d} categories")
        print(f"  - Cover {remaining_samples:6,} samples ({coverage:5.1f}%)")
        print(f"  - Remaining {category_counts[category_counts < min_freq].sum():6,} samples ({100-coverage:5.1f}%) → 'Other' category")

def analyze_category_patterns(category_counts):
    """
    Analyze patterns in category names to suggest semantic groupings.
    """
    print(f"\n{'='*70}")
    print("CATEGORY NAME PATTERN ANALYSIS")
    print("="*70)
    
    categories = category_counts.index.tolist()
    
    # Look for common patterns/keywords
    patterns = {
        'cardiovascular': ['heart', 'cardiac', 'cardio', 'vascular', 'coronary', 'artery', 'hypertension'],
        'respiratory': ['lung', 'respiratory', 'pneumonia', 'asthma', 'copd', 'bronch'],
        'gastrointestinal': ['gastro', 'intestinal', 'stomach', 'colon', 'liver', 'hepat'],
        'musculoskeletal': ['bone', 'joint', 'muscle', 'orthop', 'fracture', 'arthritis'],
        'neurological': ['neuro', 'brain', 'nerve', 'seizure', 'stroke', 'cerebral'],
        'infectious': ['infection', 'sepsis', 'bacterial', 'viral', 'pneumonia'],
        'endocrine': ['diabetes', 'thyroid', 'hormone', 'endocrine', 'metabolic'],
        'cancer': ['cancer', 'tumor', 'neoplasm', 'malignant', 'carcinoma'],
        'mental_health': ['mental', 'psychiatric', 'depression', 'anxiety', 'psycho'],
        'injury': ['injury', 'trauma', 'accident', 'wound', 'burn', 'poisoning']
    }
    
    pattern_matches = {pattern: [] for pattern in patterns}
    
    for category in categories:
        category_lower = category.lower()
        for pattern_name, keywords in patterns.items():
            if any(keyword in category_lower for keyword in keywords):
                pattern_matches[pattern_name].append(category)
    
    print("Potential semantic groupings:")
    total_grouped = 0
    for pattern_name, matched_categories in pattern_matches.items():
        if matched_categories:
            category_samples = sum(category_counts[cat] for cat in matched_categories)
            total_grouped += len(matched_categories)
            print(f"\n{pattern_name.upper().replace('_', ' ')} ({len(matched_categories)} categories, {category_samples:,} samples):")
            # Show top 5 categories in each group
            top_categories = sorted(matched_categories, key=lambda x: category_counts[x], reverse=True)[:5]
            for cat in top_categories:
                print(f"  - {cat}: {category_counts[cat]:,}")
            if len(matched_categories) > 5:
                print(f"  ... and {len(matched_categories)-5} more")
    
    print(f"\nTotal categories that could be semantically grouped: {total_grouped}")
    print(f"Ungrouped categories: {len(categories) - total_grouped}")

def create_visualizations(category_counts, total_samples):
    """
    Create visualizations for category distribution.
    """
    print(f"\n{'='*70}")
    print("CREATING VISUALIZATIONS...")
    print("="*70)
    
    # Create figure with subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Top 20 categories bar plot
    top_20 = category_counts.head(20)
    ax1.bar(range(len(top_20)), top_20.values)
    ax1.set_title('Top 20 Most Frequent Categories')
    ax1.set_xlabel('Category Rank')
    ax1.set_ylabel('Number of Samples')
    ax1.tick_params(axis='x', rotation=45)
    
    # 2. Distribution histogram
    ax2.hist(category_counts.values, bins=50, alpha=0.7, edgecolor='black')
    ax2.set_title('Distribution of Category Frequencies')
    ax2.set_xlabel('Number of Samples per Category')
    ax2.set_ylabel('Number of Categories')
    ax2.set_yscale('log')
    
    # 3. Cumulative coverage
    cumulative_percentages = (category_counts.cumsum() / total_samples) * 100
    ax3.plot(range(1, min(501, len(cumulative_percentages)+1)), 
             cumulative_percentages.iloc[:500], linewidth=2)
    ax3.set_title('Cumulative Sample Coverage')
    ax3.set_xlabel('Number of Top Categories')
    ax3.set_ylabel('Cumulative Coverage (%)')
    ax3.grid(True, alpha=0.3)
    ax3.axhline(y=80, color='red', linestyle='--', alpha=0.7, label='80% coverage')
    ax3.axhline(y=90, color='orange', linestyle='--', alpha=0.7, label='90% coverage')
    ax3.legend()
    
    # 4. Category size distribution (log scale)
    ax4.scatter(range(len(category_counts)), category_counts.values, alpha=0.6, s=10)
    ax4.set_title('Category Sizes (Log Scale)')
    ax4.set_xlabel('Category Rank')
    ax4.set_ylabel('Number of Samples (Log Scale)')
    ax4.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig('hcup_category_analysis.png', dpi=300, bbox_inches='tight')
    print("Visualizations saved as 'hcup_category_analysis.png'")
    
def generate_recommendations(category_counts, total_samples):
    """
    Generate specific recommendations based on analysis.
    """
    print(f"\n{'='*70}")
    print("RECOMMENDATIONS FOR YOUR ML PROJECT")
    print("="*70)
    
    # Calculate key metrics
    top_50_coverage = (category_counts.head(50).sum() / total_samples) * 100
    top_100_coverage = (category_counts.head(100).sum() / total_samples) * 100
    top_200_coverage = (category_counts.head(200).sum() / total_samples) * 100
    
    min_500_categories = len(category_counts[category_counts >= 500])
    min_500_coverage = (category_counts[category_counts >= 500].sum() / total_samples) * 100
    
    print(f"🎯 STRATEGY 1: TOP-N APPROACH")
    print(f"   Start with top 50 categories ({top_50_coverage:.1f}% coverage)")
    print(f"   Expand to top 100 categories ({top_100_coverage:.1f}% coverage)")
    print(f"   Full system with top 200 categories ({top_200_coverage:.1f}% coverage)")
    
    print(f"\n🎯 STRATEGY 2: MINIMUM FREQUENCY APPROACH")
    print(f"   Use categories with ≥500 samples: {min_500_categories} categories ({min_500_coverage:.1f}% coverage)")
    print(f"   Create 'Rare Conditions' category for remaining cases")
    
    print(f"\n🎯 STRATEGY 3: HIERARCHICAL APPROACH")
    print(f"   Phase 1: Train on 10-15 major medical categories")
    print(f"   Phase 2: Train specialized models for each major category")
    print(f"   This reduces complexity while maintaining granularity")
    
    print(f"\n🎯 RECOMMENDED STARTING APPROACH:")
    print(f"   1. Begin with top 100 most frequent categories")
    print(f"   2. Group remaining cases as 'Other/Rare'")
    print(f"   3. Use Top-3 and Top-5 accuracy metrics")
    print(f"   4. Implement hierarchical evaluation (partial credit)")
    print(f"   5. Consider multi-label classification for complex cases")

def main():
    """
    Main analysis function.
    """
    csv_file = "textfinal_hcup_categories_FIXED.csv"
    
    try:
        # Perform comprehensive analysis
        df, category_counts = analyze_category_distribution(csv_file)
        total_samples = len(df)
        
        pareto_analysis(category_counts, total_samples)
        suggest_frequency_based_groupings(category_counts, total_samples)
        analyze_category_patterns(category_counts)
        create_visualizations(category_counts, total_samples)
        generate_recommendations(category_counts, total_samples)
        
        # Save detailed results
        results_df = pd.DataFrame({
            'category': category_counts.index,
            'count': category_counts.values,
            'percentage': (category_counts.values / total_samples) * 100,
            'cumulative_count': category_counts.cumsum().values,
            'cumulative_percentage': (category_counts.cumsum().values / total_samples) * 100
        })
        
        results_df.to_csv('hcup_category_analysis_detailed.csv', index=False)
        print(f"\n📊 Detailed analysis saved to 'hcup_category_analysis_detailed.csv'")
        
        return results_df
        
    except Exception as e:
        print(f"Error: {e}")
        return None

if __name__ == "__main__":
    results = main()
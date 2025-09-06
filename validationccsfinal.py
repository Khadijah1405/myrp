#!/usr/bin/env python3
"""
CCS Mapping Validation Script
Validates your ICD-to-CCS mappings for clinical accuracy
"""

import pandas as pd
from collections import Counter
import re

def validate_ccs_mappings(csv_file):
    """Comprehensive validation of CCS mappings"""
    
    print("🔍 CCS MAPPING VALIDATION REPORT")
    print("=" * 60)
    
    # Load data
    df = pd.read_csv(csv_file)
    
    # 1. Basic Statistics
    total = len(df)
    mapped = len(df[df['ccs_code'] != 'UNMAPPED'])
    mapping_rate = mapped / total * 100
    
    print(f"📊 BASIC STATISTICS:")
    print(f"   Total records: {total:,}")
    print(f"   Successfully mapped: {mapped:,} ({mapping_rate:.1f}%)")
    print(f"   Unique CCS categories: {df['ccs_code'].nunique()}")
    
    # 2. Top CCS Categories Analysis
    print(f"\n🏆 TOP 10 CCS CATEGORIES:")
    top_ccs = df[df['ccs_code'] != 'UNMAPPED']['ccs_code'].value_counts().head(10)
    for i, (ccs, count) in enumerate(top_ccs.items()):
        desc = df[df['ccs_code'] == ccs]['ccs_description'].iloc[0]
        system = df[df['ccs_code'] == ccs]['body_system'].iloc[0]
        pct = count / total * 100
        print(f"   {i+1:2d}. CCS {ccs:>3s}: {count:>5,} ({pct:4.1f}%) - {desc[:40]}... [{system}]")
    
    # 3. Body System Distribution
    print(f"\n🏥 BODY SYSTEM DISTRIBUTION:")
    body_systems = df[df['ccs_code'] != 'UNMAPPED']['body_system'].value_counts()
    for system, count in body_systems.head(10).items():
        pct = count / mapped * 100
        print(f"   {system:15s}: {count:>6,} ({pct:5.1f}%)")
    
    # 4. Clinical Logic Checks
    print(f"\n🩺 CLINICAL LOGIC VALIDATION:")
    
    # Heart conditions should be circulatory
    heart_codes = df[df['icd_code'].str.contains(r'^(4[0-4]|I[0-5])', na=False, regex=True)]
    heart_circulatory = heart_codes[heart_codes['body_system'] == 'Circulatory']
    heart_accuracy = len(heart_circulatory) / len(heart_codes) * 100 if len(heart_codes) > 0 else 0
    print(f"   ✓ Heart conditions → Circulatory: {heart_accuracy:.1f}% ({len(heart_circulatory)}/{len(heart_codes)})")
    
    # Diabetes should be endocrine
    diabetes_codes = df[df['icd_code'].str.contains(r'^(250|E1[0-1])', na=False, regex=True)]
    diabetes_endocrine = diabetes_codes[diabetes_codes['body_system'] == 'Endocrine']
    diabetes_accuracy = len(diabetes_endocrine) / len(diabetes_codes) * 100 if len(diabetes_codes) > 0 else 0
    print(f"   ✓ Diabetes → Endocrine: {diabetes_accuracy:.1f}% ({len(diabetes_endocrine)}/{len(diabetes_codes)})")
    
    # Respiratory conditions (fixed regex)
    resp_codes = df[df['icd_code'].str.contains(r'^(4[6-9]|5[0-2]|J[0-9])', na=False, regex=True)]
    resp_respiratory = resp_codes[resp_codes['body_system'] == 'Respiratory']
    resp_accuracy = len(resp_respiratory) / len(resp_codes) * 100 if len(resp_codes) > 0 else 0
    print(f"   ✓ Respiratory conditions → Respiratory: {resp_accuracy:.1f}% ({len(resp_respiratory)}/{len(resp_codes)})")
    
    # 5. Flag Potential Issues
    print(f"\n⚠️  POTENTIAL ISSUES TO REVIEW:")
    
    # Check for very rare conditions with high frequency
    rare_but_frequent = []
    for ccs, count in top_ccs.items():
        if count > total * 0.05:  # >5% of all records
            desc = df[df['ccs_code'] == ccs]['ccs_description'].iloc[0]
            if any(word in desc.lower() for word in ['rare', 'unspecified', 'other']):
                rare_but_frequent.append((ccs, desc, count))
    
    if rare_but_frequent:
        print(f"   • High-frequency 'unspecified' categories:")
        for ccs, desc, count in rare_but_frequent:
            pct = count / total * 100
            print(f"     CCS {ccs}: {desc} ({count:,} records, {pct:.1f}%)")
    else:
        print(f"   ✓ No suspicious high-frequency rare conditions")
    
    # 6. Sample Random Mappings for Manual Review
    print(f"\n🔍 RANDOM SAMPLE FOR MANUAL REVIEW (20 mappings):")
    sample_df = df[df['ccs_code'] != 'UNMAPPED'].sample(n=min(20, len(df)), random_state=42)
    for i, row in sample_df.iterrows():
        print(f"   {row['icd_code']:>8s} → CCS {row['ccs_code']:>3s}: {row['ccs_description'][:50]}...")

    # 7. Consistency Checks
    print(f"\n🔄 CONSISTENCY CHECKS:")
    
    # Check ICD-9 vs ICD-10 for similar conditions
    icd9_pattern = df[df['icd_code'].str.match(r'^\d{3,5}', na=False)]
    icd10_pattern = df[df['icd_code'].str.match(r'^[A-Z]\d{2,4}', na=False)]
    
    print(f"   • ICD-9 codes: {len(icd9_pattern):,}")
    print(f"   • ICD-10 codes: {len(icd10_pattern):,}")
    print(f"   • Other patterns: {total - len(icd9_pattern) - len(icd10_pattern):,}")
    
    # 8. Expected vs Actual Distributions
    print(f"\n📈 DISTRIBUTION ANALYSIS:")
    print(f"   Expected hospital admission patterns vs Your results:")
    
    # Define expected ranges for major categories
    expected_patterns = {
        'Circulatory': (15, 25),
        'Respiratory': (10, 15),
        'Genitourinary': (8, 12),
        'Infectious': (8, 12),
        'Digestive': (6, 10),
        'Endocrine': (5, 10)
    }
    
    for system, (min_exp, max_exp) in expected_patterns.items():
        if system in body_systems.index:
            actual_pct = body_systems[system] / mapped * 100
            status = "✓" if min_exp <= actual_pct <= max_exp else "⚠"
            print(f"   {status} {system:15s}: {actual_pct:5.1f}% (expected: {min_exp}-{max_exp}%)")
    
    # 9. Validation Recommendations
    print(f"\n📋 VALIDATION RECOMMENDATIONS:")
    
    if mapping_rate >= 95:
        print(f"   ✅ Excellent mapping rate ({mapping_rate:.1f}%)")
    elif mapping_rate >= 90:
        print(f"   ✅ Good mapping rate ({mapping_rate:.1f}%)")
    else:
        print(f"   ⚠️  Low mapping rate ({mapping_rate:.1f}%) - consider adding more mappings")
    
    # Check for clinical logic
    if heart_accuracy >= 90 and diabetes_accuracy >= 90 and resp_accuracy >= 90:
        print(f"   ✅ Clinical logic checks passed")
    else:
        print(f"   ⚠️  Some clinical logic issues detected - review mappings")
    
    # Final assessment
    print(f"\n🎯 OVERALL ASSESSMENT:")
    issues = 0
    
    if mapping_rate < 90:
        issues += 1
    if heart_accuracy < 80 or diabetes_accuracy < 80 or resp_accuracy < 80:
        issues += 1
    if rare_but_frequent:
        issues += 1
    
    if issues == 0:
        print(f"   🎉 EXCELLENT - Mappings appear clinically valid!")
        print(f"   ✅ Ready for machine learning model training")
    elif issues == 1:
        print(f"   ✅ GOOD - Minor issues but overall solid")
        print(f"   ✅ Suitable for research with documentation")
    else:
        print(f"   ⚠️  NEEDS REVIEW - Multiple issues detected")
        print(f"   📝 Consider clinical expert review before proceeding")
    
    return df

def compare_with_literature(df):
    """Compare results with published MIMIC studies"""
    
    print(f"\n📚 LITERATURE COMPARISON:")
    print(f"Expected top CCS categories from MIMIC-III studies:")
    
    # Based on published MIMIC studies using CCS codes
    literature_top = [
        ("98", "Essential hypertension"),
        ("158", "Acute kidney failure"), 
        ("108", "Congestive heart failure"),
        ("2", "Septicemia"),
        ("122", "Pneumonia"),
        ("50", "Diabetes mellitus"),
        ("106", "Cardiac dysrhythmias"),
        ("55", "Fluid and electrolyte disorders")
    ]
    
    your_top = df[df['ccs_code'] != 'UNMAPPED']['ccs_code'].value_counts().head(8)
    
    matches = 0
    for ccs, desc in literature_top:
        if ccs in your_top.index:
            matches += 1
            rank = list(your_top.index).index(ccs) + 1
            print(f"   ✅ CCS {ccs} ({desc}) - Rank #{rank} in your data")
        else:
            print(f"   ❌ CCS {ccs} ({desc}) - Not in your top 8")
    
    print(f"\n   📊 Literature match rate: {matches}/8 ({matches/8*100:.1f}%)")
    
    if matches >= 6:
        print(f"   🎉 Excellent match with published studies!")
    elif matches >= 4:
        print(f"   ✅ Good match with literature")
    else:
        print(f"   ⚠️  Poor match - review methodology")

def generate_validation_report(input_file, output_file=None):
    """Generate comprehensive validation report"""
    
    if output_file is None:
        output_file = input_file.replace('.csv', '_validation_report.txt')
    
    # Redirect print output to file
    import sys
    from io import StringIO
    
    old_stdout = sys.stdout
    sys.stdout = captured_output = StringIO()
    
    try:
        # Run validation
        df = validate_ccs_mappings(input_file)
        compare_with_literature(df)
        
        # Get the output
        report_content = captured_output.getvalue()
        
        # Write to file
        with open(output_file, 'w') as f:
            f.write(report_content)
        
        # Also print to console
        sys.stdout = old_stdout
        print(report_content)
        print(f"\n📄 Validation report saved to: {output_file}")
        
    finally:
        sys.stdout = old_stdout
    
    return df

# Example usage
if __name__ == "__main__":
    # Validate your mappings
    csv_file = "text_seperated_with_icd_with_ccs_final1.csv"
    
    print("🏥 Starting CCS Mapping Validation...")
    df = validate_ccs_mappings(csv_file)
    compare_with_literature(df)
    
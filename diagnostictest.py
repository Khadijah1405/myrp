#!/usr/bin/env python3
"""
Diagnostic script to analyze code mismatch between targets and taxonomy
"""

import pandas as pd
import json
from collections import Counter

def analyze_code_mismatch():
    print("DIAGNOSTIC: Analyzing Code Mismatch")
    print("=" * 50)
    
    # Load taxonomy codes
    print("Loading taxonomy codes...")
    taxonomy_df = pd.read_csv("final_hcup_mappings.csv")
    taxonomy_codes = set()
    for _, row in taxonomy_df.iterrows():
        code = str(row.get('icd_code', '')).strip()
        if code:
            taxonomy_codes.add(code)
    
    print(f"Taxonomy contains {len(taxonomy_codes)} codes")
    
    # Load target codes from dataset
    print("Loading target codes...")
    with open("simple_qaicd.jsonl", "r") as f:
        qa_items = [json.loads(line) for line in f]
    
    target_codes = set()
    for item in qa_items:
        targets = item.get("valid_targets", [])
        for target in targets:
            target_codes.add(str(target).strip())
    
    print(f"Dataset contains {len(target_codes)} unique target codes")
    
    # Find intersection
    matching_codes = target_codes.intersection(taxonomy_codes)
    missing_codes = target_codes - taxonomy_codes
    
    print(f"Matching codes: {len(matching_codes)} ({len(matching_codes)/len(target_codes)*100:.1f}%)")
    print(f"Missing codes: {len(missing_codes)} ({len(missing_codes)/len(target_codes)*100:.1f}%)")
    
    # Sample analysis
    print("\nSample target codes:")
    sample_targets = list(target_codes)[:10]
    for code in sample_targets:
        in_taxonomy = code in taxonomy_codes
        print(f"  {code} - {'✓' if in_taxonomy else '✗'}")
    
    print("\nSample taxonomy codes:")
    sample_taxonomy = list(taxonomy_codes)[:10]
    for code in sample_taxonomy:
        print(f"  {code}")
    
    print("\nSample missing codes:")
    sample_missing = list(missing_codes)[:10]
    for code in sample_missing:
        print(f"  {code}")
    
    # Analyze code formats
    print("\nCode format analysis:")
    
    def analyze_format(codes, name):
        formats = {
            'numeric': 0,
            'alphanumeric': 0,
            'with_dots': 0,
            'starts_with_letter': 0,
            'length_3_5': 0,
            'length_6_plus': 0
        }
        
        for code in list(codes)[:100]:  # Sample 100 codes
            if code.replace('.', '').isdigit():
                formats['numeric'] += 1
            else:
                formats['alphanumeric'] += 1
            
            if '.' in code:
                formats['with_dots'] += 1
            
            if code and code[0].isalpha():
                formats['starts_with_letter'] += 1
            
            if len(code) <= 5:
                formats['length_3_5'] += 1
            else:
                formats['length_6_plus'] += 1
        
        print(f"\n{name} format:")
        for fmt, count in formats.items():
            print(f"  {fmt}: {count}")
    
    analyze_format(target_codes, "Target codes")
    analyze_format(taxonomy_codes, "Taxonomy codes")
    
    return len(matching_codes) / len(target_codes) if target_codes else 0

if __name__ == "__main__":
    overlap_ratio = analyze_code_mismatch()
    print(f"\nOverall code overlap: {overlap_ratio*100:.1f}%")
    
    if overlap_ratio < 0.1:
        print("\n🚨 CRITICAL ISSUE: Less than 10% code overlap!")
        print("Possible solutions:")
        print("1. Use a different taxonomy file that matches your target codes")
        print("2. Use a crosswalk mapping between ICD versions")
        print("3. Switch to a different target column that matches your taxonomy")
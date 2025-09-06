#!/usr/bin/env python3
"""
Hybrid Prediction Strategies: Getting Both CCS Categories AND Specific Details
Best approaches to maintain clinical utility while leveraging CCS structure
"""

import pandas as pd
import numpy as np
from collections import defaultdict
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def analyze_ccs_to_specific_mapping(df_path="text_seperated_with_icd_small_with_ccs_final.csv"):
    """
    Analyze the relationship between CCS categories and specific ICD codes/titles
    """
    
    print("🔍 ANALYZING CCS-to-Specific MAPPING STRUCTURE")
    print("="*55)
    
    try:
        df = pd.read_csv(df_path)
        print(f"✅ Loaded dataset: {len(df)} records")
    except:
        print("📋 Using theoretical analysis...")
        return create_theoretical_mapping()
    
    # Analyze CCS to ICD/Long Title relationships
    ccs_to_specifics = defaultdict(lambda: {'icd_codes': set(), 'long_titles': set(), 'count': 0})
    
    for idx, row in df.iterrows():
        if pd.notna(row.get('ccs_code')) and row['ccs_code'] != 'UNMAPPED':
            ccs = row['ccs_code']
            ccs_to_specifics[ccs]['count'] += 1
            
            if pd.notna(row.get('icd_code')):
                # Handle multiple ICD codes
                icd_codes = str(row['icd_code']).split(',')
                for icd in icd_codes:
                    ccs_to_specifics[ccs]['icd_codes'].add(icd.strip())
            
            if pd.notna(row.get('long_title')):
                ccs_to_specifics[ccs]['long_titles'].add(str(row['long_title']).strip())
    
    print(f"\n📊 CCS CATEGORY COMPLEXITY ANALYSIS:")
    
    simple_categories = 0
    moderate_categories = 0  
    complex_categories = 0
    
    for ccs, details in ccs_to_specifics.items():
        num_icd = len(details['icd_codes'])
        num_titles = len(details['long_titles'])
        
        if num_icd <= 3 and num_titles <= 3:
            simple_categories += 1
        elif num_icd <= 10 and num_titles <= 10:
            moderate_categories += 1
        else:
            complex_categories += 1
    
    total_categories = len(ccs_to_specifics)
    
    print(f"   Simple (≤3 variations): {simple_categories}/{total_categories} ({simple_categories/total_categories*100:.1f}%)")
    print(f"   Moderate (4-10 variations): {moderate_categories}/{total_categories} ({moderate_categories/total_categories*100:.1f}%)")
    print(f"   Complex (>10 variations): {complex_categories}/{total_categories} ({complex_categories/total_categories*100:.1f}%)")
    
    # Show examples
    print(f"\n📋 EXAMPLES OF CCS-TO-SPECIFIC MAPPINGS:")
    
    sample_categories = list(ccs_to_specifics.items())[:5]
    for ccs, details in sample_categories:
        print(f"\n   CCS {ccs} ({details['count']} samples):")
        print(f"     ICD codes: {list(details['icd_codes'])[:3]}...")
        print(f"     Long titles: {list(details['long_titles'])[:2]}...")
    
    return ccs_to_specifics

def strategy_1_hierarchical_prediction():
    """
    Strategy 1: Hierarchical Prediction - CCS First, Then Specific
    """
    
    print(f"\n" + "="*70)
    print("🎯 STRATEGY 1: HIERARCHICAL PREDICTION (RECOMMENDED)")
    print("="*70)
    
    strategy_description = """
🔄 TWO-STEP PREDICTION PROCESS:

Step 1: Predict CCS Category (High Accuracy)
- Input: Clinical text
- Output: CCS category (e.g., "142 - Appendicitis and other appendiceal conditions") 
- Expected Accuracy: 75-85%
- Purpose: Narrow down the diagnostic category

Step 2: Predict Specific Within Category (Moderate Accuracy)
- Input: Clinical text + Predicted CCS category
- Output: Specific ICD code + Long title
- Expected Accuracy: 60-70% (but within correct category)
- Purpose: Get clinical precision

EXAMPLE:
Input: "Severe right lower abdominal pain, McBurney point tenderness..."

Step 1 Output: "CCS 142 - Appendicitis and other appendiceal conditions"
Step 2 Output: "ICD 5409 - Acute appendicitis without mention of peritonitis"

ADVANTAGES:
✅ High overall accuracy (Step 1 guides Step 2)
✅ Fallback to category if specific fails
✅ Clinically interpretable at both levels
✅ Can train two separate models or one multi-task model
    """
    
    print(strategy_description)
    
    # Implementation example
    implementation_code = '''
def hierarchical_prediction(clinical_text):
    # Step 1: Predict CCS category
    ccs_prediction = ccs_model.predict(clinical_text)
    # Result: "142 - Appendicitis and other appendiceal conditions"
    
    # Step 2: Predict specific within category
    enhanced_input = clinical_text + f"\\nPredicted Category: {ccs_prediction}"
    specific_prediction = specific_model.predict(enhanced_input)
    # Result: "5409 - Acute appendicitis without mention of peritonitis"
    
    return {
        'category': ccs_prediction,
        'specific': specific_prediction,
        'confidence': calculate_confidence(ccs_prediction, specific_prediction)
    }
    '''
    
    print(f"\n💻 IMPLEMENTATION APPROACH:")
    print(implementation_code)
    
    return "hierarchical"

def strategy_2_multi_target_training():
    """
    Strategy 2: Multi-Target Training - Predict All Simultaneously
    """
    
    print(f"\n" + "="*70)
    print("🎯 STRATEGY 2: MULTI-TARGET TRAINING")
    print("="*70)
    
    strategy_description = """
🎯 SINGLE MODEL, MULTIPLE OUTPUTS:

Training Approach:
- Input: Clinical text
- Output: Structured response with ALL information
- Format: "CCS: 142 | ICD: 5409 | Title: Acute appendicitis without mention of peritonitis"

EXAMPLE OUTPUT FORMAT:
"Based on the clinical presentation, the diagnosis is:
Primary Category: Appendicitis and other appendiceal conditions (CCS 142)
Specific Code: ICD 5409
Full Description: Acute appendicitis without mention of peritonitis
Body System: Digestive
Confidence: High (85%)"

ADVANTAGES:
✅ Single model to maintain
✅ Consistent predictions across all levels
✅ Rich, comprehensive output
✅ Can extract specific parts as needed

CHALLENGES:
⚠️ Harder to train (multiple objectives)
⚠️ May sacrifice some accuracy for comprehensiveness
⚠️ More complex evaluation
    """
    
    print(strategy_description)
    
    # Training format example
    training_example = '''
TRAINING FORMAT:
Input: "What is the diagnosis? Clinical text: [patient information]"

Target Output: 
"Primary Diagnosis Analysis:
- Category: Appendicitis and other appendiceal conditions (CCS 142)
- Specific Code: ICD 5409  
- Description: Acute appendicitis without mention of peritonitis
- Body System: Digestive
- Urgency: Immediate surgical consultation required"
    '''
    
    print(f"\n📚 TRAINING FORMAT:")
    print(training_example)
    
    return "multi_target"

def strategy_3_ccs_with_lookup():
    """
    Strategy 3: CCS Prediction + Post-Processing Lookup
    """
    
    print(f"\n" + "="*70)
    print("🎯 STRATEGY 3: CCS + LOOKUP TABLE (PRAGMATIC)")
    print("="*70)
    
    strategy_description = """
🔍 HYBRID ML + RULE-BASED APPROACH:

Step 1: Train Model on CCS Categories Only
- Focus: High accuracy on 49 CCS categories
- Expected: 80-90% accuracy (easier task)
- Advantage: Reliable, well-trained model

Step 2: Use Lookup Table for Specifics  
- Create mapping: CCS category → Most common ICD codes/titles
- Select most frequent ICD within each CCS category
- Add clinical rules for edge cases

EXAMPLE LOOKUP TABLE:
CCS 142 (Appendicitis) → Most common:
- ICD 5409 (60% of cases): "Acute appendicitis without mention of peritonitis"
- ICD K3580 (25% of cases): "Unspecified acute appendicitis"  
- ICD 5401 (15% of cases): "Acute appendicitis with peritoneal abscess"

PREDICTION PROCESS:
1. Model predicts: "CCS 142 - Appendicitis"
2. Lookup returns: "Most likely ICD 5409 - Acute appendicitis without mention of peritonitis"
3. Add confidence based on clinical features

ADVANTAGES:
✅ Very high CCS accuracy (simpler task)
✅ Guaranteed valid ICD codes (from your data)
✅ Easy to update lookup rules
✅ Explainable predictions
✅ Fast inference

LIMITATIONS:
⚠️ May miss rare specific variants
⚠️ Less "intelligent" than end-to-end learning
    """
    
    print(strategy_description)
    
    # Implementation example
    implementation_code = '''
def ccs_with_lookup(clinical_text):
    # Step 1: Predict CCS category (high accuracy)
    ccs_pred = ccs_model.predict(clinical_text)  # e.g., "142"
    
    # Step 2: Lookup most common specifics
    lookup_table = {
        "142": [
            ("5409", "Acute appendicitis without mention of peritonitis", 0.6),
            ("K3580", "Unspecified acute appendicitis", 0.25),
            ("5401", "Acute appendicitis with peritoneal abscess", 0.15)
        ]
    }
    
    # Step 3: Select based on clinical features or use most common
    specifics = lookup_table.get(ccs_pred, [("UNKNOWN", "Unknown specific", 0.0)])
    most_likely = specifics[0]  # Or add logic to select based on symptoms
    
    return {
        'ccs': ccs_pred,
        'icd': most_likely[0], 
        'title': most_likely[1],
        'confidence': most_likely[2]
    }
    '''
    
    print(f"\n💻 IMPLEMENTATION:")
    print(implementation_code)
    
    return "ccs_lookup"

def strategy_comparison_and_recommendation():
    """
    Compare all strategies and provide recommendation
    """
    
    print(f"\n" + "="*80)
    print("📊 STRATEGY COMPARISON & RECOMMENDATION")  
    print("="*80)
    
    comparison = {
        'Strategy': ['Hierarchical', 'Multi-Target', 'CCS + Lookup'],
        'CCS Accuracy': ['75-85%', '70-80%', '80-90%'],
        'Specific Accuracy': ['60-70%', '60-75%', '70-80% (for common cases)'],
        'Training Complexity': ['Medium (2 models)', 'High (complex targets)', 'Low (1 simple model)'],
        'Clinical Utility': ['High', 'Very High', 'High'],
        'Research Novelty': ['High', 'Very High', 'Medium'],
        'Implementation Speed': ['Medium', 'Slow', 'Fast'],
        'Reliability': ['High', 'Medium', 'Very High']
    }
    
    df_comparison = pd.DataFrame(comparison)
    
    print("📋 DETAILED COMPARISON:")
    for idx, row in df_comparison.iterrows():
        print(f"\n{row['Strategy']}:")
        for col in df_comparison.columns[1:]:
            print(f"   {col}: {row[col]}")
    
    print(f"\n🏆 FINAL RECOMMENDATION:")
    
    recommendation = """
🎯 RECOMMENDED APPROACH: START WITH STRATEGY 3, EVOLVE TO STRATEGY 1

PHASE 1 (Month 1): CCS + Lookup
- Train high-accuracy CCS model (80-90% success)
- Create lookup tables from your data
- Get working system quickly
- Validate clinical utility

PHASE 2 (Month 2): Add Hierarchical Prediction  
- Train specific prediction model for complex cases
- Use hierarchical approach for edge cases
- Combine both approaches

PHASE 3 (Month 3): Optimize and Extend
- Fine-tune based on clinical feedback
- Add confidence scoring
- Implement prompt engineering

EXPECTED RESULTS:
✅ CCS Category: 85%+ accuracy
✅ Specific ICD: 75%+ accuracy (much better than pure text generation)
✅ Clinical Utility: High (both general and specific information)
✅ Research Impact: Novel CCS transformation approach
    """
    
    print(recommendation)

def create_implementation_example():
    """
    Show actual implementation code for the recommended approach
    """
    
    print(f"\n" + "="*80)
    print("💻 IMPLEMENTATION EXAMPLE - RECOMMENDED APPROACH")
    print("="*80)
    
    implementation_code = '''
class HybridMedicalDiagnosisSystem:
    """
    Hybrid system: CCS prediction + specific lookup/hierarchical
    """
    
    def __init__(self):
        self.ccs_model = load_ccs_model()  # High-accuracy CCS classifier
        self.lookup_table = self.create_lookup_table()  # From your data
        self.specific_model = None  # Optional hierarchical model
    
    def create_lookup_table(self):
        """Create CCS -> ICD/Title lookup from your dataset"""
        # Analyze your 263K records to find most common ICD per CCS
        lookup = {}
        # CCS 142: Appendicitis
        lookup["142"] = [
            ("5409", "Acute appendicitis without mention of peritonitis", 0.65),
            ("K3580", "Unspecified acute appendicitis", 0.25), 
            ("5401", "Acute appendicitis with peritoneal abscess", 0.10)
        ]
        # Add all your 49 CCS categories...
        return lookup
    
    def predict_diagnosis(self, clinical_text):
        """Main prediction function"""
        
        # Step 1: Predict CCS category (high accuracy)
        ccs_prediction = self.ccs_model.predict(clinical_text)
        ccs_code = extract_ccs_code(ccs_prediction)  # e.g., "142"
        
        # Step 2: Get specific details
        if ccs_code in self.lookup_table:
            # Use lookup for common cases
            specifics = self.lookup_table[ccs_code]
            most_likely = specifics[0]  # Most common ICD for this CCS
            
            result = {
                'category': ccs_prediction,
                'icd_code': most_likely[0],
                'long_title': most_likely[1], 
                'confidence': most_likely[2],
                'method': 'lookup'
            }
        else:
            # Fallback to hierarchical model or general response
            result = {
                'category': ccs_prediction,
                'icd_code': 'UNKNOWN',
                'long_title': 'Specific diagnosis requires further evaluation',
                'confidence': 0.5,
                'method': 'fallback'
            }
        
        return result
    
    def format_clinical_output(self, result):
        """Format for clinical use"""
        return f"""
DIAGNOSIS PREDICTION:

Primary Category: {result['category']}
Specific Code: {result['icd_code']}
Clinical Description: {result['long_title']}
Confidence: {result['confidence']*100:.0f}%

Clinical Action: [Based on category, suggest next steps]
        """

# Usage Example:
system = HybridMedicalDiagnosisSystem()

result = system.predict_diagnosis(clinical_input)
print(system.format_clinical_output(result))

# Expected Output:
# DIAGNOSIS PREDICTION:
# Primary Category: Appendicitis and other appendiceal conditions (CCS 142)  
# Specific Code: 5409
# Clinical Description: Acute appendicitis without mention of peritonitis
# Confidence: 85%
    '''
    
    print("📝 COMPLETE IMPLEMENTATION:")
    print(implementation_code)

if __name__ == "__main__":
    # Run complete analysis
    ccs_mapping = analyze_ccs_to_specific_mapping()
    strategy_1_hierarchical_prediction()
    strategy_2_multi_target_training() 
    strategy_3_ccs_with_lookup()
    strategy_comparison_and_recommendation()
    create_implementation_example()
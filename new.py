import pandas as pd

# Input and output files
input_file = 'textfinal_hcup_categories_FIXED.csv'
output_file = 'textfinal_hcup_categories_FIXEDsmall.csv'

# Read the CSV
df = pd.read_csv(input_file)

# Randomly sample 2000 rows (without replacement, shuffle)
df_sample = df.sample(n=20000, random_state=42)  # random_state for reproducibility

# Save to new CSV
df_sample.to_csv(output_file, index=False)

print(f"Sampled 20000 rows saved to {output_file}")
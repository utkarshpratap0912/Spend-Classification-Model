import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the dataset
file_path = r"C:\Users\UTKARSH\Desktop\Work\Project\SENSECLOUD\Transaction Classification\transaction_classification_2\data\processed\cleaned_transactions_2.csv"
df = pd.read_csv(file_path)

# Ensure no missing values in SUPPLIER_INDUSTRY
df["SUPPLIER_INDUSTRY"] = df["SUPPLIER_INDUSTRY"].fillna("UNKNOWN")

# Identify vendor industries with only one occurrence
industry_counts = df["SUPPLIER_INDUSTRY"].value_counts()
unique_industries = industry_counts[industry_counts == 1].index

# Extract rows with unique vendor industries (assign directly to training set)
unique_industry_df = df[df["SUPPLIER_INDUSTRY"].isin(unique_industries)]
df_remaining = df[~df["SUPPLIER_INDUSTRY"].isin(unique_industries)]  # Remaining data for stratification

# Define required split sizes
train_size = 25000
val_size = 5000
test_size = 5000

# Calculate the remaining records needed for the training set
remaining_train_size = train_size - len(unique_industry_df)

# Ensure no NaN values remain
df_remaining = df_remaining.dropna(subset=["SUPPLIER_INDUSTRY"])

# Stratified sampling for train set
train_df, temp_df = train_test_split(df_remaining, train_size=remaining_train_size, 
                                     stratify=df_remaining["SUPPLIER_INDUSTRY"], random_state=42)

# Identify vendor industries in temp_df with only one sample
temp_industry_counts = temp_df["SUPPLIER_INDUSTRY"].value_counts()
single_instance_industries = temp_industry_counts[temp_industry_counts == 1].index

# Move these single-instance industries directly into validation set
single_instance_df = temp_df[temp_df["SUPPLIER_INDUSTRY"].isin(single_instance_industries)]
temp_df = temp_df[~temp_df["SUPPLIER_INDUSTRY"].isin(single_instance_industries)]  # Remaining for stratified split

# Remaining size after moving unique samples
remaining_val_size = val_size - len(single_instance_df)

# Ensure that we only take the needed number of validation samples
val_df, temp_df = train_test_split(temp_df, train_size=remaining_val_size, 
                                   stratify=temp_df["SUPPLIER_INDUSTRY"], random_state=42)

# Add the single-instance rows to validation set
val_df = pd.concat([val_df, single_instance_df])

# Ensure the remaining records are exactly what we need for test set
test_df = temp_df.sample(n=test_size, random_state=42)  # Random sample instead of incorrect stratification

# Combine unique industry records with the stratified training set
train_df = pd.concat([train_df, unique_industry_df])

# Final sanity checks
assert len(train_df) == train_size, f"Training set size mismatch: {len(train_df)} instead of {train_size}"
assert len(val_df) == val_size, f"Validation set size mismatch: {len(val_df)} instead of {val_size}"
assert len(test_df) == test_size, f"Test set size mismatch: {len(test_df)} instead of {test_size}"

# Create the output directory if it doesn't exist
output_dir = r"C:\Users\UTKARSH\Desktop\Work\Project\SENSECLOUD\Transaction Classification\transaction_classification_2\data\split"
os.makedirs(output_dir, exist_ok=True)

# Save the split datasets
train_df.to_csv(os.path.join(output_dir, "train_2.csv"), index=False)
val_df.to_csv(os.path.join(output_dir, "val_2.csv"), index=False)
test_df.to_csv(os.path.join(output_dir, "test_2.csv"), index=False)

print("✅ Data splitting successful!")
print(f"Train set: {len(train_df)}, Validation set: {len(val_df)}, Test set: {len(test_df)}")
print(f"📂 Files saved to: {output_dir}")

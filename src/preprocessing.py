import pandas as pd
import numpy as np
import re
from datetime import datetime, timedelta

# Load Data
file_path = r"C:\Users\UTKARSH\Desktop\Work\Project\SENSECLOUD\Transaction Classification\transaction_classification_2\data\SenseCloud-Spend-Analysis.xlsx"
df = pd.read_excel(file_path, sheet_name="Results")

print(f"🔹 Initial transaction count: {len(df)}")

# Function to clean text fields
def clean_text(text):
    """Removes special characters and converts text to lowercase."""
    if isinstance(text, str):
        text = text.lower().strip()  
        text = re.sub(r"[^a-zA-Z0-9\s]", "", text)  
    return text

# Apply cleaning
df["SUPPLIER_PRODUCT"] = df["SUPPLIER_PRODUCT"].apply(clean_text)
df["DESCRIPTION"] = df["DESCRIPTION"].apply(clean_text)
df["INVOICE_AMOUNT"] = df["INVOICE_AMOUNT"].apply(clean_text)
df["SUPPLIER_INDUSTRY"] = df["SUPPLIER_INDUSTRY"].apply(clean_text)
df["VENDOR_GROUP_NAME"] = df["VENDOR_GROUP_NAME"].apply(clean_text)

# Capitalize all column names
df.columns = [col.upper() for col in df.columns]

# Updated Schema
schema = {
    "VENDOR_ID": "str",
    "VENDOR_NAME": "str",
    "SUPPLIER_INDUSTRY": "str",
    "SUPPLIER_PRODUCT": "str",
    "INVOICE_DATE": "datetime64",
    "INVOICE_ID": "str",
    "INVOICE_AMOUNT": "float",
    "CURRENCY": "str",
    "PAYMENT_DATE": "datetime64",
    "DESCRIPTION": "str",
}

# Convert columns to correct data types
for col, dtype in schema.items():
    if col in df.columns:
        df[col] = df[col].astype(dtype, errors="ignore")

# Handling Missing Values

# Impute missing INVOICE_AMOUNT using mean for each (VENDOR_NAME, DESCRIPTION) pair
df["INVOICE_AMOUNT"] = df.groupby(["VENDOR_NAME", "DESCRIPTION"])["INVOICE_AMOUNT"].transform(lambda x: x.fillna(x.mean()))

# Generate unique INVOICE_ID if missing
df["INVOICE_ID"] = df.apply(lambda x: x["INVOICE_ID"] if pd.notnull(x["INVOICE_ID"]) else f"INV_{x['VENDOR_NAME']}_{np.random.randint(10000, 99999)}", axis=1)

# Compute missing INVOICE_DATE based on PAYMENT_DATE (if available)
def compute_invoice_date(row):
    """Compute missing INVOICE_DATE using PAYMENT_DATE - assumed standard payment term (30 days)."""
    if pd.notnull(row["INVOICE_DATE"]):
        return row["INVOICE_DATE"]
    elif pd.notnull(row["PAYMENT_DATE"]):
        return row["PAYMENT_DATE"] - timedelta(days=30)  # Assuming standard 30-day payment term
    else:
        return datetime(2024, np.random.randint(1, 12), np.random.randint(1, 28))  # Assign random date if missing

df["INVOICE_DATE"] = df.apply(compute_invoice_date, axis=1)

# Check for Missing Columns
missing_columns = [col for col in schema.keys() if col not in df.columns]
if missing_columns:
    print(f"⚠️ Warning: Missing columns in the dataset: {missing_columns}")

print(f"✅ Number of rows after preprocessing: {len(df)}")

# Save the processed dataset
output_path = r"C:\Users\UTKARSH\Desktop\Work\Project\SENSECLOUD\Transaction Classification\transaction_classification_2\data\processed\cleaned_transactions_2.csv"
df.to_csv(output_path, index=False)

print("🎯 Data Preprocessing Completed: Sanitized, Normalized & Missing Values Handled!")

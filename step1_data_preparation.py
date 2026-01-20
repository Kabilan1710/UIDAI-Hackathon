import pandas as pd

# -----------------------------
# Load raw Aadhaar dataset
# -----------------------------
df = pd.read_csv("api_data_aadhar_enrolment_0_500000.csv")

# -----------------------------
# Convert date (Indian format)
# -----------------------------
df['date'] = pd.to_datetime(df['date'], dayfirst=True)

# -----------------------------
# Extract year
# -----------------------------
df['year'] = df['date'].dt.year

# -----------------------------
# Create total enrolment column
# -----------------------------
df['total_enrolment'] = (
    df['age_0_5'] +
    df['age_5_17'] +
    df['age_18_greater']
)

# -----------------------------
# Basic validation checks
# -----------------------------
print("Dataset shape:", df.shape)
print("\nColumn types:\n", df.dtypes)
print("\nSample rows:\n", df.head())

# -----------------------------
# Save cleaned dataset
# -----------------------------
df.to_csv("aadhaar_cleaned.csv", index=False)
print("\nSaved aadhaar_cleaned.csv")

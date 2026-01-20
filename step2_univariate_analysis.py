import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load cleaned dataset
# -----------------------------
df = pd.read_csv("aadhaar_cleaned.csv")

# -----------------------------
# UNIVARIATE 1: Year-wise enrolment
# -----------------------------
yearly = df.groupby('year', as_index=False)['total_enrolment'].sum()

plt.figure(figsize=(8,5))
plt.plot(yearly['year'], yearly['total_enrolment'], marker='o')
plt.title("Year-wise Aadhaar Enrolment")
plt.xlabel("Year")
plt.ylabel("Total Enrolment")
plt.grid(True)
plt.tight_layout()
plt.savefig("year_wise_enrolment.png", dpi=300)
plt.close()

# -----------------------------
# UNIVARIATE 2: State-wise enrolment
# -----------------------------
statewise = (
    df.groupby('state', as_index=False)['total_enrolment']
      .sum()
      .sort_values('total_enrolment', ascending=False)
)

plt.figure(figsize=(10,6))
plt.bar(statewise['state'], statewise['total_enrolment'])
plt.xticks(rotation=90)
plt.title("State-wise Aadhaar Enrolment")
plt.xlabel("State")
plt.ylabel("Total Enrolment")
plt.tight_layout()
plt.savefig("state_wise_enrolment.png", dpi=300)
plt.close()

print("Saved year_wise_enrolment.png and state_wise_enrolment.png")

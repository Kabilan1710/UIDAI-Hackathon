import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load cleaned dataset
# -----------------------------
df = pd.read_csv("aadhaar_cleaned.csv")

# -----------------------------
# BIVARIATE 1: Age Group vs Year
# -----------------------------
age_year = (
    df.groupby('year', as_index=False)
      [['age_0_5', 'age_5_17', 'age_18_greater']]
      .sum()
)

plt.figure(figsize=(9,5))
plt.plot(age_year['year'], age_year['age_0_5'], label='Age 0–5')
plt.plot(age_year['year'], age_year['age_5_17'], label='Age 5–17')
plt.plot(age_year['year'], age_year['age_18_greater'], label='Age 18+')
plt.title("Age-group-wise Aadhaar Enrolment Trends")
plt.xlabel("Year")
plt.ylabel("Enrolment Count")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("age_group_trend.png", dpi=300)
plt.close()

# -----------------------------
# BIVARIATE 2: State vs Year (Top 5 States)
# -----------------------------
top_states = (
    df.groupby('state')['total_enrolment']
      .sum()
      .sort_values(ascending=False)
      .head(5)
      .index
)

state_year = (
    df[df['state'].isin(top_states)]
    .groupby(['state', 'year'], as_index=False)['total_enrolment']
    .sum()
)

plt.figure(figsize=(9,5))
for state in top_states:
    temp = state_year[state_year['state'] == state]
    plt.plot(temp['year'], temp['total_enrolment'], marker='o', label=state)

plt.title("Year-wise Enrolment Comparison (Top 5 States)")
plt.xlabel("Year")
plt.ylabel("Total Enrolment")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("state_year_comparison.png", dpi=300)
plt.close()

print("Saved age_group_trend.png and state_year_comparison.png")

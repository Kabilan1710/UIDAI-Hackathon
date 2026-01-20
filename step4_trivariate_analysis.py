import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load cleaned dataset
# -----------------------------
df = pd.read_csv("aadhaar_cleaned.csv")

# -----------------------------
# TRIVARIATE 1: State × Year × Enrolment (Heatmap)
# -----------------------------
state_year = (
    df.groupby(['state', 'year'], as_index=False)['total_enrolment']
      .sum()
)

pivot_table = state_year.pivot(
    index='state',
    columns='year',
    values='total_enrolment'
)

plt.figure(figsize=(10,8))
plt.imshow(pivot_table.fillna(0), aspect='auto')
plt.colorbar(label='Total Enrolment')

plt.yticks(range(len(pivot_table.index)), pivot_table.index)
plt.xticks(range(len(pivot_table.columns)), pivot_table.columns)

plt.title("State vs Year Aadhaar Enrolment Heatmap")
plt.xlabel("Year")
plt.ylabel("State")

plt.tight_layout()
plt.savefig("state_year_heatmap.png", dpi=300)
plt.close()

# -----------------------------
# TRIVARIATE 2: Multi-year trends (Top 5 States)
# -----------------------------
top_states = (
    df.groupby('state')['total_enrolment']
      .sum()
      .sort_values(ascending=False)
      .head(5)
      .index
)

top_state_year = (
    df[df['state'].isin(top_states)]
    .groupby(['state', 'year'], as_index=False)['total_enrolment']
    .sum()
)

plt.figure(figsize=(9,5))
for state in top_states:
    temp = top_state_year[top_state_year['state'] == state]
    plt.plot(temp['year'], temp['total_enrolment'], marker='o', label=state)

plt.title("Multi-year Enrolment Trends (Top 5 States)")
plt.xlabel("Year")
plt.ylabel("Total Enrolment")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("top_states_multiyear_trend.png", dpi=300)
plt.close()

print("Saved state_year_heatmap.png and top_states_multiyear_trend.png")

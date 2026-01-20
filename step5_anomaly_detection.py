import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load cleaned dataset
# -----------------------------
df = pd.read_csv("aadhaar_cleaned.csv")
df['date'] = pd.to_datetime(df['date'])

# -----------------------------
# Aggregate enrolment by date
# -----------------------------
daily = (
    df.groupby('date', as_index=False)['total_enrolment']
      .sum()
      .sort_values('date')
)

# -----------------------------
# Z-score based anomaly detection
# -----------------------------
mean_val = daily['total_enrolment'].mean()
std_val = daily['total_enrolment'].std()

daily['z_score'] = (daily['total_enrolment'] - mean_val) / std_val
daily['is_anomaly'] = daily['z_score'].abs() > 2.5

# -----------------------------
# Print detected anomalies
# -----------------------------
anomalies = daily[daily['is_anomaly']]
print("Detected anomalies:")
print(anomalies[['date', 'total_enrolment', 'z_score']])

# -----------------------------
# Plot anomalies
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(daily['date'], daily['total_enrolment'], label='Total Enrolment')
plt.scatter(
    anomalies['date'],
    anomalies['total_enrolment'],
    color='red',
    label='Anomaly'
)
plt.title("Anomaly Detection in Aadhaar Enrolment")
plt.xlabel("Date")
plt.ylabel("Total Enrolment")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("enrolment_anomaly.png", dpi=300)
plt.close()

print("Saved enrolment_anomaly.png")

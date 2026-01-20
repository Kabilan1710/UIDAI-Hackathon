import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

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

# Set date as index
ts = daily.set_index('date')['total_enrolment']

# -----------------------------
# ARIMA Forecasting
# -----------------------------
model = ARIMA(ts, order=(1, 1, 1))
model_fit = model.fit()

# Forecast next 10 time periods
forecast = model_fit.forecast(steps=10)

# -----------------------------
# Plot forecast
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(ts, label='Historical Enrolment')
plt.plot(forecast, label='Forecast', linestyle='--')
plt.title("Aadhaar Enrolment Forecast (Predictive Indicator)")
plt.xlabel("Date")
plt.ylabel("Total Enrolment")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("enrolment_forecast.png", dpi=300)
plt.close()

# -----------------------------
# Save forecast for dashboard
# -----------------------------
forecast_df = forecast.reset_index()
forecast_df.columns = ['date', 'forecast_enrolment']
forecast_df.to_csv("aadhaar_forecast.csv", index=False)

print("Saved enrolment_forecast.png and aadhaar_forecast.csv")

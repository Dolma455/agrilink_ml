from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from datetime import datetime
import uvicorn
import webbrowser
import time

app = FastAPI()

# Allow CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load and Preprocess Data (loaded once on startup)
try:
    df = pd.read_csv('kalimati_prices.csv', low_memory=False)  
except FileNotFoundError:
    raise FileNotFoundError("Error: CSV file not found. Check the file path and name.")

df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df = df.dropna(subset=['Date', 'Average'])

def get_predictions(commodity_name: str):
    tomatoes = df[df['Commodity'] == commodity_name]
    if tomatoes.empty:
        raise HTTPException(status_code=404, detail=f"No data for {commodity_name}. Available commodities: {df['Commodity'].unique()}")

    tomatoes['Average'] = pd.to_numeric(tomatoes['Average'], errors='coerce')
    monthly = tomatoes.groupby(pd.Grouper(key='Date', freq='M'))['Average'].mean().reset_index()
    monthly.set_index('Date', inplace=True)
    data = monthly['Average']

    if len(data) < 12:
        raise HTTPException(status_code=400, detail=f"Only {len(data)} months of data. Need at least 12.")

    try:
        model = ARIMA(data, order=(5, 1, 0))
        model_fit = model.fit()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fitting ARIMA model: {e}")

    forecast_steps = 6
    forecast = model_fit.forecast(steps=forecast_steps)
    future_dates = pd.date_range(start=datetime(2025, 8, 1), periods=forecast_steps, freq='M')  
    predictions = pd.DataFrame({
        'period': [d.strftime('%b %Y') for d in future_dates],
        'predicted': forecast.values,
        'type': ['future'] * forecast_steps
    })

    return predictions.to_dict(orient='records')

@app.get("/predict/{commodity}")
async def predict_get(commodity: str):
    """Fetch predictions for a specific commodity using GET request."""
    safe_commodity_name = commodity.replace("_", " ")  # Convert underscores back to spaces
    return get_predictions(safe_commodity_name)

@app.get("/")
async def root():
    return {"message": "Prediction API is running. Use /predict/{commodity} or /predict with POST."}

if __name__ == "__main__":
    # Run the server
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
    time.sleep(2) 
    webbrowser.open("http://localhost:8000/docs")
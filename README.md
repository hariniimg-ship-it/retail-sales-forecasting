# Retail Sales Forecasting Using Transformer-Based Time Series

## What changed
- Backend is now **FastAPI + Uvicorn**.
- Forecast model is a **PyTorch Transformer encoder**.
- The bundled model was retrained on the 1,000-row dataset using a 21-day history window.
- Feature engineering includes lag 1/7/14, rolling mean/std, price, promotion, weekday/month cyclical features.
- Held-out metrics from the bundled model: **MAE 4.65, RMSE 7.83, MAPE 9.23%, correlation 0.825**.
- The chart uses genuine held-out predictions; it does **not** copy actual sales into the prediction line.
- Chat assistant has a context-aware fallback and can become a Gemini-powered open-ended assistant when `GEMINI_API_KEY` is set.

## Run in VS Code
1. Open this folder in VS Code.
2. Create/activate a Python 3.11 virtual environment.
3. Install: `pip install -r requirements.txt`
4. Run: `python app.py`
5. Open: http://127.0.0.1:5000

## Gemini chatbot (optional)
Set an environment variable before starting the server:
- PowerShell: `$env:GEMINI_API_KEY="YOUR_KEY"`
- Command Prompt: `set GEMINI_API_KEY=YOUR_KEY`
Without a key, the app still works with a local context-aware assistant.

## Dataset
`model/retail_sales_1000.csv` contains 1,000 records and columns: date, store_id, item_id, sales, price, promo, weekday, month.

## Important for your presentation
Do not claim that the predicted line is identical to actual sales. The correct claim is: the improved Transformer follows the main trend more closely, with real held-out evaluation metrics. Sudden spikes can still be missed.

"""Retail Sales Forecast Studio — FastAPI backend.

Updated version:
- keeps the existing Transformer backtest/forecast logic
- friendly dashboard metrics
- what-if scenario endpoint
- business-friendly PDF report with robust FPDF layout
- context-aware chat assistant with Gemini fallback
"""

import io
import json
import math
import os
import pickle
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request
from fpdf import FPDF

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model"
CSV_PATH = MODEL_DIR / "retail_sales_1000.csv"
MODEL_PATH = MODEL_DIR / "retail_sales_transformer.pt"
PREP_PATH = MODEL_DIR / "preprocess.pkl"


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=128):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class RetailTransformer(nn.Module):
    def __init__(
        self,
        input_dim=14,
        d_model=32,
        nhead=4,
        num_layers=1,
        ff_dim=64,
        dropout=0.05,
    ):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model,
            nhead,
            ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        encoded = self.encoder(self.pos(self.proj(x)))
        return self.head(self.norm(encoded[:, -1]))


if not PREP_PATH.exists() or not MODEL_PATH.exists() or not CSV_PATH.exists():
    raise FileNotFoundError(
        "Model files are missing. Keep your existing model folder beside app.py "
        "with retail_sales_1000.csv, retail_sales_transformer.pt and preprocess.pkl."
    )

with open(PREP_PATH, "rb") as f:
    prep = pickle.load(f)

model_payload = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
model = RetailTransformer(
    input_dim=model_payload["input_dim"],
    d_model=model_payload["d_model"],
    nhead=model_payload["nhead"],
    num_layers=model_payload["num_layers"],
    ff_dim=model_payload["ff_dim"],
    dropout=model_payload["dropout"],
)
model.load_state_dict(model_payload["state_dict"])
model.eval()

scaler = prep["feature_scaler"]
target_scaler = prep["target_scaler"]
FEATURES = prep["features"]
SEQ_LEN = prep["sequence_length"]

app = FastAPI(title="Retail Sales Forecast API", version="3.1")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


def enrich(raw):
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    store_map = {str(v): i for i, v in enumerate(prep["store_values"])}
    item_map = {str(v): i for i, v in enumerate(prep["item_values"])}

    df["store_id"] = (
        df["store_id"].astype(str).map(store_map).fillna(0).astype(float)
    )
    df["item_id"] = (
        df["item_id"].astype(str).map(item_map).fillna(0).astype(float)
    )

    df["weekday"] = df["date"].dt.weekday
    df["month"] = df["date"].dt.month

    df["weekday_sin"] = np.sin(2 * np.pi * df["weekday"] / 7)
    df["weekday_cos"] = np.cos(2 * np.pi * df["weekday"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    median_price = float(df["price"].median()) if len(df) else 1.0
    if median_price == 0:
        median_price = 1.0

    df["promo_price_ratio"] = df["promo"] * (
        1 - df["price"] / median_price
    )

    df["lag1"] = df["sales"].shift(1)
    df["lag7"] = df["sales"].shift(7)
    df["lag14"] = df["sales"].shift(14)
    df["roll7"] = df["sales"].shift(1).rolling(7).mean()
    df["roll14"] = df["sales"].shift(1).rolling(14).mean()
    df["std7"] = df["sales"].shift(1).rolling(7).std()

    return df.dropna().reset_index(drop=True)


def predict_sequences(feature_df):
    X = scaler.transform(feature_df[FEATURES].values).astype("float32")
    Xs, dates, ys = [], [], []

    for t in range(SEQ_LEN, len(feature_df)):
        Xs.append(X[t - SEQ_LEN:t])
        dates.append(feature_df["date"].iloc[t])
        ys.append(feature_df["sales"].iloc[t])

    if not Xs:
        return [], [], []

    with torch.no_grad():
        raw_prediction = model(torch.tensor(np.array(Xs))).numpy()

    predictions = target_scaler.inverse_transform(raw_prediction).ravel()
    return np.array(ys), predictions, dates


class ActiveDataset:
    def __init__(self, name, raw):
        self.name = name
        self.raw = raw.copy()
        self.features = enrich(self.raw)

    def backtest(self):
        y, p, dates = predict_sequences(self.features)

        if len(y) < 2:
            raise ValueError("Not enough data to evaluate the model.")

        split = max(1, int(len(y) * 0.8))
        yt = y[split:]
        pt = p[split:]
        dt = dates[split:]

        rmse = float(np.sqrt(np.mean((yt - pt) ** 2)))
        mae = float(np.mean(np.abs(yt - pt)))
        mape = float(
            np.mean(
                np.abs((yt - pt) / np.where(yt == 0, 1, yt))
            ) * 100
        )

        corr = (
            float(np.corrcoef(yt, pt)[0, 1])
            if len(yt) > 1
            else 0.0
        )

        accuracy = max(0.0, min(100.0, 100.0 - mape))
        recent_30d_avg = float(self.raw["sales"].tail(30).mean())

        return {
            "dates": [d.strftime("%Y-%m-%d") for d in dt],
            "actual": [round(float(v), 2) for v in yt],
            "predicted": [round(float(v), 2) for v in pt],
            "metrics": {
                "rmse": round(rmse, 2),
                "mae": round(mae, 2),
                "mape": round(mape, 2),
                "correlation": round(corr, 3),
                "accuracy": round(accuracy, 2),
            },
            "recent_30d_avg": round(recent_30d_avg, 2),
        }

    def _forecast_from_raw(self, raw, days, promo_value=0, price_change=0.0):
        raw = raw.copy()
        raw["date"] = pd.to_datetime(raw["date"])
        raw = raw.sort_values("date").reset_index(drop=True)

        out = []
        last_price = float(raw["price"].iloc[-1])
        store = raw["store_id"].iloc[-1]
        item = raw["item_id"].iloc[-1]

        for _ in range(days):
            feat = enrich(raw)

            if len(feat) < SEQ_LEN:
                break

            X = scaler.transform(
                feat[FEATURES].tail(SEQ_LEN).values
            ).astype("float32")[None, :, :]

            with torch.no_grad():
                pred = float(
                    target_scaler.inverse_transform(
                        model(torch.tensor(X)).numpy()
                    )[0, 0]
                )

            pred = max(0.0, pred)

            next_date = (
                pd.Timestamp(raw["date"].iloc[-1])
                + pd.Timedelta(days=1)
            )

            scenario_price = last_price * (1 + price_change / 100.0)

            raw = pd.concat(
                [
                    raw,
                    pd.DataFrame(
                        [{
                            "date": next_date,
                            "store_id": store,
                            "item_id": item,
                            "sales": pred,
                            "price": scenario_price,
                            "promo": promo_value,
                        }]
                    ),
                ],
                ignore_index=True,
            )

            out.append({
                "date": next_date.strftime("%Y-%m-%d"),
                "predicted_sales": round(pred, 2),
            })

        return out

    def forecast(self, days):
        return self._forecast_from_raw(
            self.raw, days, promo_value=0, price_change=0.0
        )

    def what_if(self, days, promo_value, price_change):
        baseline = self._forecast_from_raw(
            self.raw, days, promo_value=0, price_change=0.0
        )
        scenario = self._forecast_from_raw(
            self.raw, days, promo_value=promo_value, price_change=price_change
        )

        base_total = float(sum(x["predicted_sales"] for x in baseline))
        scenario_total = float(sum(x["predicted_sales"] for x in scenario))
        change = scenario_total - base_total
        change_percent = (change / base_total) * 100 if base_total else 0.0

        return {
            "baseline": baseline,
            "scenario": scenario,
            "summary": {
                "baseline_total": round(base_total, 2),
                "scenario_total": round(scenario_total, 2),
                "change_units": round(change, 2),
                "change_percent": round(change_percent, 2),
            },
        }

    def info(self):
        return {
            "architecture": "PyTorch Transformer encoder with self-attention",
            "input_shape": f"{SEQ_LEN} timesteps x {len(FEATURES)} features",
            "output": "Next-day sales",
            "features": FEATURES,
            "sequence_length": SEQ_LEN,
            "total_params": sum(p.numel() for p in model.parameters()),
            "rows_used": len(self.features),
            "dataset_name": self.name,
        }


ACTIVE = ActiveDataset(
    "retail_sales_1000.csv (sample)",
    pd.read_csv(CSV_PATH),
)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/history")
async def history():
    r = ACTIVE.raw.copy()
    r["date"] = pd.to_datetime(r["date"])
    r = r.sort_values("date")
    return {
        "dates": r["date"].dt.strftime("%Y-%m-%d").tolist(),
        "sales": r["sales"].tolist(),
        "dataset_name": ACTIVE.name,
    }


@app.get("/api/backtest")
async def backtest():
    return ACTIVE.backtest()


@app.get("/api/forecast")
async def forecast(days: int = 14):
    clean_days = max(1, min(days, 60))
    return {"forecast": ACTIVE.forecast(clean_days)}


@app.get("/api/what-if")
async def what_if(days: int = 14, promo: int = 0, price_change: float = 0.0):
    if promo not in (0, 1, 2):
        return JSONResponse(
            {"error": "Promotion must be 0, 1 or 2."},
            status_code=400,
        )

    clean_days = max(1, min(days, 60))
    clean_price = max(-50.0, min(price_change, 50.0))

    try:
        return ACTIVE.what_if(clean_days, promo, clean_price)
    except Exception as exc:
        return JSONResponse(
            {"error": f"Scenario could not be generated: {exc}"},
            status_code=400,
        )


@app.post("/api/reset")
async def reset():
    global ACTIVE
    ACTIVE = ActiveDataset(
        "retail_sales_1000.csv (sample)",
        pd.read_csv(CSV_PATH),
    )
    return {"success": True, "name": ACTIVE.name}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    global ACTIVE

    try:
        data = await file.read()
        name = file.filename or "uploaded.csv"

        if name.lower().endswith(".csv"):
            raw = pd.read_csv(io.BytesIO(data))
        elif name.lower().endswith((".xlsx", ".xls")):
            raw = pd.read_excel(io.BytesIO(data))
        else:
            return JSONResponse(
                {"error": "Please upload a CSV or Excel file."},
                status_code=400,
            )

        required = ["date", "store_id", "item_id", "sales", "price", "promo"]
        missing = [c for c in required if c not in raw.columns]

        if missing:
            return JSONResponse(
                {"error": "Missing required columns: " + ", ".join(missing)},
                status_code=400,
            )

        new = ActiveDataset(name, raw)

        if len(new.features) < SEQ_LEN + 5:
            return JSONResponse(
                {
                    "error": (
                        "Not enough daily rows after preprocessing. "
                        "Please provide at least 40 rows."
                    )
                },
                status_code=400,
            )

        ACTIVE = new
        return {
            "success": True,
            "rows_used": len(ACTIVE.features),
            "name": ACTIVE.name,
        }

    except Exception as exc:
        return JSONResponse(
            {"error": f"Could not process file: {exc}"},
            status_code=400,
        )


@app.get("/api/model-info")
async def model_info():
    return ACTIVE.info()


# ---------------------------------------------------------------------------
# PDF REPORT
# ---------------------------------------------------------------------------

def _pdf_safe(text):
    """Convert text to a format supported by FPDF core Helvetica font."""
    text = str(text)
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u00a0": " ",
        "\u2192": "->",
        "\u00d7": "x",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u00b1": "+/-",
        "\u2026": "...",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.encode("latin-1", "replace").decode("latin-1")


def _pdf_multiline(pdf, text, line_height=5.5):
    """Safe multiline writer with an explicit usable width."""
    left = pdf.l_margin
    right = pdf.r_margin
    width = pdf.w - left - right
    pdf.set_x(left)
    pdf.multi_cell(width, line_height, _pdf_safe(text))
    pdf.set_x(left)


def _pdf_table_row(pdf, col_widths, values, line_height=5.5, fill=False):
    """Draw one wrapped table row safely.

    FPDF's Cell() is not a good choice for long text because it does not wrap.
    This helper uses MultiCell and calculates the required row height first.
    """
    safe_values = [_pdf_safe(v) for v in values]

    # Estimate the number of lines in each column using the actual string width.
    line_counts = []
    for width, value in zip(col_widths, safe_values):
        if not value:
            line_counts.append(1)
            continue

        words = value.split()
        current = ""
        lines = 1

        for word in words:
            candidate = word if not current else current + " " + word
            if pdf.get_string_width(candidate) <= width - 4:
                current = candidate
            else:
                lines += 1
                current = word

        line_counts.append(lines)

    row_height = max(line_counts) * line_height

    # New page if the complete row will not fit.
    if pdf.get_y() + row_height > pdf.h - pdf.b_margin:
        pdf.add_page()
        pdf.set_x(pdf.l_margin)

    x_start = pdf.l_margin
    y_start = pdf.get_y()

    for i, (width, value) in enumerate(zip(col_widths, safe_values)):
        x = x_start + sum(col_widths[:i])
        pdf.set_xy(x, y_start)

        if fill:
            pdf.set_fill_color(241, 242, 250)

        pdf.multi_cell(
            width,
            line_height,
            value,
            border=1,
            align="L",
            fill=fill,
        )

        # Restore the top-left position for the next cell.
        pdf.set_xy(x, y_start)

    pdf.set_xy(x_start, y_start + row_height)


def _build_pdf(days):
    """Create a readable business report with robust wrapped PDF cells."""
    bt = ACTIVE.backtest()
    fc = ACTIVE.forecast(max(1, min(days, 60)))

    accuracy = bt["metrics"]["accuracy"]
    typical_error = bt["metrics"]["mae"]
    recent_avg = bt["recent_30d_avg"]

    pdf = FPDF("P", "mm", "A4")
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    page_width = pdf.w - pdf.l_margin - pdf.r_margin

    # Header
    pdf.set_fill_color(29, 32, 68)
    pdf.set_text_color(255, 255, 255)
    pdf.rect(0, 0, pdf.w, 42, "F")

    pdf.set_xy(15, 10)
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(page_width, 9, _pdf_safe("Retail Sales Forecast Report"), ln=1)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(215, 218, 240)
    pdf.cell(
        page_width,
        7,
        _pdf_safe("A clear planning report for retail demand"),
        ln=1,
    )

    pdf.set_text_color(30, 32, 55)
    pdf.set_y(52)

    # Executive summary
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(page_width, 8, _pdf_safe("Executive summary"), ln=1)

    pdf.set_font("Helvetica", "", 10.5)
    summary = (
        f"The model's forecast accuracy on the held-out test period is "
        f"{accuracy:.2f}%. In simple terms, the prediction pattern follows "
        f"the real sales pattern reasonably closely. The typical prediction "
        f"difference is about {typical_error:.2f} units per day."
    )
    _pdf_multiline(pdf, summary, 5.8)

    pdf.ln(3)

    # KPI table - explicit widths add up exactly to the printable width.
    col_widths = [43, 42, page_width - 85]

    pdf.set_font("Helvetica", "B", 9.5)
    _pdf_table_row(
        pdf,
        col_widths,
        ["What to look at", "Result", "Meaning"],
        line_height=5.5,
        fill=True,
    )

    pdf.set_font("Helvetica", "", 9)
    rows = [
        (
            "Forecast accuracy",
            f"{accuracy:.2f}%",
            "Higher means predictions follow actual sales more closely.",
        ),
        (
            "Typical difference",
            f"{typical_error:.2f} units/day",
            "Usual size of the daily prediction error.",
        ),
        (
            "Recent demand",
            f"{recent_avg:.1f} units/day",
            "Average sales over the most recent 30 days.",
        ),
    ]

    for row in rows:
        _pdf_table_row(
            pdf,
            col_widths,
            row,
            line_height=5.2,
            fill=False,
        )

    pdf.ln(5)

    # How to read
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(page_width, 8, _pdf_safe("How to read the forecast"), ln=1)

    pdf.set_font("Helvetica", "", 10.5)
    explanation = (
        "The forecast is an estimate of future daily sales based on the "
        "sales history and the information available to the model. It is "
        "useful for planning stock, staffing and promotions, but it should "
        "not be treated as a guaranteed sales number."
    )
    _pdf_multiline(pdf, explanation, 5.8)

    pdf.ln(3)

    # Forecast table
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(
        page_width,
        8,
        _pdf_safe(f"Next {len(fc)} days"),
        ln=1,
    )

    forecast_widths = [page_width / 2, page_width / 2]

    pdf.set_font("Helvetica", "B", 9.5)
    _pdf_table_row(
        pdf,
        forecast_widths,
        ["Date", "Expected sales"],
        line_height=5.5,
        fill=True,
    )

    pdf.set_font("Helvetica", "", 9.5)

    for row in fc:
        _pdf_table_row(
            pdf,
            forecast_widths,
            [
                row["date"],
                f"{row['predicted_sales']:.1f} units",
            ],
            line_height=5.2,
            fill=False,
        )

    pdf.ln(5)

    # Practical guidance
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(page_width, 8, _pdf_safe("Practical planning notes"), ln=1)

    pdf.set_font("Helvetica", "", 10.5)
    notes = [
        "Use the forecast as a planning baseline rather than a guarantee.",
        "Keep some stock buffer when sudden demand spikes would be costly.",
        "Refresh the forecast when new sales data becomes available.",
        "Use the dashboard's What-if simulator to compare promotion and price scenarios.",
    ]

    for note in notes:
        pdf.set_x(pdf.l_margin)
        pdf.cell(4, 5.8, "-", align="L")
        pdf.set_x(pdf.l_margin + 5)
        pdf.multi_cell(
            page_width - 5,
            5.8,
            _pdf_safe(note),
        )

    pdf.ln(5)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(105, 108, 135)
    footer_text = (
        f"Dataset: {ACTIVE.name} | Forecast horizon: {len(fc)} days | "
        "Generated by Retail Sales Forecast Studio"
    )
    _pdf_multiline(pdf, footer_text, 5)

    # FPDF2 returns bytearray; bytes() works for both old/new versions.
    return bytes(pdf.output())


@app.get("/api/export-pdf")
async def export_pdf(days: int = 14):
    try:
        data = _build_pdf(max(1, min(days, 60)))
        return StreamingResponse(
            io.BytesIO(data),
            media_type="application/pdf",
            headers={
                "Content-Disposition": (
                    "attachment; filename=retail_forecast_report.pdf"
                )
            },
        )
    except Exception as exc:
        return JSONResponse(
            {"error": f"PDF could not be generated: {exc}"},
            status_code=500,
        )


# ---------------------------------------------------------------------------
# CHAT ASSISTANT
# ---------------------------------------------------------------------------

def context_summary():
    bt = ACTIVE.backtest()
    fc = ACTIVE.forecast(14)
    hist = ACTIVE.raw.copy()

    avg = float(hist["sales"].tail(30).mean())
    last = float(hist["sales"].iloc[-1])

    return {
        "dataset": ACTIVE.name,
        "last_sales": round(last, 2),
        "recent_30d_avg": round(avg, 2),
        "accuracy": bt["metrics"]["accuracy"],
        "typical_error": bt["metrics"]["mae"],
        "next_14_days": fc,
        "model": ACTIVE.info(),
    }


async def llm_reply(user_message, context):
    key = os.getenv("GEMINI_API_KEY", "").strip()

    if not key:
        return None

    prompt = f"""
You are the Retail Forecast Assistant inside a student data-science project.

Answer in simple, practical English. Keep answers concise but useful.
Use only the supplied project context for numerical claims.
Never invent sales numbers or guarantee future sales.
If the user asks about accuracy, explain it in plain language.
If the user asks about inventory, give planning guidance and mention uncertainty.
If the user asks about promotions or pricing, explain that the what-if result is a model scenario, not a guaranteed business outcome.
If the user asks about RMSE, MAE or MAPE, explain them briefly but prefer the dashboard's friendly "accuracy" and "typical difference" wording.
If the user asks what the Transformer does, explain it without excessive mathematical terminology.
If the question is unrelated to this project, politely say you are focused on the retail forecast dashboard.

PROJECT CONTEXT:
{json.dumps(context, default=str)}

USER QUESTION:
{user_message}
"""

    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}]
    }).encode()

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.0-flash:generateContent?key=" + key
    )

    try:
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(request, timeout=25) as response:
            data = json.loads(response.read().decode())

        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    except Exception:
        return None


def fallback_reply(message, ctx):
    """Useful assistant even when GEMINI_API_KEY is not configured."""
    msg = message.lower()
    accuracy = ctx["accuracy"]
    error = ctx["typical_error"]
    avg = ctx["recent_30d_avg"]
    last = ctx["last_sales"]
    fc = ctx["next_14_days"]

    if any(k in msg for k in ["accuracy", "accurate", "performance", "good is"]):
        quality = (
            "strong"
            if accuracy >= 90
            else "moderate"
            if accuracy >= 75
            else "an area that can be improved"
        )
        return (
            f"The current forecast accuracy is {accuracy:.2f}%. "
            f"That means the prediction pattern follows the held-out actual "
            f"sales data at a {quality} level. The typical difference is "
            f"about {error:.2f} units per day. Sudden spikes are usually "
            f"harder for any forecast to capture."
        )

    if any(k in msg for k in ["inventory", "stock", "restock", "safety"]):
        return (
            f"Recent demand averages about {avg:.1f} units per day, while "
            f"the latest observed sales are {last:.1f} units. For inventory "
            f"planning, use the forecast as your baseline and keep a safety "
            f"buffer for unexpected spikes or promotions."
        )

    if any(k in msg for k in ["promotion", "promo", "discount"]):
        return (
            "You can test a promotion in the What-if simulator on the "
            "Overview page. It compares the normal forecast with a scenario "
            "using the selected promotion. Treat the result as a planning "
            "estimate, not a guaranteed uplift."
        )

    if any(k in msg for k in ["price", "pricing"]):
        return (
            "Use the What-if simulator to compare a price change with the "
            "normal forecast. A lower price may change expected demand, but "
            "the best business decision should also consider profit margin, "
            "not sales volume alone."
        )

    if any(k in msg for k in ["next", "tomorrow", "future", "forecast"]):
        if not fc:
            return "There is not enough data to produce the requested forecast."
        first = fc[0]
        last_fc = fc[-1]
        return (
            f"The next forecast starts at {first['date']} with about "
            f"{first['predicted_sales']:.1f} units and ends at "
            f"{last_fc['date']} with about {last_fc['predicted_sales']:.1f} "
            f"units. Open the Forecast tab to see every day."
        )

    if any(k in msg for k in ["transformer", "attention", "model", "how does"]):
        return (
            f"This project uses a Transformer model that looks at the previous "
            f"{ctx['model']['sequence_length']} days of sales-related information. "
            "Its attention mechanism helps the model focus on useful patterns "
            "such as recent demand, weekdays, price and promotions when "
            "estimating the next day."
        )

    if any(k in msg for k in ["rmse", "mae", "mape"]):
        return (
            f"For a simple interpretation, the dashboard reports a forecast "
            f"accuracy of {accuracy:.2f}% and a typical difference of about "
            f"{error:.2f} units per day. Lower prediction error is better. "
            "The technical error measures are kept in the backend for evaluation."
        )

    return (
        f"I can help with this dashboard. Current highlights: accuracy "
        f"{accuracy:.2f}%, recent demand {avg:.1f} units/day, and latest "
        f"sales {last:.1f} units. Try asking about accuracy, inventory, "
        "promotions, pricing, the next 14 days, or the Transformer model."
    )


@app.post("/api/chat")
async def chat(payload: dict):
    msg = str(payload.get("message", "")).strip()

    if not msg:
        return {
            "reply": (
                "Ask me about forecast accuracy, inventory, promotions, "
                "pricing, future sales or the what-if simulator."
            )
        }

    ctx = context_summary()
    llm = await llm_reply(msg, ctx)

    if llm:
        return {"reply": llm, "mode": "gemini"}

    return {
        "reply": fallback_reply(msg, ctx),
        "mode": "local",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=5000)
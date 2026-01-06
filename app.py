import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, send_file
from dateutil.relativedelta import relativedelta
import os

# ---- PDF (Bill Download) ----
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
except ImportError:
    A4 = None
    canvas = None

# ---- Flask Configuration ----
app = Flask(__name__)
app.config['SECRET_KEY'] = 'energy_tracker_secure_key'

UNIT_RATE = 3.5
SOLAR_UNIT_COST = 3.5

# ---- Global Artifacts ----
MODEL = None
SCALER = None
ENCODER = None
METER_DATA = None
WEATHER_DATA = None

SCALER_FEATURES = [
    'ServiceconnId_Encoded',
    'temp', 'humidity', 'dew', 'feelslike',
    'Hour', 'DayOfWeek', 'Month'
]

# ---------------------------------------------------
# LOAD DATA & MODEL
# ---------------------------------------------------
def load_artifacts():
    global MODEL, SCALER, ENCODER, METER_DATA, WEATHER_DATA

    MODEL = joblib.load('best_consumption_model.pkl')
    SCALER = joblib.load('scaler.pkl')
    ENCODER = joblib.load('service_id_encoder.pkl')

    METER_DATA = pd.read_csv('Meter_hour_data.csv')
    METER_DATA.columns = ['index', 'ServiceconnId', 'Block_kwh', 'DATETIMES']
    METER_DATA['DATETIMES'] = pd.to_datetime(METER_DATA['DATETIMES'])
    METER_DATA['ServiceconnId'] = METER_DATA['ServiceconnId'].astype(int)

    WEATHER_DATA = pd.read_csv('weather_hourly_data.csv')
    WEATHER_DATA.columns = ['x', 'datetime', 'temp', 'humidity', 'dew', 'feelslike']
    WEATHER_DATA['datetime'] = pd.to_datetime(WEATHER_DATA['datetime'])

# ---------------------------------------------------
# UTILITY FUNCTIONS
# ---------------------------------------------------
def get_weather(dt):
    dt = dt.replace(minute=0, second=0)
    row = WEATHER_DATA[WEATHER_DATA['datetime'] == dt]
    if row.empty:
        return {'temp': 30, 'humidity': 60, 'dew': 20, 'feelslike': 32}
    r = row.iloc[0]
    return {
        'temp': r['temp'],
        'humidity': r['humidity'],
        'dew': r['dew'],
        'feelslike': r['feelslike']
    }

# ---------------------------------------------------
# FUTURE MONTH DAILY PREDICTION (GRAPH FIX)
# ---------------------------------------------------
def predict_future_month_daily(service_id, target_date):
    try:
        sid = ENCODER.transform([str(service_id)])[0]
    except:
        return [], []

    start = target_date.replace(day=1, hour=0)
    end = start + relativedelta(months=1)

    rows, dates = [], []
    current = start

    while current < end:
        w = get_weather(current)
        rows.append({
            'ServiceconnId_Encoded': sid,
            'temp': w['temp'],
            'humidity': w['humidity'],
            'dew': w['dew'],
            'feelslike': w['feelslike'],
            'Hour': current.hour,
            'DayOfWeek': current.weekday(),
            'Month': current.month
        })
        dates.append(current.date())
        current += relativedelta(hours=1)

    df = pd.DataFrame(rows)
    scaled = SCALER.transform(df[SCALER_FEATURES])
    preds = MODEL.predict(scaled).clip(min=0)

    daily_df = pd.DataFrame({'date': dates, 'kwh': preds})
    daily_sum = daily_df.groupby('date')['kwh'].sum().reset_index()

    labels = daily_sum['date'].astype(str).tolist()
    values = daily_sum['kwh'].round(2).tolist()

    return labels, values

# ---------------------------------------------------
# ROUTES
# ---------------------------------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/user_login', methods=['POST'])
def user_login():
    service_id = int(request.form['serviceId'])
    end_date = datetime.strptime(request.form['endDate'], '%Y-%m-%d')

    user_data = METER_DATA[METER_DATA['ServiceconnId'] == service_id]
    max_date = user_data['DATETIMES'].max()

    # ---------- PAST MONTH ----------
    if end_date <= max_date:
        month_data = user_data[
            (user_data['DATETIMES'].dt.year == end_date.year) &
            (user_data['DATETIMES'].dt.month == end_date.month)
        ]

        daily = month_data.groupby(
            month_data['DATETIMES'].dt.date
        )['Block_kwh'].sum().reset_index()

        chart_labels = daily['DATETIMES'].astype(str).tolist()
        chart_data = daily['Block_kwh'].round(2).tolist()

    # ---------- FUTURE MONTH ----------
    else:
        chart_labels, chart_data = predict_future_month_daily(service_id, end_date)

    total_units = round(sum(chart_data), 2)
    current_bill = round(total_units * UNIT_RATE, 2)

    predicted_units = total_units
    predicted_bill = round(predicted_units * UNIT_RATE, 2)

    solar_units = round(predicted_units * 0.4, 2)
    solar_savings = round(solar_units * SOLAR_UNIT_COST, 2)

    suggestions = [
        "Switch to LED lighting – saves up to 30% energy.",
        "Use solar rooftop to reduce grid dependency.",
        "Avoid peak-hour usage (6–10 PM).",
        "Energy efficiency reduces carbon emissions."
    ]

    schemes = [
        {"name": "Rooftop Solar Phase-II", "benefit": "40% subsidy for homes"},
        {"name": "PM-KUSUM", "benefit": "Solar support for households"},
        {"name": "State Electricity Subsidy", "benefit": "Reduced domestic tariff"}
    ]

    return render_template(
        'dashboard.html',
        service_id=service_id,
        target_month=end_date.strftime('%B %Y'),
        chart_labels=chart_labels,
        chart_data=chart_data,
        total_monthly_kwh=total_units,
        current_month_bill=current_bill,
        predicted_kwh=predicted_units,
        predicted_bill=predicted_bill,
        solar_units=solar_units,
        solar_savings=solar_savings,
        suggestions=suggestions,
        schemes=schemes
    )

# ---------------------------------------------------
# PDF BILL DOWNLOAD
# ---------------------------------------------------
@app.route('/download_bill')
def download_bill():
    if canvas is None:
        return "PDF library not installed"

    file_path = "Electricity_Bill.pdf"
    c = canvas.Canvas(file_path, pagesize=A4)
    c.setFont("Helvetica", 12)

    c.drawString(50, 800, "APSPDCL – Electricity Bill")
    c.drawString(50, 770, f"Generated on: {datetime.now().strftime('%d-%m-%Y')}")
    c.drawString(50, 730, "Thank you for using Smart Energy Tracker.")
    c.drawString(50, 700, "Reduce consumption, save money, protect nature.")

    c.save()
    return send_file(file_path, as_attachment=True)

# ---------------------------------------------------
# MAIN
# ---------------------------------------------------
if __name__ == '__main__':
    load_artifacts()
    app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)

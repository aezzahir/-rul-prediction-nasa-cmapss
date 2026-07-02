# ✈️ RUL Prediction - NASA C-MAPSS

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A machine learning system for predicting the **Remaining Useful Life (RUL)** of aircraft turbofan engines using the NASA C-MAPSS dataset, served through a REST API and an interactive dashboard.

## 🎯 Problem Statement

Predicting when an aircraft engine will fail is critical for:
- **Safety**: Prevent catastrophic in-flight failures
- **Cost Optimization**: Schedule maintenance efficiently
- **Operational Efficiency**: Minimize aircraft downtime

## 🚀 Features

- **Real-time RUL Prediction** - Input sensor readings, get instant predictions
- **Interactive Dashboard** - Explore sensor data and engine health with Streamlit
- **REST API** - FastAPI backend serving the trained model
- **Dockerized** - One-command build and run

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| RMSE | 18.5 cycles |
| R² Score | 0.78 |
| Model | XGBoost Regressor |

Evaluated on a 20% validation split (split by engine unit, not by row, to avoid leakage).

## 🛠️ Tech Stack

- **ML/Data**: XGBoost, scikit-learn, Pandas, NumPy
- **API**: FastAPI, Uvicorn
- **Frontend**: Streamlit
- **Visualization**: Matplotlib, Seaborn

## 📁 Project Structure

```
├── app.py                 # Streamlit dashboard
├── api/
│   ├── main.py            # FastAPI backend
│   ├── engine_model.json  # Trained XGBoost model
│   └── features.json      # Feature configuration
├── data/
│   └── test_FD001.txt     # NASA C-MAPSS test set (FD001)
├── Dockerfile
└── requirements.txt
```

## 🚀 Quick Start

### Local Development

```bash
# Clone the repository
git clone https://github.com/aezzahir/Engine_Remaining_Useful_Life-prediction-nasa-cmapss.git
cd Engine_Remaining_Useful_Life-prediction-nasa-cmapss

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run Streamlit app
streamlit run app.py

# Or run FastAPI backend
cd api && uvicorn main:app --reload
```

### Docker

```bash
docker build -t rul-prediction .
docker run -p 8501:8501 rul-prediction
```

## 📡 API Usage

### Health Check
```bash
curl http://localhost:8000/
```

### Predict RUL
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "data": {
      "sensor_11": 47.5,
      "sensor_4": 1400.0,
      "sensor_12": 521.0,
      "cycle": 150,
      "sensor_7": 554.0,
      "sensor_15": 8.4,
      "sensor_21": 23.3,
      "sensor_20": 39.0,
      "sensor_17": 392.0,
      "sensor_2": 642.0,
      "s_11_rolling_mean": 47.0
    }
  }'
```

### Response
```json
{
  "predicted_rul": 72.5,
  "unit_status": "Healthy"
}
```

## 📈 Dataset

The [NASA C-MAPSS dataset](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository) contains:
- **100 training engines** with run-to-failure data
- **21 sensor measurements** per operating cycle
- **3 operational settings**

### Features Used

| Feature | Description |
|---------|-------------|
| sensor_2 | LPC outlet temperature |
| sensor_4 | HPC outlet temperature |
| sensor_7 | HPT outlet temperature |
| sensor_11 | Physical fan speed |
| sensor_12 | Physical core speed |
| sensor_15 | Bleed enthalpy |
| sensor_17 | HPT coolant bleed |
| sensor_20 | HPT pressure ratio |
| sensor_21 | LPT pressure ratio |
| cycle | Operating cycle number |
| s_11_rolling_mean | 10-cycle rolling average |

## 🧪 Methodology

1. **Data Preprocessing**: Handle missing values, normalize sensor readings
2. **Feature Engineering**: Select top correlated features, create rolling statistics
3. **Model Training**: XGBoost with hyperparameter tuning
4. **Evaluation**: RMSE and R² on 20% validation set (by engine, not by row)

## 🗺️ Roadmap

- [ ] Publish training pipeline (`train.py`) and EDA notebook for full reproducibility
- [ ] Add the asymmetric NASA PHM scoring function alongside RMSE
- [ ] Extend to FD002–FD004 subsets (multiple operating conditions and fault modes)
- [ ] Deep learning baseline (LSTM) for comparison with XGBoost
- [ ] Experiment tracking with MLflow

## 📜 License

MIT License - feel free to use this project for learning and portfolio purposes.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

**AEZZAHIR** - [GitHub](https://github.com/aezzahir)

# 🌾 Crop Yield Prediction System

A Machine Learning web application that predicts agricultural 
crop yield using Indian crop production data.

## Model Performance
- R² Score: 86.7% accuracy
- MAE: ±0.74 t/ha

## Features
- Predicts yield in tonnes/hectare
- Inputs: State, Crop, Season, Year, Area, Rainfall, Fertilizer, Pesticide
- Interactive charts and confidence range
- Built with Random Forest Regressor

## How to Run
pip install -r requirements.txt
streamlit run app.py

## Tech Stack
- Python, Scikit-learn, Streamlit, Pandas, Matplotlib

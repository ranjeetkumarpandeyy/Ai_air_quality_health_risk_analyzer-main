from src.data_preprocessing import load_raw_data
from src.data_cleaning import clean_data
from src.feature_engineering import add_features
from src.model_training import train_model
from src.ai_advisory import generate_advisory

df = load_raw_data()
df = clean_data(df)
df = add_features(df)
df = df.rename(columns={"pm2.5": "pm25"})


model = train_model(df)

sample = df[["pm25","pm10","no2","so2","co","o3",
             "temperature","humidity","wind_speed","pm25_7d_avg"]].iloc[[0]]

generate_advisory(model, sample)

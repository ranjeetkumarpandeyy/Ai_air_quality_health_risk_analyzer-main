def get_risk_level(aqi):
    if aqi <= 50:
        return "Low Risk - Air quality is good"
    elif aqi <= 100:
        return "Moderate Risk - Sensitive people should be careful"
    elif aqi <= 150:
        return "Unhealthy for Sensitive Groups"
    elif aqi <= 200:
        return "Unhealthy - Limit outdoor activities"
    else:
        return "Very Unhealthy - Avoid outdoor exposure"

def generate_advisory(model, sample_data):
    predicted_aqi = model.predict(sample_data)[0]
    message = get_risk_level(predicted_aqi)

    print(f"Predicted AQI: {round(predicted_aqi, 2)}")
    print("Health Advisory:", message)

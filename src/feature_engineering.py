def add_features(df):
    df = df.sort_values(["city", "date"])

    # Rolling PM25 average
    df["pm25_7d_avg"] = df.groupby("city")["pm25"].transform(
        lambda x: x.rolling(7, min_periods=1).mean()
    )

    # Extract month
    df["month"] = df["date"].dt.month

    # Add season
    def get_season(m):
        if m in [12, 1, 2]:
            return "winter"
        elif m in [3, 4, 5]:
            return "spring"
        elif m in [6, 7, 8]:
            return "summer"
        else:
            return "autumn"

    df["season"] = df["month"].apply(get_season)

    return df

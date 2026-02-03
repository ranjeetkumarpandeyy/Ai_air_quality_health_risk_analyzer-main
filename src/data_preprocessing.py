import pandas as pd

def load_raw_data():
    train = pd.read_csv("data/raw/train_data.csv")
    test = pd.read_csv("data/raw/test_data.csv")
    cities = pd.read_csv("data/raw/cities_metadata.csv")

    # Combine train and test
    df = pd.concat([train, test], ignore_index=True)

    # Standardize column names
    df.columns = df.columns.str.lower().str.replace(" ", "_")

    # Convert date
    df["date"] = pd.to_datetime(df["date"])

    # Merge city metadata
    df = df.merge(cities, on=["city", "country"], how="left")

    return df

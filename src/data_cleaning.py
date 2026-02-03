def clean_data(df):
    # Remove duplicate rows
    df = df.drop_duplicates()

    # Fill missing numeric values with median
    num_cols = df.select_dtypes(include="number").columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    return df

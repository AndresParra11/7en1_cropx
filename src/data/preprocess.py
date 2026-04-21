import pandas as pd


def round_to_nearest_half_hour(timestamp: pd.Timestamp) -> pd.Timestamp:
    minutes = timestamp.minute

    if minutes < 15:
        return timestamp.replace(minute=0, second=0, microsecond=0)
    if minutes < 45:
        return timestamp.replace(minute=30, second=0, microsecond=0)

    timestamp = timestamp + pd.Timedelta(hours=1)
    return timestamp.replace(minute=0, second=0, microsecond=0)


def clean_7in1_dataset(
    data: pd.DataFrame,
    start_timestamp: str,
) -> pd.DataFrame:
    """
    Clean and standardize the 7-in-1 sensor dataset.

    Main actions:
    - remove columns ending in '_pred' to avoid leakage
    - remove constant location columns
    - preserve optional variables (N, P, K, pH, weather) for correlation analysis
    - replace 'fail' values with missing values
    - convert all sensor variables to numeric
    - drop rows only when core predictor variables are missing
    - round timestamps to the nearest 30 minutes
    - aggregate duplicated timestamps
    """

    data = data.copy()

    # ------------------------------------------------
    # Remove predicted columns (avoid data leakage)
    # ------------------------------------------------
    pred_columns = [col for col in data.columns if col.endswith("_pred")]
    data = data.drop(columns=pred_columns, errors="ignore")

    # ------------------------------------------------
    # Remove constant location columns
    # ------------------------------------------------
    data = data.drop(columns=["lat", "lon"], errors="ignore")

    # ------------------------------------------------
    # Core variables used for modelling
    # ------------------------------------------------
    core_columns = [
        "top_moisture_20cm",
        "top_temperature_20cm",
        "top_conductivity_20cm",
        "top_ph_20cm",
        "medium_moisture_40cm",
        "medium_temperature_40cm",
        "medium_conductivity_40cm",
        "medium_ph_40cm",
        "bottom_moisture_60cm",
        "bottom_temperature_60cm",
        "bottom_conductivity_60cm",
        "bottom_ph_60cm",
    ]

    # ------------------------------------------------
    # Convert timestamp
    # ------------------------------------------------
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp"])

    # ------------------------------------------------
    # Replace "fail" in all sensor variables
    # ------------------------------------------------
    sensor_columns = [col for col in data.columns if col != "timestamp"]
    data[sensor_columns] = data[sensor_columns].replace("fail", pd.NA)

    # ------------------------------------------------
    # Convert all sensor variables to numeric
    # ------------------------------------------------
    data[sensor_columns] = data[sensor_columns].apply(
        lambda col: pd.to_numeric(col, errors="coerce")
    )

    # ------------------------------------------------
    # Remove rows only if core variables are missing
    # ------------------------------------------------
    data = data.dropna(subset=core_columns)

    # ------------------------------------------------
    # Remove duplicates
    # ------------------------------------------------
    data = data.drop_duplicates()

    # ------------------------------------------------
    # Apply initial date filter
    # ------------------------------------------------
    data = data[data["timestamp"] > pd.to_datetime(start_timestamp)]

    # ------------------------------------------------
    # Round timestamps to nearest half hour
    # ------------------------------------------------
    data["timestamp"] = data["timestamp"].apply(round_to_nearest_half_hour)

    # ------------------------------------------------
    # Aggregate repeated timestamps
    # ------------------------------------------------
    data = (
        data.groupby("timestamp", as_index=False)
        .mean()
        .rename(columns={"timestamp": "Date"})
    )

    return data


def clean_cropx_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and standardize the CropX dataset.

    Main actions:
    - remove CropX temperature variables that are not model targets
    - remove missing values and duplicates
    - round timestamps to nearest 30 minutes
    - aggregate duplicated timestamps
    - convert ECpw from dS/m to uS/cm
    """

    data = data.copy()

    # ------------------------------------------------
    # Remove CropX temperature columns (not predicted)
    # ------------------------------------------------
    data = data.drop(
        columns=["Temperature 20", "Temperature 41"],
        errors="ignore",
    )

    # ------------------------------------------------
    # Basic cleaning
    # ------------------------------------------------
    data = data.dropna()
    data = data.drop_duplicates()

    # ------------------------------------------------
    # Convert timestamp
    # ------------------------------------------------
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data = data.dropna(subset=["Date"])

    # ------------------------------------------------
    # Round timestamps to nearest half hour
    # ------------------------------------------------
    data["Date"] = data["Date"].apply(round_to_nearest_half_hour)

    # ------------------------------------------------
    # Aggregate repeated timestamps
    # ------------------------------------------------
    data = data.groupby("Date", as_index=False).mean()

    # ------------------------------------------------
    # Convert ECpw from dS/m to uS/cm
    # ------------------------------------------------
    data["ECpw 20"] = data["ECpw 20"] * 1000
    data["ECpw 41"] = data["ECpw 41"] * 1000
    data["ECpw 66"] = data["ECpw 66"] * 1000

    return data


def merge_datasets(
    data_7in1: pd.DataFrame,
    data_cropx: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge 7-in-1 and CropX datasets using the rounded Date column.
    """

    merged = pd.merge(
        data_7in1.sort_values("Date"),
        data_cropx.sort_values("Date"),
        on="Date",
        how="inner",
        suffixes=("_7in1", "_cropx"),
        validate="one_to_one",
    )

    merged = merged.set_index("Date", drop=False)
    return merged


def remove_depth66_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove extreme outliers related to the deepest conductivity measurements.

    Specifically:
    - the row with the maximum CropX ECpw 66
    - the row with the maximum 7-in-1 bottom_conductivity_60cm

    This is done to prevent isolated anomalous spikes from disproportionately
    affecting model training and evaluation.
    """

    max_cropx = df["ECpw 66"].max()
    max_bottom = df["bottom_conductivity_60cm"].max()

    print(f"Maximum CropX ECpw 66: {max_cropx}")
    print(f"Maximum 7-in-1 bottom conductivity: {max_bottom}")

    idx_cropx = df[df["ECpw 66"] == max_cropx].index
    idx_bottom = df[df["bottom_conductivity_60cm"] == max_bottom].index

    indices_to_remove = idx_cropx.union(idx_bottom)

    print(f"Removing {len(indices_to_remove)} outlier row(s)")

    outliers = df.loc[indices_to_remove]
    outliers.to_csv("outputs/tables/depth66_removed_outliers.csv", index=False)

    df_clean = df.drop(indices_to_remove)

    return df_clean
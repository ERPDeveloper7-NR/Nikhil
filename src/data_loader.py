"""
data_loader.py
--------------
Small helpers that bring data INTO the project.

We can load data from three places:
  1. the Kaggle csv that already sits in the data folder
  2. a csv file uploaded by the user
  3. an Excel file (.xlsx) uploaded by the user
"""

import pandas as pd

from . import config


def load_default_dataset():
    """Read the Kaggle train.csv that ships with the project."""
    return pd.read_csv(config.TRAIN_FILE)


def load_uploaded_file(uploaded_file):
    """
    Read a file that a user uploaded in the Streamlit app.

    Streamlit gives us a file object, and we decide how to read it by
    looking at the file name ending.
    """
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".csv"):
        return pd.read_csv(uploaded_file)

    if file_name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)

    raise ValueError("Only .csv, .xlsx and .xls files are supported.")


def get_basic_info(df):
    """Return a few simple numbers that describe the dataset."""
    return {
        "Rows": df.shape[0],
        "Columns": df.shape[1],
        "Numeric Columns": len(df.select_dtypes(include="number").columns),
        "Text Columns": len(df.select_dtypes(exclude="number").columns),
        "Missing Values": int(df.isna().sum().sum()),
        "Duplicate Rows": int(df.duplicated().sum()),
    }


def get_missing_value_report(df):
    """
    Build a small table: column name, how many values are missing,
    and what percentage that is. Only columns with missing data are kept.
    """
    missing_count = df.isna().sum()
    missing_count = missing_count[missing_count > 0].sort_values(ascending=False)

    report = pd.DataFrame({
        "Column": missing_count.index,
        "Missing Values": missing_count.values,
        "Missing %": (missing_count.values / len(df) * 100).round(2),
    })
    return report.reset_index(drop=True)


def get_column_types(df):
    """Return a table showing the data type and unique count of every column."""
    return pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Unique Values": [df[c].nunique() for c in df.columns],
        "Missing Values": df.isna().sum().values,
    })


def check_required_columns(df, required_columns):
    """
    Check that a dataframe has every column we need.
    Returns the list of columns that are missing (empty list = all good).
    """
    return [column for column in required_columns if column not in df.columns]

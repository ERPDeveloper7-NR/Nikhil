"""
preprocessing.py
----------------
Preprocessing means: cleaning the data and converting it into the numbers
that a machine learning model can understand.

Three problems we must solve:
  1. Missing values  -> fill them (this is called imputation)
  2. Text columns    -> convert to numbers (one hot encoding)
  3. Different scales-> LotArea is in thousands, OverallQual is 1 to 10,
                        so we bring every number to a similar range (scaling)

All three steps are put inside ONE object called a "preprocessor", so that
the exact same treatment is applied to training data and to new data.
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def clean_dataset(df):
    """
    Basic cleaning of the raw Kaggle data.

    Returns the cleaned dataframe and a small log of what we did, so the
    app can show the steps on screen.
    """
    steps = []
    data = df.copy()

    rows_before = len(data)

    # 1. Remove duplicate rows
    data = data.drop_duplicates()
    steps.append(("Removed duplicate rows", rows_before - len(data)))

    # 2. Remove rows where the price itself is missing (we cannot learn from them)
    if config.TARGET in data.columns:
        rows_before = len(data)
        data = data.dropna(subset=[config.TARGET])
        steps.append(("Removed rows without a SalePrice", rows_before - len(data)))

        # 3. Remove the two famous outliers of this dataset:
        #    very large houses that were sold very cheap (partial sales).
        rows_before = len(data)
        outlier_rows = (data["GrLivArea"] > 4000) & (data[config.TARGET] < 300000)
        data = data[~outlier_rows]
        steps.append(("Removed very large but very cheap houses (outliers)",
                      rows_before - len(data)))

    return data.reset_index(drop=True), steps


def build_preprocessor():
    """
    Create the preprocessing object.

    Numeric columns  : fill missing with the median, then scale
    Text columns     : fill missing with "Missing", then one hot encode
    """
    numeric_pipeline = Pipeline([
        ("fill_missing", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("fill_missing", SimpleImputer(strategy="constant", fill_value="Missing")),
        # handle_unknown="ignore" keeps the app safe when a user selects a
        # category the model has never seen during training
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, config.MODEL_NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, config.CATEGORICAL_FEATURES),
    ])

    return preprocessor


def build_model_pipeline(model):
    """
    Glue the preprocessor and a model together into one object.

    We also wrap everything inside TransformedTargetRegressor. This means:
      - before training  : the price is converted with log(1 + price)
      - after predicting : it is converted back with exp(prediction) - 1

    House prices are heavily skewed (a few very costly houses), and the log
    makes the distribution look like a normal bell curve, which every model
    learns better. The good part is that the saved .pkl file already does
    the conversion, so the app simply reads a normal rupee/dollar value.
    """
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", model),
    ])

    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,          # forward : price -> log(1 + price)
        inverse_func=np.expm1,  # backward: log value -> price
    )


def get_preprocessing_summary():
    """Plain English list of every preprocessing step (used by the app)."""
    return [
        ("Remove duplicates", "Same row appearing twice would teach the model twice."),
        ("Drop rows without SalePrice", "Without the answer we cannot learn."),
        ("Remove outliers", "2 huge houses sold very cheap confuse the model."),
        ("Fill missing numbers with the median", "Median is safe because outliers do not move it."),
        ("Fill missing text with 'Missing'", "'Missing' becomes its own valid category."),
        ("One hot encoding", "Text like 'NridgHt' becomes 0/1 columns the model can read."),
        ("Standard scaling", "Brings all numbers to a similar range so no column dominates."),
        ("Log transform of SalePrice", "Removes the skew caused by a few very expensive houses."),
    ]

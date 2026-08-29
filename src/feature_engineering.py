"""
feature_engineering.py
----------------------
Feature engineering means: creating NEW useful columns out of the columns
we already have, so that the model can learn better.

Example: the csv gives us basement area, first floor area and second floor
area separately. Their total ("TotalSF") explains the price much better
than the three columns alone.
"""

from . import config


def add_engineered_features(df):
    """
    Take a dataframe and return a copy with the extra columns added.

    We always work on a copy so the original data is never changed.
    """
    data = df.copy()

    # 1. Total usable area of the house
    data["TotalSF"] = data["TotalBsmtSF"] + data["1stFlrSF"] + data["2ndFlrSF"]

    # 2. Total bathrooms (a half bath is counted as 0.5)
    data["TotalBath"] = data["FullBath"] + (0.5 * data["HalfBath"])

    # 3. Age of the house on the day it was sold
    data["HouseAge"] = data["YrSold"] - data["YearBuilt"]

    # 4. Years passed since the last remodel
    data["RemodAge"] = data["YrSold"] - data["YearRemodAdd"]

    # A wrong entry can make the age negative, so we push it back to 0
    data["HouseAge"] = data["HouseAge"].clip(lower=0)
    data["RemodAge"] = data["RemodAge"].clip(lower=0)

    # 5. Yes / no style flags (1 means yes, 0 means no)
    data["IsRemodelled"] = (data["YearRemodAdd"] != data["YearBuilt"]).astype(int)
    data["HasGarage"] = (data["GarageArea"] > 0).astype(int)
    data["HasFireplace"] = (data["Fireplaces"] > 0).astype(int)

    # 6. Quality and size together: a big house with poor quality is not
    #    the same as a big house with excellent quality
    data["QualityArea"] = data["OverallQual"] * data["GrLivArea"]

    return data


def get_feature_explanations():
    """
    Plain English meaning of every new column.
    Used by the app to show a nice explanation table.
    """
    return [
        ("TotalSF", "TotalBsmtSF + 1stFlrSF + 2ndFlrSF",
         "Total area of the house. Bigger area usually means a higher price."),
        ("TotalBath", "FullBath + (0.5 x HalfBath)",
         "All bathrooms in one number."),
        ("HouseAge", "YrSold - YearBuilt",
         "How old the house was when it got sold. Older normally means cheaper."),
        ("RemodAge", "YrSold - YearRemodAdd",
         "Years since the last renovation. A fresh remodel raises the price."),
        ("IsRemodelled", "1 if YearRemodAdd is not YearBuilt",
         "Tells us whether the house was ever renovated."),
        ("HasGarage", "1 if GarageArea is more than 0",
         "Simple yes / no flag for a garage."),
        ("HasFireplace", "1 if Fireplaces is more than 0",
         "Simple yes / no flag for a fireplace."),
        ("QualityArea", "OverallQual x GrLivArea",
         "Mixes quality and size, because both together decide the price."),
    ]


def prepare_features(df):
    """
    Full feature step used before training and before predicting:
    add the engineered columns and keep only the columns the model needs.
    """
    data = add_engineered_features(df)
    return data[config.MODEL_NUMERIC_FEATURES + config.CATEGORICAL_FEATURES]

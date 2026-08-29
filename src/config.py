"""
config.py
---------
All the settings of the project are kept in this one file.

Why? So that if we want to change something (a path, a feature, a model
setting), we change it HERE only and the whole project follows.
"""

from pathlib import Path

# ----------------------------------------------------------------------
# 1. FOLDER PATHS
# ----------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent   # the project folder
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
HISTORY_DIR = BASE_DIR / "history"

TRAIN_FILE = DATA_DIR / "train.csv"                 # Kaggle training data
HISTORY_FILE = HISTORY_DIR / "prediction_history.csv"

BEST_MODEL_FILE = MODEL_DIR / "best_model.pkl"      # winner model
RESULTS_FILE = MODEL_DIR / "model_results.pkl"      # scores of every model
MODEL_FILE_PATTERN = "model_{name}.pkl"             # one .pkl per model


# ----------------------------------------------------------------------
# 2. BASIC ML SETTINGS
# ----------------------------------------------------------------------
TARGET = "SalePrice"        # the column we want to predict
RANDOM_STATE = 42           # fixed number so results never change
TEST_SIZE = 0.2             # 20% data kept aside for testing
CV_FOLDS = 5                # cross validation folds used while tuning


# ----------------------------------------------------------------------
# 3. FEATURES WE ACTUALLY USE
# ----------------------------------------------------------------------
# The Kaggle file has 80 columns. Asking a user to type 80 values is not
# practical, so we picked the columns that matter most for the price.

NUMERIC_FEATURES = [
    "OverallQual",      # overall material and finish quality (1 to 10)
    "GrLivArea",        # above ground living area in square feet
    "TotalBsmtSF",      # basement area in square feet
    "1stFlrSF",         # first floor area
    "2ndFlrSF",         # second floor area
    "GarageCars",       # how many cars fit in the garage
    "GarageArea",       # garage size in square feet
    "YearBuilt",        # construction year
    "YearRemodAdd",     # remodel year (same as YearBuilt if never remodelled)
    "FullBath",         # full bathrooms above ground
    "HalfBath",         # half bathrooms above ground
    "TotRmsAbvGrd",     # total rooms above ground (bathrooms not counted)
    "Fireplaces",       # number of fireplaces
    "LotArea",          # plot size in square feet
    "YrSold",           # year the house was sold
]

CATEGORICAL_FEATURES = [
    "Neighborhood",     # locality inside Ames city
    "HouseStyle",       # 1 storey, 2 storey, split level ...
    "ExterQual",        # quality of the outside material
    "KitchenQual",      # kitchen quality
    "BsmtQual",         # basement height / quality
    "CentralAir",       # central air conditioning (Y / N)
    "GarageType",       # attached, detached, built-in ...
]

# These are NOT in the csv. We create them ourselves in feature_engineering.py
ENGINEERED_FEATURES = [
    "TotalSF",          # basement + 1st floor + 2nd floor
    "TotalBath",        # full baths + half baths counted as 0.5
    "HouseAge",         # how old the house was when it was sold
    "RemodAge",         # how many years since the last remodel
    "IsRemodelled",     # 1 if the house was ever remodelled, else 0
    "HasGarage",        # 1 if a garage exists, else 0
    "HasFireplace",     # 1 if at least one fireplace, else 0
    "QualityArea",      # OverallQual * GrLivArea (quality + size together)
]

# Columns the user has to give us before we can predict
RAW_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns the model finally sees (raw numeric + engineered + categorical)
MODEL_NUMERIC_FEATURES = NUMERIC_FEATURES + ENGINEERED_FEATURES


# ----------------------------------------------------------------------
# 4. FORM SETTINGS FOR THE STREAMLIT APP
# ----------------------------------------------------------------------
# label, minimum, maximum, default value, step, short help text
NUMERIC_INPUT_SETTINGS = {
    "OverallQual":  ("Overall Quality (1-10)", 1, 10, 6, 1, "1 = very poor, 10 = excellent"),
    "GrLivArea":    ("Living Area (sq ft)", 300, 6000, 1500, 10, "Area above the ground"),
    "TotalBsmtSF":  ("Basement Area (sq ft)", 0, 6200, 1000, 10, "Put 0 if there is no basement"),
    "1stFlrSF":     ("First Floor Area (sq ft)", 300, 4700, 1150, 10, "Ground floor area"),
    "2ndFlrSF":     ("Second Floor Area (sq ft)", 0, 2100, 0, 10, "Put 0 for a single storey house"),
    "GarageCars":   ("Garage Capacity (cars)", 0, 4, 2, 1, "Number of cars that fit inside"),
    "GarageArea":   ("Garage Area (sq ft)", 0, 1500, 480, 10, "Put 0 if there is no garage"),
    "YearBuilt":    ("Year Built", 1870, 2010, 1975, 1, "Construction year"),
    "YearRemodAdd": ("Year Remodelled", 1950, 2010, 1995, 1, "Same as built year if never remodelled"),
    "FullBath":     ("Full Bathrooms", 0, 4, 2, 1, "Bathrooms with a shower"),
    "HalfBath":     ("Half Bathrooms", 0, 2, 0, 1, "Bathrooms without a shower"),
    "TotRmsAbvGrd": ("Total Rooms Above Ground", 2, 14, 6, 1, "Bathrooms are not counted"),
    "Fireplaces":   ("Fireplaces", 0, 3, 1, 1, "Number of fireplaces"),
    "LotArea":      ("Plot Area (sq ft)", 1000, 220000, 9500, 100, "Total land size"),
    "YrSold":       ("Year of Sale", 2006, 2010, 2008, 1, "Year the house is sold"),
}

# Nice readable names for the dropdown boxes
CATEGORICAL_INPUT_LABELS = {
    "Neighborhood": "Neighborhood",
    "HouseStyle": "House Style",
    "ExterQual": "Exterior Quality",
    "KitchenQual": "Kitchen Quality",
    "BsmtQual": "Basement Quality",
    "CentralAir": "Central Air Conditioning",
    "GarageType": "Garage Type",
}

# Short meaning of the short codes used by Kaggle
CATEGORY_MEANINGS = {
    "Ex": "Excellent", "Gd": "Good", "TA": "Typical / Average",
    "Fa": "Fair", "Po": "Poor", "NA": "Not Available",
    "Y": "Yes", "N": "No",
}

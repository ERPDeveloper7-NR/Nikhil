"""
models.py
---------
The list of models we want to try, and the settings (hyperparameters)
we want to test for each of them.

A hyperparameter is a setting we choose BEFORE training, for example
"how many trees should the Random Forest have?". We do not know the best
value, so we let GridSearchCV try a few values and keep the winner.

About the long names in the grids below:
    regressor__model__n_estimators
    |         |      |
    |         |      +-- the setting of the model
    |         +--------- the step we named "model" inside the pipeline
    +------------------- the pipeline inside TransformedTargetRegressor
"""

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

from . import config


def get_models():
    """Return every model we want to compare, as name -> model object."""
    return {
        "Linear Regression": LinearRegression(),

        "Ridge Regression": Ridge(random_state=config.RANDOM_STATE),

        "Lasso Regression": Lasso(random_state=config.RANDOM_STATE, max_iter=5000),

        "Decision Tree": DecisionTreeRegressor(random_state=config.RANDOM_STATE),

        "Random Forest": RandomForestRegressor(
            random_state=config.RANDOM_STATE, n_jobs=-1),

        "Gradient Boosting": GradientBoostingRegressor(
            random_state=config.RANDOM_STATE),
    }


def get_param_grids():
    """
    Values GridSearchCV should try for each model.
    An empty dictionary means "this model has nothing to tune".
    """
    return {
        "Linear Regression": {},

        "Ridge Regression": {
            "regressor__model__alpha": [0.1, 1.0, 10.0, 50.0],
        },

        "Lasso Regression": {
            "regressor__model__alpha": [0.0005, 0.001, 0.01, 0.1],
        },

        "Decision Tree": {
            "regressor__model__max_depth": [5, 10, 15],
            "regressor__model__min_samples_leaf": [1, 5, 10],
        },

        "Random Forest": {
            "regressor__model__n_estimators": [200, 400],
            "regressor__model__max_depth": [10, 20, None],
            "regressor__model__min_samples_leaf": [1, 2],
        },

        "Gradient Boosting": {
            "regressor__model__n_estimators": [200, 400],
            "regressor__model__learning_rate": [0.05, 0.1],
            "regressor__model__max_depth": [2, 3],
        },
    }


def get_model_descriptions():
    """One line explanation of each model, shown inside the app."""
    return {
        "Linear Regression":
            "Draws the best straight line through the data. Simple and very fast.",
        "Ridge Regression":
            "Linear Regression with a brake that stops the coefficients from growing too big.",
        "Lasso Regression":
            "Like Ridge, but it can push useless features all the way down to zero.",
        "Decision Tree":
            "Asks yes/no questions one after another, like a flow chart.",
        "Random Forest":
            "Many decision trees vote together, so one bad tree cannot spoil the answer.",
        "Gradient Boosting":
            "Trees are built one by one, and every new tree fixes the mistakes of the previous ones.",
    }


def get_safe_file_name(model_name):
    """Turn 'Random Forest' into 'random_forest' so it can be a file name."""
    return model_name.lower().replace(" ", "_")

"""
evaluation.py
-------------
How do we know if a model is good? We compare its predictions with the
real prices of houses the model has never seen (the test set).

Four numbers are used in this project:

  R2 Score : 0 to 1. How much of the price variation the model explains.
             0.90 means the model explains 90% of it. Higher is better.
             We show it as a percentage and call it "accuracy".
  RMSE     : average error in dollars, big mistakes are punished more.
  MAE      : plain average error in dollars, easy to explain to anyone.
  MAPE     : average error as a percentage of the real price.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_model(y_true, y_predicted):
    """Compare real prices with predicted prices and return the four scores."""
    y_true = np.asarray(y_true, dtype=float)
    y_predicted = np.asarray(y_predicted, dtype=float)

    r2 = r2_score(y_true, y_predicted)
    rmse = np.sqrt(mean_squared_error(y_true, y_predicted))
    mae = mean_absolute_error(y_true, y_predicted)
    mape = np.mean(np.abs((y_true - y_predicted) / y_true)) * 100

    return {
        "R2 Score": round(float(r2), 4),
        "Accuracy %": round(float(r2) * 100, 2),
        "RMSE": round(float(rmse), 2),
        "MAE": round(float(mae), 2),
        "MAPE %": round(float(mape), 2),
    }


def build_results_table(results):
    """
    Turn the dictionary produced by train_models.py into a neat table,
    sorted with the best model on top.
    """
    rows = []
    for model_name, result in results.items():
        rows.append({
            "Model": model_name,
            "Accuracy % (R2)": result["test_scores"]["Accuracy %"],
            "R2 Score": result["test_scores"]["R2 Score"],
            "RMSE": result["test_scores"]["RMSE"],
            "MAE": result["test_scores"]["MAE"],
            "MAPE %": result["test_scores"]["MAPE %"],
            "CV Score": result["cv_score"],
            "Training Time (s)": result["training_time"],
        })

    table = pd.DataFrame(rows)
    return table.sort_values("Accuracy % (R2)", ascending=False).reset_index(drop=True)


def get_feature_importance(fitted_model, top_n=15):
    """
    Ask the trained model which columns mattered the most.

    Tree models give us "feature_importances_", linear models give us
    "coef_". Some models give nothing, and then we return None.
    """
    try:
        pipeline = fitted_model.regressor_          # inside TransformedTargetRegressor
        preprocessor = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]
        feature_names = preprocessor.get_feature_names_out()

        if hasattr(model, "feature_importances_"):
            scores = model.feature_importances_
        elif hasattr(model, "coef_"):
            scores = np.abs(model.coef_)
        else:
            return None

        importance = pd.DataFrame({
            "Feature": [name.split("__", 1)[-1] for name in feature_names],
            "Importance": scores,
        })
        importance = importance.sort_values("Importance", ascending=False)
        return importance.head(top_n).reset_index(drop=True)

    except Exception:
        # Never let a plotting helper crash the whole app
        return None


def get_metric_explanations():
    """Plain English meaning of every metric (shown in the app)."""
    return [
        ("R2 Score / Accuracy %",
         "How much of the price movement the model can explain. Higher is better. 1.0 is perfect."),
        ("RMSE",
         "Root Mean Squared Error. Average error in dollars, large mistakes hurt more. Lower is better."),
        ("MAE",
         "Mean Absolute Error. Simple average error in dollars. Lower is better."),
        ("MAPE %",
         "Mean Absolute Percentage Error. Average error as a percentage. Lower is better."),
        ("CV Score",
         "Average R2 over 5 different train/test splits. It proves the score was not just luck."),
    ]

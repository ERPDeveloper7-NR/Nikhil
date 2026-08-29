"""
train_models.py
---------------
This is the TRAINING script. Run it once from the terminal:

    python train_models.py

What it does, step by step:

    Step 1  Load the Kaggle dataset
    Step 2  Clean the data (preprocessing)
    Step 3  Create new columns (feature engineering)
    Step 4  Split into training data and testing data
    Step 5  Train 6 models and tune their settings with GridSearchCV
    Step 6  Score every model on data it has never seen
    Step 7  Save every model as a .pkl file with joblib
    Step 8  Save the best model separately as best_model.pkl

After it finishes, the Streamlit app just loads those .pkl files.
"""

import time
import warnings

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split

from src import config, data_loader, evaluation, feature_engineering, models, preprocessing

warnings.filterwarnings("ignore")


def print_heading(text):
    """Print a heading so the terminal output is easy to read."""
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def train_all_models():
    """Run the complete training flow and return the results dictionary."""

    # ------------------------------------------------------------------
    # STEP 1 : LOAD THE DATA
    # ------------------------------------------------------------------
    print_heading("STEP 1 : LOADING DATA")
    df = data_loader.load_default_dataset()
    print(f"File   : {config.TRAIN_FILE.name}")
    print(f"Rows   : {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    # ------------------------------------------------------------------
    # STEP 2 : PREPROCESSING (cleaning)
    # ------------------------------------------------------------------
    print_heading("STEP 2 : PREPROCESSING")
    df, cleaning_steps = preprocessing.clean_dataset(df)
    for step_name, rows_removed in cleaning_steps:
        print(f"{step_name:<50} -> {rows_removed} rows")
    print(f"Rows left after cleaning: {len(df)}")

    # ------------------------------------------------------------------
    # STEP 3 : FEATURE ENGINEERING
    # ------------------------------------------------------------------
    print_heading("STEP 3 : FEATURE ENGINEERING")
    X = feature_engineering.prepare_features(df)
    y = df[config.TARGET]
    print(f"New columns created: {', '.join(config.ENGINEERED_FEATURES)}")
    print(f"Total columns given to the model: {X.shape[1]}")

    # ------------------------------------------------------------------
    # STEP 4 : TRAIN / TEST SPLIT
    # ------------------------------------------------------------------
    print_heading("STEP 4 : TRAIN / TEST SPLIT")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    print(f"Training rows: {len(X_train)}  ({100 - config.TEST_SIZE * 100:.0f}%)")
    print(f"Testing rows : {len(X_test)}  ({config.TEST_SIZE * 100:.0f}%)")

    # ------------------------------------------------------------------
    # STEP 5 + 6 : TRAIN, TUNE AND EVALUATE EVERY MODEL
    # ------------------------------------------------------------------
    print_heading("STEP 5 : TRAINING AND HYPERPARAMETER TUNING")
    all_models = models.get_models()
    all_grids = models.get_param_grids()
    results = {}

    for model_name, model in all_models.items():
        print(f"\n-> {model_name}")
        start_time = time.time()

        # Put the preprocessing and the model inside one pipeline
        pipeline = preprocessing.build_model_pipeline(model)

        # GridSearchCV tries every combination and keeps the best one
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=all_grids[model_name],
            cv=config.CV_FOLDS,
            scoring="r2",
            n_jobs=-1,
        )
        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        training_time = round(time.time() - start_time, 2)

        # Score on data the model has never seen
        train_scores = evaluation.evaluate_model(y_train, best_model.predict(X_train))
        test_scores = evaluation.evaluate_model(y_test, best_model.predict(X_test))

        results[model_name] = {
            "model": best_model,
            "best_params": search.best_params_,
            "cv_score": round(float(search.best_score_), 4),
            "train_scores": train_scores,
            "test_scores": test_scores,
            "training_time": training_time,
        }

        print(f"   Best settings : {search.best_params_ if search.best_params_ else 'nothing to tune'}")
        print(f"   CV R2         : {results[model_name]['cv_score']}")
        print(f"   Test Accuracy : {test_scores['Accuracy %']}%")
        print(f"   Test RMSE     : ${test_scores['RMSE']:,.0f}")
        print(f"   Time taken    : {training_time}s")

    # ------------------------------------------------------------------
    # STEP 7 : SAVE EVERY MODEL AS A PICKLE FILE
    # ------------------------------------------------------------------
    print_heading("STEP 7 : SAVING PICKLE FILES")
    config.MODEL_DIR.mkdir(exist_ok=True)

    for model_name, result in results.items():
        file_name = config.MODEL_FILE_PATTERN.format(
            name=models.get_safe_file_name(model_name))
        joblib.dump(result["model"], config.MODEL_DIR / file_name)
        print(f"saved -> models/{file_name}")

    # ------------------------------------------------------------------
    # STEP 8 : SAVE THE BEST MODEL AND THE SCORE TABLE
    # ------------------------------------------------------------------
    print_heading("STEP 8 : SAVING THE BEST MODEL")
    results_table = evaluation.build_results_table(results)
    best_model_name = results_table.loc[0, "Model"]

    joblib.dump(results[best_model_name]["model"], config.BEST_MODEL_FILE)

    # Save the scores too (without the heavy model objects inside)
    summary = {
        "results_table": results_table,
        "best_model_name": best_model_name,
        "best_params": {name: r["best_params"] for name, r in results.items()},
        "train_scores": {name: r["train_scores"] for name, r in results.items()},
        "test_scores": {name: r["test_scores"] for name, r in results.items()},
        "trained_on": pd.Timestamp.now().strftime("%d-%b-%Y %H:%M"),
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "feature_count": X.shape[1],
    }
    joblib.dump(summary, config.RESULTS_FILE)

    print(f"Best model : {best_model_name}")
    print(f"Accuracy   : {results_table.loc[0, 'Accuracy % (R2)']}%")
    print("saved -> models/best_model.pkl")
    print("saved -> models/model_results.pkl")

    # ------------------------------------------------------------------
    # FINAL REPORT
    # ------------------------------------------------------------------
    print_heading("FINAL COMPARISON OF ALL MODELS")
    print(results_table.to_string(index=False))
    print("\nTraining finished. Now run:  streamlit run app.py")

    return results


if __name__ == "__main__":
    train_all_models()

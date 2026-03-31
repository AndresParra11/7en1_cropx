import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import (
    CV_FOLDS,
    MODELS_DIR,
    RANDOM_STATE,
    RF_N_ESTIMATORS,
    TEST_SIZE,
    XGB_N_ESTIMATORS,
)


def get_models() -> dict:
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=RF_N_ESTIMATORS,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            oob_score=True,
            bootstrap=True,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=XGB_N_ESTIMATORS,
            learning_rate=0.1,
            max_depth=3,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "MLPRegressor": make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(50, 30),
                max_iter=2000,
                early_stopping=True,
                random_state=RANDOM_STATE,
            ),
        ),
    }


def split_dataset(
    x: pd.DataFrame,
    y: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    return x_train, x_test, y_train, y_test


def evaluate_model_per_target(
    model,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.DataFrame,
    y_test: pd.DataFrame,
    model_name: str,
) -> list[dict]:
    results = []

    for target_name in y_train.columns:
        y_train_target = y_train[target_name]
        y_test_target = y_test[target_name]

        model.fit(x_train, y_train_target)
        predictions = model.predict(x_test)

        results.append(
            {
                "Variable": target_name,
                "Model": model_name,
                "R2": r2_score(y_test_target, predictions),
                "RMSE": np.sqrt(mean_squared_error(y_test_target, predictions)),
                "MAE": mean_absolute_error(y_test_target, predictions),
            }
        )

    return results


def evaluate_all_models(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.DataFrame,
    y_test: pd.DataFrame,
) -> pd.DataFrame:
    results = []

    for model_name, model in get_models().items():
        results.extend(
            evaluate_model_per_target(
                model=model,
                x_train=x_train,
                x_test=x_test,
                y_train=y_train,
                y_test=y_test,
                model_name=model_name,
            )
        )

    return pd.DataFrame(results).sort_values(by=["Variable", "Model"]).reset_index(drop=True)


def train_random_forest_multioutput(
    x_train: pd.DataFrame,
    y_train: pd.DataFrame,
):
    model = MultiOutputRegressor(
        RandomForestRegressor(
            n_estimators=RF_N_ESTIMATORS,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            bootstrap=True,
            oob_score=True,
        )
    )
    model.fit(x_train, y_train)
    return model


def predict_multioutput(
    model,
    x_test: pd.DataFrame,
    columns: list[str],
    index=None,
) -> pd.DataFrame:
    predictions = model.predict(x_test)
    return pd.DataFrame(predictions, columns=columns, index=index)


def evaluate_predictions(
    y_true: pd.DataFrame,
    y_pred: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for variable in y_true.columns:
        rows.append(
            {
                "Variable": variable,
                "R2": r2_score(y_true[variable], y_pred[variable]),
                "RMSE": np.sqrt(mean_squared_error(y_true[variable], y_pred[variable])),
                "MAE": mean_absolute_error(y_true[variable], y_pred[variable]),
            }
        )

    return pd.DataFrame(rows)


def get_oob_scores_from_multioutput(model, variables: list[str]) -> pd.DataFrame:
    rows = []

    for variable, estimator in zip(variables, model.estimators_):
        rows.append(
            {
                "Variable": variable,
                "OOB Score": estimator.oob_score_,
            }
        )

    return pd.DataFrame(rows)


def random_state_sensitivity(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.DataFrame,
    y_test: pd.DataFrame,
    random_states: list[int] | None = None,
):
    if random_states is None:
        random_states = [0, 10, 21, 42, 77, 99]

    variables = y_train.columns.tolist()
    results = {var: [] for var in variables}

    for seed in random_states:
        model = MultiOutputRegressor(
            RandomForestRegressor(
                n_estimators=RF_N_ESTIMATORS,
                random_state=seed,
                n_jobs=-1,
                bootstrap=True,
                oob_score=True,
            )
        )

        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        predictions_df = pd.DataFrame(predictions, columns=variables, index=y_test.index)

        for variable in variables:
            results[variable].append(
                {
                    "random_state": seed,
                    "R2": r2_score(y_test[variable], predictions_df[variable]),
                    "RMSE": np.sqrt(mean_squared_error(y_test[variable], predictions_df[variable])),
                    "MAE": mean_absolute_error(y_test[variable], predictions_df[variable]),
                }
            )

    summary_rows = []

    for variable in variables:
        r2_values = [item["R2"] for item in results[variable]]
        rmse_values = [item["RMSE"] for item in results[variable]]
        mae_values = [item["MAE"] for item in results[variable]]

        summary_rows.append(
            {
                "Variable": variable,
                "R2_mean": np.mean(r2_values),
                "R2_std": np.std(r2_values),
                "RMSE_mean": np.mean(rmse_values),
                "RMSE_std": np.std(rmse_values),
                "MAE_mean": np.mean(mae_values),
                "MAE_std": np.std(mae_values),
            }
        )

    return pd.DataFrame(summary_rows), results


def save_model(model, filename: str) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / filename)


def compute_cv_r2_scores(
    model,
    x_train: pd.DataFrame,
    y_train_target: pd.Series,
    cv_folds: int = CV_FOLDS,
) -> np.ndarray:
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    return cross_val_score(model, x_train, y_train_target, cv=cv, scoring="r2")


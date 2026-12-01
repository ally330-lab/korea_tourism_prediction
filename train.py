from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


# 이 파일과 같은 폴더의 데이터를 읽고 결과, 그래프, 모델을 저장합니다.
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "tourism_features.csv"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"
MODELS_DIR = BASE_DIR / "models"

TARGET_COLUMN = "관광객수"
CATEGORICAL_COLUMNS = ["국적"]
NUMERIC_COLUMNS = [
    "연도",
    "월",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_12",
    "rolling_3",
    "rolling_6",
    "rolling_12",
]
FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS


def make_preprocessor(scale_numeric=False):
    """국적을 원-핫 인코딩하고, 필요한 경우 수치형 변수도 표준화합니다."""
    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"

    return ColumnTransformer(
        transformers=[
            (
                "국적 원-핫 인코딩",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
            ("수치형 변수", numeric_transformer, NUMERIC_COLUMNS),
        ],
        remainder="drop",
    )


def make_model_pipelines():
    """비교할 회귀 모델과 각 모델의 전처리 파이프라인을 만듭니다."""
    return [
        (
            "LinearRegression",
            "linear_regression",
            Pipeline(
                [
                    ("전처리", make_preprocessor(scale_numeric=True)),
                    ("모델", LinearRegression()),
                ]
            ),
        ),
        (
            "Ridge",
            "ridge",
            Pipeline(
                [
                    ("전처리", make_preprocessor(scale_numeric=True)),
                    ("모델", Ridge(alpha=1.0)),
                ]
            ),
        ),
        (
            "Lasso",
            "lasso",
            Pipeline(
                [
                    ("전처리", make_preprocessor(scale_numeric=True)),
                    ("모델", Lasso(alpha=1.0, max_iter=10000)),
                ]
            ),
        ),
        (
            "DecisionTreeRegressor",
            "decision_tree",
            Pipeline(
                [
                    ("전처리", make_preprocessor()),
                    (
                        "모델",
                        DecisionTreeRegressor(
                            max_depth=8,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
        (
            "RandomForestRegressor",
            "random_forest",
            Pipeline(
                [
                    ("전처리", make_preprocessor()),
                    (
                        "모델",
                        RandomForestRegressor(
                            n_estimators=100,
                            random_state=42,
                            n_jobs=2,
                        ),
                    ),
                ]
            ),
        ),
        (
            "GradientBoostingRegressor",
            "gradient_boosting",
            Pipeline(
                [
                    ("전처리", make_preprocessor()),
                    (
                        "모델",
                        GradientBoostingRegressor(
                            n_estimators=100,
                            max_depth=3,
                            learning_rate=0.1,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
    ]


def calculate_metrics(y_true, predictions):
    """예측값을 0 이상으로 제한한 뒤 회귀 성능 지표를 계산합니다."""
    non_negative_predictions = np.clip(np.asarray(predictions), 0, None)
    mse = mean_squared_error(y_true, non_negative_predictions)
    return {
        "r2": r2_score(y_true, non_negative_predictions),
        "mae": mean_absolute_error(y_true, non_negative_predictions),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "predictions": non_negative_predictions,
    }


def calculate_country_metrics(validation_data, y_true, predictions, model_name):
    """검증 자료의 국가별 MAE와 R²를 계산합니다."""
    country_results = []
    actual_values = np.asarray(y_true)

    for country in sorted(validation_data["국적"].unique()):
        country_mask = validation_data["국적"].eq(country).to_numpy()
        country_actual = actual_values[country_mask]
        country_predictions = predictions[country_mask]
        country_results.append(
            {
                "모델": model_name,
                "국적": country,
                "검증 건수": int(country_mask.sum()),
                "검증 MAE": mean_absolute_error(
                    country_actual, country_predictions
                ),
                "검증 R²": r2_score(country_actual, country_predictions),
            }
        )

    return country_results


def main():
    # 날짜는 시간순 분리에만 사용하고, 입력 변수에서는 제외합니다.
    data = pd.read_csv(INPUT_FILE, parse_dates=["날짜"])
    development_data = data.loc[
        data["날짜"] < pd.Timestamp("2025-01-01")
    ].copy()

    # 2025년 최종 평가 자료는 이 지점 이후 학습과 예측에 사용하지 않습니다.
    train_data = development_data.loc[
        development_data["날짜"].between("2011-01-01", "2023-12-31")
    ].copy()
    validation_data = development_data.loc[
        development_data["날짜"].between("2024-01-01", "2024-12-31")
    ].copy()

    if len(train_data) != 1560 or len(validation_data) != 120:
        raise ValueError(
            "데이터 분할 건수가 예상과 다릅니다. "
            f"학습: {len(train_data)}, 검증: {len(validation_data)}"
        )
    if train_data["날짜"].max() >= validation_data["날짜"].min():
        raise ValueError("학습 날짜와 검증 날짜의 순서가 올바르지 않습니다.")
    print("2025년 최종 평가 자료: 학습·예측·성능 평가에서 제외합니다.")

    # 날짜와 종속변수를 빼고 요청된 10개 독립변수만 사용합니다.
    X_train = train_data[FEATURE_COLUMNS].copy()
    y_train = train_data[TARGET_COLUMN].copy()
    X_validation = validation_data[FEATURE_COLUMNS].copy()
    y_validation = validation_data[TARGET_COLUMN].copy()

    if (
        X_train.isna().any().any()
        or X_validation.isna().any().any()
        or y_train.isna().any()
        or y_validation.isna().any()
    ):
        raise ValueError("학습 또는 검증 자료에 결측치가 있습니다.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n독립변수 개수: {len(FEATURE_COLUMNS)}")
    print(
        f"학습 데이터: {len(train_data):,}건, "
        f"{train_data['날짜'].min():%Y-%m} ~ {train_data['날짜'].max():%Y-%m}"
    )
    print(
        f"검증 데이터: {len(validation_data):,}건, "
        f"{validation_data['날짜'].min():%Y-%m} ~ "
        f"{validation_data['날짜'].max():%Y-%m}"
    )
    print("날짜 컬럼은 입력 변수에서 제외했으며, 무작위 분리는 하지 않았습니다.")

    model_results = []
    country_results = []

    # 단순 기준 모델은 학습 없이 직전 월 관광객 수(lag_1)를 그대로 예측합니다.
    baseline_train = calculate_metrics(y_train, X_train["lag_1"])
    baseline_validation = calculate_metrics(
        y_validation, X_validation["lag_1"]
    )
    model_results.append(
        {
            "모델": "단순 기준 모델 (lag_1)",
            "학습 R²": baseline_train["r2"],
            "검증 R²": baseline_validation["r2"],
            "검증 MAE": baseline_validation["mae"],
            "검증 MSE": baseline_validation["mse"],
            "검증 RMSE": baseline_validation["rmse"],
            "학습 소요 시간(초)": 0.0,
        }
    )
    country_results.extend(
        calculate_country_metrics(
            validation_data,
            y_validation,
            baseline_validation["predictions"],
            "단순 기준 모델 (lag_1)",
        )
    )

    # 각 알고리즘은 지정한 설정으로 한 번만 학습하고 같은 검증 자료로 평가합니다.
    for model_name, file_name, pipeline in make_model_pipelines():
        start_time = perf_counter()
        pipeline.fit(X_train, y_train)
        training_seconds = perf_counter() - start_time

        train_predictions = calculate_metrics(
            y_train, pipeline.predict(X_train)
        )
        validation_predictions = calculate_metrics(
            y_validation, pipeline.predict(X_validation)
        )

        model_results.append(
            {
                "모델": model_name,
                "학습 R²": train_predictions["r2"],
                "검증 R²": validation_predictions["r2"],
                "검증 MAE": validation_predictions["mae"],
                "검증 MSE": validation_predictions["mse"],
                "검증 RMSE": validation_predictions["rmse"],
                "학습 소요 시간(초)": training_seconds,
            }
        )

        country_results.extend(
            calculate_country_metrics(
                validation_data,
                y_validation,
                validation_predictions["predictions"],
                model_name,
            )
        )

        # 학습이 끝난 파이프라인을 저장하여 같은 전처리를 재사용할 수 있게 합니다.
        joblib.dump(pipeline, MODELS_DIR / f"{file_name}.joblib")

    results = pd.DataFrame(model_results)
    country_metrics = pd.DataFrame(country_results)
    results.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    country_metrics.to_csv(
        RESULTS_DIR / "country_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 그래프에도 한글 글꼴을 지정합니다.
    sns.set_theme(style="whitegrid")
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=results, x="모델", y="검증 R²", ax=ax)
    ax.set(title="모델별 검증 R² 비교", xlabel="모델", ylabel="검증 R²")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_validation_r2.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=results, x="모델", y="검증 MAE", ax=ax)
    ax.set(title="모델별 검증 MAE 비교", xlabel="모델", ylabel="검증 MAE")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_validation_mae.png", dpi=300)
    plt.close(fig)

    print("\n모델 성능 비교:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))
    print("\n모델별 국가 검증 MAE 및 R²:")
    print(country_metrics.to_string(
        index=False,
        float_format=lambda value: f"{value:,.4f}",
    )
    )
    print(f"\n결과 저장 위치: {RESULTS_DIR}")
    print(f"그래프 저장 위치: {FIGURES_DIR}")
    print(f"학습된 모델 저장 위치: {MODELS_DIR}")
    print("2025년 최종 평가 자료는 학습, 예측, 평가에 사용하지 않았습니다.")


if __name__ == "__main__":
    main()

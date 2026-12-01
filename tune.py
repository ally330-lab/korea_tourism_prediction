from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    make_scorer,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from train import FEATURE_COLUMNS, TARGET_COLUMN, make_preprocessor


# 이 파일과 같은 폴더의 데이터와 기존 모델을 읽고 튜닝 결과를 저장합니다.
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "tourism_features.csv"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"
MODELS_DIR = BASE_DIR / "models"
EXISTING_MODEL_FILE = MODELS_DIR / "ridge.joblib"
EXISTING_RESULTS_FILE = RESULTS_DIR / "model_comparison.csv"
TUNING_RESULTS_FILE = RESULTS_DIR / "tuning_results.csv"
COMPARISON_FILE = RESULTS_DIR / "tuning_comparison.csv"
ALPHA_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0]


def clipped_r2(y_true, y_pred):
    """음수 예측을 0으로 제한한 뒤 R²를 계산합니다."""
    return r2_score(y_true, np.clip(np.asarray(y_pred), 0, None))


def calculate_metrics(y_true, predictions):
    """음수 예측을 0으로 제한해 기존 평가 방식과 같은 지표를 계산합니다."""
    predictions = np.clip(np.asarray(predictions), 0, None)
    mse = mean_squared_error(y_true, predictions)
    return {
        "r2": r2_score(y_true, predictions),
        "mae": mean_absolute_error(y_true, predictions),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
    }


def main():
    # 날짜는 시간순 분리와 fold 구성에만 사용하고 입력 변수에서는 제외합니다.
    data = pd.read_csv(INPUT_FILE, parse_dates=["날짜"])
    development_data = data.loc[
        data["날짜"] < pd.Timestamp("2025-01-01")
    ].copy()
    train_data = development_data.loc[
        development_data["날짜"].between("2011-01-01", "2023-12-31")
    ].copy()
    validation_data = development_data.loc[
        development_data["날짜"].between("2024-01-01", "2024-12-31")
    ].copy()

    if len(train_data) != 1560 or len(validation_data) != 120:
        raise ValueError(
            "데이터 분리 건수가 예상과 다릅니다. "
            f"학습: {len(train_data)}, 검증: {len(validation_data)}"
        )

    # 같은 달의 10개 국가 자료를 하나의 시간 묶음으로 유지합니다.
    train_data = train_data.sort_values(
        ["날짜", "국적"]
    ).reset_index(drop=True)
    validation_data = validation_data.sort_values(
        ["날짜", "국적"]
    ).reset_index(drop=True)
    monthly_counts = train_data.groupby("날짜").size()
    if len(monthly_counts) != 156 or not monthly_counts.eq(10).all():
        raise ValueError("학습 자료에 월별 10개 국가 자료가 모두 있는지 확인하세요.")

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

    # 날짜 목록에 시간순 교차검증을 적용하고, 월별 행 인덱스로 변환합니다.
    unique_months = pd.DatetimeIndex(monthly_counts.index)
    time_splitter = TimeSeriesSplit(n_splits=3)
    cv_splits = []
    fold_details = []

    for fold_number, (train_month_indices, validation_month_indices) in enumerate(
        time_splitter.split(unique_months),
        start=1,
    ):
        fold_train_months = unique_months[train_month_indices]
        fold_validation_months = unique_months[validation_month_indices]
        fold_train_indices = np.flatnonzero(
            train_data["날짜"].isin(fold_train_months).to_numpy()
        )
        fold_validation_indices = np.flatnonzero(
            train_data["날짜"].isin(fold_validation_months).to_numpy()
        )
        cv_splits.append((fold_train_indices, fold_validation_indices))
        fold_details.append(
            {
                "fold": fold_number,
                "train_indices": fold_train_indices,
                "validation_indices": fold_validation_indices,
                "train_start": fold_train_months[0],
                "train_end": fold_train_months[-1],
                "validation_start": fold_validation_months[0],
                "validation_end": fold_validation_months[-1],
            }
        )

    if len(cv_splits) != 3:
        raise ValueError("시간순 교차검증 fold 수가 3개가 아닙니다.")

    print("2025년 최종 평가 자료는 이 단계에서 사용하지 않습니다.")
    print(
        f"학습 데이터: {len(train_data):,}건, "
        f"{train_data['날짜'].min():%Y-%m} ~ {train_data['날짜'].max():%Y-%m}"
    )
    print(
        f"검증 데이터: {len(validation_data):,}건, "
        f"{validation_data['날짜'].min():%Y-%m} ~ "
        f"{validation_data['날짜'].max():%Y-%m}"
    )
    print("\n월별 그룹 시간순 교차검증 fold:")
    for fold in fold_details:
        print(
            f"Fold {fold['fold']}: "
            f"학습 {fold['train_start']:%Y-%m} ~ "
            f"{fold['train_end']:%Y-%m} "
            f"({len(fold['train_indices']):,}건), "
            f"검증 {fold['validation_start']:%Y-%m} ~ "
            f"{fold['validation_end']:%Y-%m} "
            f"({len(fold['validation_indices']):,}건)"
        )

    # 같은 Ridge 파이프라인에서 alpha만 바꾸며 내부 시간순 CV를 수행합니다.
    ridge_pipeline = Pipeline(
        [
            ("전처리", make_preprocessor(scale_numeric=True)),
            ("모델", Ridge()),
        ]
    )
    scorer = make_scorer(clipped_r2, greater_is_better=True)
    grid_search = GridSearchCV(
        estimator=ridge_pipeline,
        param_grid={"모델__alpha": ALPHA_VALUES},
        scoring=scorer,
        cv=cv_splits,
        refit=False,
        return_train_score=True,
        n_jobs=1,
    )

    search_start = perf_counter()
    grid_search.fit(X_train, y_train)
    search_seconds = perf_counter() - search_start

    cv_results = pd.DataFrame(
        {
            "alpha": grid_search.cv_results_["param_모델__alpha"].astype(float),
            "평균 학습 R²": grid_search.cv_results_["mean_train_score"],
            "평균 교차검증 R²": grid_search.cv_results_["mean_test_score"],
            "교차검증 R² 표준편차": grid_search.cv_results_["std_test_score"],
            "평균 학습 소요 시간(초)": grid_search.cv_results_["mean_fit_time"],
            "GridSearchCV 소요 시간(초)": search_seconds,
        }
    )
    for fold_index in range(3):
        cv_results[f"Fold {fold_index + 1} 검증 R²"] = grid_search.cv_results_[
            f"split{fold_index}_test_score"
        ]
    cv_results = cv_results.sort_values("alpha").reset_index(drop=True)
    cv_results.to_csv(
        TUNING_RESULTS_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    best_alpha = float(grid_search.best_params_["모델__alpha"])
    print(f"\nGridSearchCV 최적 alpha: {best_alpha:g}")
    print(f"평균 교차검증 R²: {grid_search.best_score_:.4f}")
    print("\nAlpha별 교차검증 결과:")
    print(cv_results.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))

    # 기존 학습 결과에서 Ridge 학습 시간을 가져오고 저장된 모델로 기준 성능을 냅니다.
    if not EXISTING_MODEL_FILE.exists() or not EXISTING_RESULTS_FILE.exists():
        raise FileNotFoundError(
            "기존 Ridge 모델과 model_comparison.csv가 있어야 "
            "튜닝 전 성능을 비교할 수 있습니다."
        )
    existing_model = joblib.load(EXISTING_MODEL_FILE)
    existing_alpha = float(existing_model.named_steps["모델"].alpha)
    if existing_alpha != 1.0:
        raise ValueError(f"기존 Ridge alpha가 예상과 다릅니다: {existing_alpha}")

    previous_results = pd.read_csv(EXISTING_RESULTS_FILE, encoding="utf-8-sig")
    previous_ridge = previous_results.loc[previous_results["모델"] == "Ridge"]
    if len(previous_ridge) != 1:
        raise ValueError("기존 성능표에서 Ridge 결과를 하나 찾지 못했습니다.")
    existing_training_seconds = float(
        previous_ridge.iloc[0]["학습 소요 시간(초)"]
    )

    existing_train_metrics = calculate_metrics(
        y_train, existing_model.predict(X_train)
    )
    existing_validation_metrics = calculate_metrics(
        y_validation, existing_model.predict(X_validation)
    )

    # 최적 alpha 모델은 전체 학습 자료로 한 번 재학습합니다.
    tuned_model = Pipeline(
        [
            ("전처리", make_preprocessor(scale_numeric=True)),
            ("모델", Ridge(alpha=best_alpha)),
        ]
    )
    fit_start = perf_counter()
    tuned_model.fit(X_train, y_train)
    tuned_training_seconds = perf_counter() - fit_start

    tuned_train_metrics = calculate_metrics(y_train, tuned_model.predict(X_train))
    tuned_validation_metrics = calculate_metrics(
        y_validation, tuned_model.predict(X_validation)
    )

    # 검증 R²가 엄격히 개선되지 않으면 기존 alpha=1.0 Ridge를 유지합니다.
    if tuned_validation_metrics["r2"] > existing_validation_metrics["r2"]:
        final_model = tuned_model
        final_alpha = best_alpha
        final_metrics = tuned_validation_metrics
        final_training_seconds = tuned_training_seconds
        decision = "최적 alpha 적용"
    else:
        final_model = existing_model
        final_alpha = existing_alpha
        final_metrics = existing_validation_metrics
        final_training_seconds = existing_training_seconds
        decision = "기존 Ridge 유지"

    joblib.dump(final_model, MODELS_DIR / "ridge_tuned.joblib")

    comparison_rows = [
        {
            "구분": "튜닝 전 기존 Ridge",
            "alpha": existing_alpha,
            "학습 R²": existing_train_metrics["r2"],
            "검증 R²": existing_validation_metrics["r2"],
            "검증 MAE": existing_validation_metrics["mae"],
            "검증 MSE": existing_validation_metrics["mse"],
            "검증 RMSE": existing_validation_metrics["rmse"],
            "학습 소요 시간(초)": existing_training_seconds,
            "결정": "비교 기준",
        },
        {
            "구분": "GridSearchCV 선택 후보",
            "alpha": best_alpha,
            "학습 R²": tuned_train_metrics["r2"],
            "검증 R²": tuned_validation_metrics["r2"],
            "검증 MAE": tuned_validation_metrics["mae"],
            "검증 MSE": tuned_validation_metrics["mse"],
            "검증 RMSE": tuned_validation_metrics["rmse"],
            "학습 소요 시간(초)": tuned_training_seconds,
            "결정": decision,
        },
        {
            "구분": "최종 적용 모델",
            "alpha": final_alpha,
            "학습 R²": (
                tuned_train_metrics["r2"]
                if final_alpha == best_alpha and decision == "최적 alpha 적용"
                else existing_train_metrics["r2"]
            ),
            "검증 R²": final_metrics["r2"],
            "검증 MAE": final_metrics["mae"],
            "검증 MSE": final_metrics["mse"],
            "검증 RMSE": final_metrics["rmse"],
            "학습 소요 시간(초)": final_training_seconds,
            "결정": decision,
        },
    ]
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(
        COMPARISON_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # alpha는 로그 눈금으로 표시해 후보 간 간격을 보기 쉽게 합니다.
    sns.set_theme(style="whitegrid")
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.lineplot(
        data=cv_results,
        x="alpha",
        y="평균 교차검증 R²",
        marker="o",
        ax=ax,
    )
    ax.set_xscale("log")
    ax.set(
        title="Ridge alpha별 시간순 교차검증 R²",
        xlabel="alpha (로그 눈금)",
        ylabel="평균 교차검증 R²",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ridge_alpha_comparison.png", dpi=300)
    plt.close(fig)

    before_after = pd.DataFrame(
        [
            {
                "모델": "튜닝 전 Ridge",
                "검증 R²": existing_validation_metrics["r2"],
            },
            {
                "모델": "최종 적용 Ridge",
                "검증 R²": final_metrics["r2"],
            },
        ]
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=before_after, x="모델", y="검증 R²", ax=ax)
    ax.set(title="Ridge 튜닝 전후 검증 R²", xlabel="모델", ylabel="검증 R²")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "tuning_before_after.png", dpi=300)
    plt.close(fig)

    print(f"\n튜닝 전후 비교 및 적용 결정: {decision}")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))
    print(f"\n결과 저장: {TUNING_RESULTS_FILE}, {COMPARISON_FILE}")
    print(f"그래프 저장: {FIGURES_DIR}")
    print(f"최종 적용 Ridge 저장: {MODELS_DIR / 'ridge_tuned.joblib'}")
    print("2025년 최종 평가 자료는 사용하지 않았습니다.")


if __name__ == "__main__":
    main()

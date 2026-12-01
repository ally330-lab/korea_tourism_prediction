from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

import app


# 이 파일과 같은 폴더의 기존 실측 자료와 저장된 최종 모델을 사용합니다.
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "tourism_clean.csv"
MODEL_FILE = BASE_DIR / "models" / "final_model.joblib"
METADATA_FILE = BASE_DIR / "models" / "model_metadata.json"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"
HORIZONS = (1, 2, 3, 6, 12)
TARGET_YEAR = 2025


def load_evaluation_data():
    """기존 tourism_clean.csv의 구조와 2025년 평가 자료를 확인합니다."""
    data = pd.read_csv(INPUT_FILE, parse_dates=["날짜"])
    required_columns = {"국적", "날짜", "연도", "월", "관광객수"}
    if not required_columns.issubset(data.columns):
        raise ValueError(
            "tourism_clean.csv에 국적, 날짜, 연도, 월, 관광객수 열이 필요합니다."
        )
    if data.isna().any().any():
        raise ValueError("tourism_clean.csv에 결측값이 있습니다.")
    if data.duplicated().any():
        raise ValueError("tourism_clean.csv에 중복 행이 있습니다.")

    data = data.sort_values(["국적", "날짜"]).copy()
    data["연월"] = data["날짜"].dt.strftime("%Y-%m")
    if data.duplicated(["국적", "연월"]).any():
        raise ValueError("국가별 월별 자료에 중복 연월이 있습니다.")

    if data["날짜"].max() > pd.Timestamp("2025-12-01"):
        raise ValueError("평가에는 2026년 신규 자료를 사용하지 않습니다.")
    if set(data["국적"].unique()) != set(app.SUPPORTED_COUNTRIES):
        raise ValueError("평가 데이터의 국가 목록이 모델 지원 국가와 다릅니다.")

    evaluation_data = data.loc[
        data["날짜"].dt.year == TARGET_YEAR
    ].copy()
    expected_target_keys = len(app.SUPPORTED_COUNTRIES) * 12
    country_month_counts = evaluation_data.groupby("국적")["연월"].nunique()
    if (
        len(evaluation_data) != expected_target_keys
        or not country_month_counts.eq(12).all()
    ):
        raise ValueError(
            "2025년 평가 자료는 국가별 12개월, 총 120건이어야 합니다."
        )

    return data, evaluation_data


def load_final_model():
    """Ridge(alpha=10) 최종 모델을 불러오고 재학습 없이 검증합니다."""
    model, metadata = app.load_model_and_metadata(
        model_path=MODEL_FILE,
        metadata_path=METADATA_FILE,
    )
    final_estimator = model.steps[-1][1]
    if not isinstance(final_estimator, Ridge):
        raise ValueError("저장된 최종 모델이 Ridge가 아닙니다.")

    alpha = float(final_estimator.get_params()["alpha"])
    if alpha != 10.0 or metadata["모델명"] != "Ridge":
        raise ValueError(f"저장된 모델이 Ridge(alpha=10)가 아닙니다: {alpha}")
    return model, metadata


def forecast_from_cutoff(model, country_data, country, target_label, horizon):
    """기준월까지의 실측값만으로 대상월까지 매월 재귀 예측합니다."""
    target_year, target_month = map(int, target_label.split("-"))
    cutoff_label = app.shift_month_label(
        target_year,
        target_month,
        -horizon,
    )
    cutoff_year, cutoff_month = map(int, cutoff_label.split("-"))

    # 기준월까지의 과거 12개월만 뽑아 모델 입력의 시작 이력으로 사용합니다.
    history_labels = app.get_month_labels_ending(
        cutoff_year,
        cutoff_month,
        12,
    )
    history_data = country_data.loc[
        country_data["연월"].isin(history_labels)
    ].copy()
    if (
        len(history_data) != 12
        or set(history_data["연월"]) != set(history_labels)
        or (history_data["연월"] > cutoff_label).any()
    ):
        raise ValueError(
            f"{country}의 {cutoff_label}까지 연속된 12개월 실측 자료가 없습니다."
        )

    values_by_month = history_data.set_index("연월")["관광객수"]
    values = pd.to_numeric(
        values_by_month.reindex(history_labels),
        errors="coerce",
    )
    if values.isna().any():
        raise ValueError(f"{country}의 과거 관광객 수를 숫자로 읽을 수 없습니다.")

    history = [float(value) for value in values.tolist()]
    if any(not np.isfinite(value) or value < 0 for value in history):
        raise ValueError(f"{country}의 과거 관광객 수가 올바르지 않습니다.")

    # 기준월 다음 달부터 대상월까지 실제 자료 대신 직전 예측값을 이어 씁니다.
    prediction = None
    for step in range(1, horizon + 1):
        forecast_label = app.shift_month_label(
            cutoff_year,
            cutoff_month,
            step,
        )
        forecast_year, forecast_month = map(int, forecast_label.split("-"))
        prediction = app.predict_tourist_count(
            model,
            country,
            forecast_year,
            forecast_month,
            history,
        )
        # 소수 예측값은 반올림하지 않고 다음 달 입력 이력에 그대로 추가합니다.
        history = history[1:] + [prediction]

    return cutoff_label, float(prediction)


def calculate_metrics(actual, predicted):
    """음수 예측을 0으로 제한한 뒤 회귀 지표를 계산합니다."""
    predicted = np.clip(np.asarray(predicted, dtype=float), 0, None)
    actual = np.asarray(actual, dtype=float)
    mse = mean_squared_error(actual, predicted)
    return {
        "R²": float(r2_score(actual, predicted)),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "평가 데이터 개수": int(len(actual)),
    }


def main():
    data, evaluation_data = load_evaluation_data()
    model, metadata = load_final_model()
    prediction_rows = []

    # 각 예측 기간은 동일한 2025년 120개 평가 관측값을 사용합니다.
    for horizon in HORIZONS:
        for country in app.SUPPORTED_COUNTRIES:
            country_data = data.loc[data["국적"] == country].copy()
            for target_row in evaluation_data.loc[
                evaluation_data["국적"] == country
            ].itertuples(index=False):
                target_date = target_row.날짜
                target_label = target_date.strftime("%Y-%m")

                # 실제 대상값은 예측이 끝난 뒤 오차 계산에만 사용합니다.
                cutoff_label, prediction = forecast_from_cutoff(
                    model,
                    country_data,
                    country,
                    target_label,
                    horizon,
                )
                actual = float(target_row.관광객수)
                prediction_rows.append(
                    {
                        "예측 기간(개월)": horizon,
                        "국적": country,
                        "날짜": target_date,
                        "기준 실제 월": cutoff_label,
                        "예측 단계 수": horizon,
                        "실제 관광객수": actual,
                        "예측 관광객수": prediction,
                        "예측 오차": prediction - actual,
                    }
                )

    predictions = pd.DataFrame(prediction_rows).sort_values(
        ["예측 기간(개월)", "국적", "날짜"]
    ).reset_index(drop=True)
    expected_rows_per_horizon = len(app.SUPPORTED_COUNTRIES) * 12
    row_counts = predictions.groupby("예측 기간(개월)").size()
    if not row_counts.eq(expected_rows_per_horizon).all():
        raise ValueError("모든 예측 기간에 동일한 120건이 평가되지 않았습니다.")

    # 전체 국가를 합친 성능과 별도로 3개월 예측의 국가별 성능을 계산합니다.
    metric_rows = []
    for horizon in HORIZONS:
        horizon_data = predictions.loc[
            predictions["예측 기간(개월)"] == horizon
        ]
        metrics = calculate_metrics(
            horizon_data["실제 관광객수"],
            horizon_data["예측 관광객수"],
        )
        metric_rows.append(
            {
                "예측 기간(개월)": horizon,
                **metrics,
            }
        )
    recursive_metrics = pd.DataFrame(metric_rows)

    three_month_data = predictions.loc[
        predictions["예측 기간(개월)"] == 3
    ]
    country_metric_rows = []
    for country, country_data in three_month_data.groupby("국적"):
        country_metric_rows.append(
            {
                "예측 기간(개월)": 3,
                "국적": country,
                "평가 데이터 개수": len(country_data),
                "R²": float(
                    r2_score(
                        country_data["실제 관광객수"],
                        country_data["예측 관광객수"],
                    )
                ),
                "MAE": float(
                    mean_absolute_error(
                        country_data["실제 관광객수"],
                        country_data["예측 관광객수"],
                    )
                ),
            }
        )
    country_metrics = pd.DataFrame(country_metric_rows).sort_values("국적")

    one_month_r2 = float(
        recursive_metrics.loc[
            recursive_metrics["예측 기간(개월)"] == 1,
            "R²",
        ].iloc[0]
    )
    saved_final_r2 = float(metadata["최종 평가 성능"]["r2"])
    one_month_matches = bool(
        np.isclose(one_month_r2, saved_final_r2, rtol=0, atol=1e-10)
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    recursive_metrics.to_csv(
        RESULTS_DIR / "recursive_evaluation.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predictions.to_csv(
        RESULTS_DIR / "recursive_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    country_metrics.to_csv(
        RESULTS_DIR / "recursive_country_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 그래프의 한글 글꼴과 음수 기호 표시를 설정합니다.
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        recursive_metrics["예측 기간(개월)"],
        recursive_metrics["R²"],
        marker="o",
    )
    ax.set(
        title="예측 기간별 재귀 예측 R²",
        xlabel="예측 기간(개월)",
        ylabel="R²",
        xticks=list(HORIZONS),
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "recursive_r2_comparison.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        recursive_metrics["예측 기간(개월)"],
        recursive_metrics["MAE"],
        marker="o",
        color="darkorange",
    )
    ax.set(
        title="예측 기간별 재귀 예측 MAE",
        xlabel="예측 기간(개월)",
        ylabel="MAE",
        xticks=list(HORIZONS),
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "recursive_mae_comparison.png", dpi=300)
    plt.close(fig)

    print(f"평가 데이터: {INPUT_FILE.name}, 2025년 1~12월")
    print(f"대상 국가·지역: {len(app.SUPPORTED_COUNTRIES)}개")
    print("\n예측 기간별 재귀 평가 결과:")
    print(
        recursive_metrics.to_string(
            index=False,
            float_format=lambda value: f"{value:,.4f}",
        )
    )
    print(
        "\n1개월 후 R²와 기존 최종 평가 R² "
        f"({saved_final_r2:.4f}) 일치 여부: "
        f"{'일치' if one_month_matches else '불일치'}"
    )
    print(
        "\n3개월 후 국가별 성능 "
        "(국가별 R²는 국가별 관광객 규모 차이에 영향을 받을 수 있습니다):"
    )
    print(
        country_metrics.to_string(
            index=False,
            float_format=lambda value: f"{value:,.4f}",
        )
    )
    print("\n기준 실제 월 이후의 예측 과정에는 해당 기간의 실제값을 사용하지 않았습니다.")
    print(f"\n평가 결과 저장: {RESULTS_DIR}")
    print(f"그래프 저장: {FIGURES_DIR}")


if __name__ == "__main__":
    main()

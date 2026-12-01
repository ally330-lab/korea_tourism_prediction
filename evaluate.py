import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from train import FEATURE_COLUMNS, TARGET_COLUMN


# 이 파일과 같은 폴더의 데이터와 튜닝 완료 모델을 읽고 최종 결과를 저장합니다.
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "tourism_features.csv"
TUNED_MODEL_FILE = BASE_DIR / "models" / "ridge_tuned.joblib"
FINAL_MODEL_FILE = BASE_DIR / "models" / "final_model.joblib"
TUNING_RESULTS_FILE = BASE_DIR / "results" / "tuning_results.csv"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"
METADATA_FILE = BASE_DIR / "models" / "model_metadata.json"


def calculate_metrics(actual, predicted):
    """예측값을 0 이상으로 제한하고 회귀 평가 지표를 계산합니다."""
    predicted = np.clip(np.asarray(predicted), 0, None)
    mse = mean_squared_error(actual, predicted)
    return {
        "r2": float(r2_score(actual, predicted)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
    }


def main():
    # 날짜 열은 데이터 구간을 나누는 데만 사용하고 입력 변수에서 제외합니다.
    data = pd.read_csv(INPUT_FILE, parse_dates=["날짜"])
    train_data = data.loc[
        data["날짜"].between("2011-01-01", "2023-12-31")
    ].copy()
    validation_data = data.loc[
        data["날짜"].between("2024-01-01", "2024-12-31")
    ].copy()
    final_data = data.loc[
        data["날짜"].between("2025-01-01", "2025-12-31")
    ].copy()

    expected_counts = (1560, 120, 120)
    actual_counts = (len(train_data), len(validation_data), len(final_data))
    if actual_counts != expected_counts:
        raise ValueError(
            "데이터 분리 건수가 예상과 다릅니다. "
            f"학습·검증·최종 평가: {actual_counts}"
        )

    if not TUNED_MODEL_FILE.exists():
        raise FileNotFoundError(f"튜닝 완료 모델을 찾을 수 없습니다: {TUNED_MODEL_FILE}")
    if not TUNING_RESULTS_FILE.exists():
        raise FileNotFoundError(
            f"교차검증 결과 파일을 찾을 수 없습니다: {TUNING_RESULTS_FILE}"
        )

    # 튜닝 완료 Pipeline을 불러오기만 하며 이 단계에서는 재학습하지 않습니다.
    model = joblib.load(TUNED_MODEL_FILE)
    model_alpha = float(model.steps[-1][1].get_params()["alpha"])
    if model_alpha != 10.0:
        raise ValueError(f"저장된 Ridge alpha가 10이 아닙니다: {model_alpha}")

    if list(model.feature_names_in_) != FEATURE_COLUMNS:
        raise ValueError("저장된 모델의 입력 변수명 또는 순서가 예상과 다릅니다.")

    X_validation = validation_data[FEATURE_COLUMNS]
    y_validation = validation_data[TARGET_COLUMN]
    X_final = final_data[FEATURE_COLUMNS]
    y_final = final_data[TARGET_COLUMN]

    # 튜닝 전 검증 성능도 같은 불러온 모델로 계산해 최종 성능과 비교합니다.
    validation_predictions = np.clip(model.predict(X_validation), 0, None)
    validation_metrics = calculate_metrics(y_validation, validation_predictions)

    # 2025년은 최종 평가에만 사용하며, 실제 한 달 전 통계 기반으로 각 월을 예측합니다.
    final_predictions = np.clip(model.predict(X_final), 0, None)
    final_metrics = calculate_metrics(y_final, final_predictions)

    # 비교 기준은 lag_1을 그대로 사용하며 역시 음수 예측을 0으로 제한합니다.
    baseline_final_predictions = np.clip(final_data["lag_1"].to_numpy(), 0, None)
    baseline_final_metrics = calculate_metrics(y_final, baseline_final_predictions)

    country_results = []
    for country in sorted(final_data["국적"].unique()):
        country_mask = final_data["국적"].eq(country).to_numpy()
        country_actual = y_final.to_numpy()[country_mask]
        country_predictions = final_predictions[country_mask]
        country_results.append(
            {
                "국적": country,
                "평가 건수": int(country_mask.sum()),
                "최종 평가 R²": float(
                    r2_score(country_actual, country_predictions)
                ),
                "최종 평가 MAE": float(
                    mean_absolute_error(country_actual, country_predictions)
                ),
            }
        )
    country_metrics = pd.DataFrame(country_results)

    final_evaluation = pd.DataFrame(
        [
            {
                "평가 구분": "검증",
                "모델": "Ridge (alpha=10)",
                "데이터 건수": len(validation_data),
                "R²": validation_metrics["r2"],
                "MAE": validation_metrics["mae"],
                "MSE": validation_metrics["mse"],
                "RMSE": validation_metrics["rmse"],
            },
            {
                "평가 구분": "최종 평가",
                "모델": "Ridge (alpha=10)",
                "데이터 건수": len(final_data),
                "R²": final_metrics["r2"],
                "MAE": final_metrics["mae"],
                "MSE": final_metrics["mse"],
                "RMSE": final_metrics["rmse"],
            },
            {
                "평가 구분": "최종 평가",
                "모델": "단순 기준 모델 (lag_1)",
                "데이터 건수": len(final_data),
                "R²": baseline_final_metrics["r2"],
                "MAE": baseline_final_metrics["mae"],
                "MSE": baseline_final_metrics["mse"],
                "RMSE": baseline_final_metrics["rmse"],
            },
        ]
    )

    predictions_table = final_data[["국적", "날짜", TARGET_COLUMN]].copy()
    predictions_table = predictions_table.rename(
        columns={TARGET_COLUMN: "실제 관광객수"}
    )
    predictions_table["예측 관광객수"] = final_predictions
    predictions_table["단순 기준 예측 관광객수"] = baseline_final_predictions
    predictions_table["예측 오차"] = (
        predictions_table["예측 관광객수"] - predictions_table["실제 관광객수"]
    )
    predictions_table = predictions_table.sort_values(
        ["국적", "날짜"]
    ).reset_index(drop=True)

    # 튜닝 때 저장한 alpha=10의 교차검증 평균 R²를 메타데이터에 기록합니다.
    tuning_results = pd.read_csv(TUNING_RESULTS_FILE, encoding="utf-8-sig")
    selected_cv_result = tuning_results.loc[tuning_results["alpha"] == model_alpha]
    if len(selected_cv_result) != 1:
        raise ValueError("alpha=10의 교차검증 결과를 하나 찾지 못했습니다.")
    mean_cv_r2 = float(selected_cv_result.iloc[0]["평균 교차검증 R²"])

    supported_countries = sorted(train_data["국적"].drop_duplicates().tolist())
    metadata = {
        "모델명": "Ridge",
        "최적 하이퍼파라미터": {"alpha": model_alpha},
        "입력 변수명 및 순서": FEATURE_COLUMNS,
        "지원 국가 및 지역": supported_countries,
        "학습 기간": {
            "시작": "2011-01",
            "종료": "2023-12",
            "데이터 건수": len(train_data),
        },
        "검증 기간": {
            "시작": "2024-01",
            "종료": "2024-12",
            "데이터 건수": len(validation_data),
        },
        "최종 평가 기간": {
            "시작": "2025-01",
            "종료": "2025-12",
            "데이터 건수": len(final_data),
        },
        "교차검증 성능": {
            "방법": "GridSearchCV, 월별 그룹 시간순 교차검증",
            "fold 수": 3,
            "alpha": model_alpha,
            "평균 교차검증 R²": mean_cv_r2,
        },
        "검증 성능": validation_metrics,
        "최종 평가 성능": final_metrics,
        "적용 조건": (
            "직전 월까지의 실제 관광객 통계가 공개된 이후, "
            "한 달 단위로 예측합니다."
        ),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    final_evaluation.to_csv(
        RESULTS_DIR / "final_evaluation.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predictions_table.to_csv(
        RESULTS_DIR / "final_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    country_metrics.to_csv(
        RESULTS_DIR / "final_country_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 최종 평가에 사용한 Pipeline을 다시 학습하지 않고 그대로 저장합니다.
    joblib.dump(model, FINAL_MODEL_FILE)
    METADATA_FILE.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 세 그래프 모두 한글 글꼴과 마이너스 기호 설정을 적용합니다.
    sns.set_theme(style="whitegrid")
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(8, 8))
    sns.scatterplot(
        x=y_final,
        y=final_predictions,
        alpha=0.7,
        ax=ax,
    )
    plot_min = min(float(y_final.min()), float(final_predictions.min()))
    plot_max = max(float(y_final.max()), float(final_predictions.max()))
    ax.plot([plot_min, plot_max], [plot_min, plot_max], "r--", label="완벽한 예측")
    ax.set(
        title="2025년 실제 관광객 수와 예측 관광객 수",
        xlabel="실제 관광객 수",
        ylabel="예측 관광객 수",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "final_actual_vs_predicted.png", dpi=300)
    plt.close(fig)

    monthly_comparison = predictions_table.assign(
        월=predictions_table["날짜"].dt.month
    ).groupby("월", as_index=False)[
        ["실제 관광객수", "예측 관광객수"]
    ].sum()
    monthly_comparison = monthly_comparison.melt(
        id_vars="월",
        var_name="구분",
        value_name="관광객 수",
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(
        data=monthly_comparison,
        x="월",
        y="관광객 수",
        hue="구분",
        marker="o",
        ax=ax,
    )
    ax.set(
        title="2025년 월별 실제·예측 관광객 수 합계",
        xlabel="월",
        ylabel="관광객 수 합계",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "final_monthly_actual_vs_predicted.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=country_metrics.sort_values("최종 평가 MAE", ascending=False),
        x="최종 평가 MAE",
        y="국적",
        color="steelblue",
        ax=ax,
    )
    ax.set(
        title="국가별 2025년 최종 평가 MAE",
        xlabel="MAE",
        ylabel="국적",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "final_country_mae.png", dpi=300)
    plt.close(fig)

    print("\n최종 평가 Ridge 성능:")
    print(final_evaluation.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print("\n국가별 최종 평가 R² 및 MAE:")
    print(country_metrics.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print(
        "\n최종 평가 R²가 0.8을 초과합니다."
        if final_metrics["r2"] > 0.8
        else "\n최종 평가 R²가 0.8을 초과하지 않습니다."
    )
    print(f"\n최종 모델 복사본: {FINAL_MODEL_FILE}")
    print(f"모델 메타데이터: {METADATA_FILE}")
    print("모델 재학습 없이 최종 평가를 완료했습니다.")


if __name__ == "__main__":
    main()

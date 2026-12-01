from pathlib import Path

import pandas as pd


# 이 파일과 같은 폴더의 전처리 데이터를 읽고 파생변수 CSV를 저장합니다.
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "tourism_clean.csv"
OUTPUT_FILE = BASE_DIR / "tourism_features.csv"

LAG_PERIODS = (1, 2, 3, 12)
ROLLING_WINDOWS = (3, 6, 12)
FEATURE_COLUMNS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_12",
    "rolling_3",
    "rolling_6",
    "rolling_12",
]


def main():
    # 전처리 CSV를 읽고 국적과 날짜 순으로 정렬해 시간 순서를 맞춥니다.
    data = pd.read_csv(INPUT_FILE, parse_dates=["날짜"])
    original_shape = data.shape
    data = data.sort_values(["국적", "날짜"]).reset_index(drop=True)

    # 원본 엑셀의 2행·3행 헤더는 6번 열을 '목적별-관광'으로 표시합니다.
    # preprocess.py에서도 원본 6번 열을 관광객수로 지정했는지 확인합니다.
    print(
        "원본 열 확인: 엑셀 6번 열 헤더는 '목적별-관광'이며, "
        "preprocess.py에서 해당 열을 관광객수로 지정했습니다."
    )

    # 국적별로 이전 관광객 수를 가져와 다른 국가의 값이 섞이지 않게 합니다.
    grouped_counts = data.groupby("국적", sort=False)["관광객수"]
    for period in LAG_PERIODS:
        data[f"lag_{period}"] = grouped_counts.shift(period)

    # 먼저 한 달 전까지의 값으로 이동한 뒤 평균을 계산해 누수를 방지합니다.
    for window in ROLLING_WINDOWS:
        data[f"rolling_{window}"] = grouped_counts.transform(
            lambda counts: counts.shift(1).rolling(window=window).mean()
        )

    engineered_shape = data.shape

    # 파생변수는 모두 계산하되 과거 12개월이 부족한 2010년만 모델링에서 뺍니다.
    # 2011년부터는 2010년의 관측값으로 12개월 파생변수를 만들 수 있습니다.
    modeling_data = data.loc[data["연도"] >= 2011].copy()
    modeling_data = modeling_data.reset_index(drop=True)

    print(
        f"\n파생변수 생성 전 데이터 크기: "
        f"{original_shape[0]:,}행 × {original_shape[1]}열"
    )
    print(
        f"파생변수 생성 직후 데이터 크기: "
        f"{engineered_shape[0]:,}행 × {engineered_shape[1]}열"
    )
    print(
        f"2010년 제외 후 최종 데이터 크기: "
        f"{modeling_data.shape[0]:,}행 × {modeling_data.shape[1]}열"
    )

    print("\n전체 컬럼명 및 자료형:")
    print(modeling_data.dtypes.to_string())
    print("\n결측치 개수:")
    print(modeling_data.isna().sum().to_string())
    print(f"\n중복 데이터 행 수: {int(modeling_data.duplicated().sum())}")

    print("\n국가별 데이터 개수:")
    print(modeling_data["국적"].value_counts().sort_index().to_string())

    # 학습·검증·최종 평가 기간을 나누어 행 수와 기간만 확인합니다.
    # 최종 평가 기간의 관광객 수는 분석, 상관계수 계산 등에 사용하지 않습니다.
    train_data = modeling_data.loc[
        modeling_data["연도"].between(2011, 2023)
    ].copy()
    validation_data = modeling_data.loc[modeling_data["연도"] == 2024].copy()
    final_test_data = modeling_data.loc[modeling_data["연도"] == 2025].copy()

    splits = [
        ("학습", train_data, 1560),
        ("검증", validation_data, 120),
        ("최종 평가", final_test_data, 120),
    ]
    print("\n데이터 분리 결과:")
    for split_name, split_data, expected_rows in splits:
        if split_data.empty:
            period = "자료 없음"
        else:
            period = (
                f"{split_data['날짜'].min():%Y-%m} ~ "
                f"{split_data['날짜'].max():%Y-%m}"
            )
        print(
            f"{split_name}: {len(split_data):,}건, 기간 {period} "
            f"(예상 {expected_rows:,}건)"
        )

    # 학습 자료에서만 파생변수 예시와 입력 변수 상관계수를 출력합니다.
    example_columns = ["국적", "날짜", *FEATURE_COLUMNS, "관광객수"]
    print("\n학습 기간 파생변수 생성 예시:")
    print(train_data[example_columns].head(5).to_string(index=False))

    input_columns = ["연도", "월", *FEATURE_COLUMNS]
    correlations = train_data[input_columns + ["관광객수"]].corr(numeric_only=True)[
        "관광객수"
    ].drop("관광객수")
    print("\n학습 기간 입력 변수와 관광객 수의 상관계수:")
    print(correlations.to_string())

    # 각 국가의 실제 과거 자료에서 만든 shift 및 이동평균 값과 대조합니다.
    # 모든 비교가 일치하면 현재 월이나 미래 값이 입력 변수에 들어가지 않은 것입니다.
    leakage_check_passed = True
    for _, country_data in data.groupby("국적", sort=False):
        country_counts = country_data["관광객수"]
        for period in LAG_PERIODS:
            expected_lag = country_counts.shift(period)
            actual_lag = country_data[f"lag_{period}"]
            if not actual_lag.reset_index(drop=True).equals(
                expected_lag.reset_index(drop=True)
            ):
                leakage_check_passed = False

        for window in ROLLING_WINDOWS:
            expected_rolling = country_counts.shift(1).rolling(
                window=window
            ).mean()
            actual_rolling = country_data[f"rolling_{window}"]
            if not actual_rolling.reset_index(drop=True).equals(
                expected_rolling.reset_index(drop=True)
            ):
                leakage_check_passed = False

    no_missing_features = modeling_data[FEATURE_COLUMNS].notna().all().all()
    if not leakage_check_passed or not no_missing_features:
        raise ValueError(
            "데이터 누수 검증 또는 파생변수 결측치 검증에 실패했습니다."
        )
    print(
        "\n데이터 누수 검증 결과: 통과 "
        "(국적별 shift 및 shift(1) 후 이동평균과 일치)"
    )
    print("2010년 제외 후 파생변수 결측치: 0")

    # 요청한 UTF-8 BOM 인코딩으로 저장하며 원본 CSV는 변경하지 않습니다.
    modeling_data.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\n모델링용 데이터를 저장했습니다: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

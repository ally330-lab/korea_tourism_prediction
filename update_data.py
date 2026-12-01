from pathlib import Path

import pandas as pd


# 이 스크립트와 같은 폴더의 2026년 엑셀과 기존 CSV를 읽습니다.
BASE_DIR = Path(__file__).resolve().parent
NEW_EXCEL_FILE = BASE_DIR / "tourism_2026.xls"
EXISTING_CSV_FILE = BASE_DIR / "tourism_clean.csv"
OUTPUT_CSV_FILE = BASE_DIR / "tourism_updated.csv"

# 기존 전처리와 동일한 국가 및 지역만 사용합니다.
TARGET_COUNTRIES = [
    "일본",
    "중국",
    "대만",
    "미국",
    "홍콩",
    "태국",
    "베트남",
    "필리핀",
    "말레이시아",
    "싱가포르",
]
OUTPUT_COLUMNS = ["국적", "날짜", "연도", "월", "관광객수"]


def load_2026_data():
    """기존 preprocess.py의 열 위치와 헤더 기준으로 신규 월별 자료를 읽습니다."""
    original = pd.read_excel(
        NEW_EXCEL_FILE,
        sheet_name="Sheet1",
        header=None,
        engine="xlrd",
    )
    print(
        f"2026년 엑셀 원본 크기: "
        f"{original.shape[0]:,}행 × {original.shape[1]}열"
    )

    # 원본 두 단계 헤더로 6번 열이 관광 목적 입국 인원인지 확인합니다.
    purpose_header = str(original.iat[1, 6]).strip()
    tourism_header = str(original.iat[2, 6]).strip()
    print(
        f"선택 열 확인: 6번 열 헤더 '{purpose_header} - {tourism_header}'"
    )
    if purpose_header != "목적별" or tourism_header != "관광":
        raise ValueError(
            "엑셀 6번 열이 관광 목적 입국 인원인지 확인할 수 없습니다."
        )

    # 네 번째 행부터 국적(0), 연월(1), 관광 목적 인원(6)만 가져옵니다.
    data = original.iloc[3:, [0, 1, 6]].copy()
    data.columns = ["국적", "연월", "관광객수"]

    # 국가명 사이의 공백을 제거하고 지정한 10개 국가만 남깁니다.
    data["국적"] = data["국적"].astype("string").str.replace(
        r"\s+", "", regex=True
    )
    data = data.loc[data["국적"].isin(TARGET_COUNTRIES)].copy()

    # '2026년 01월' 형식의 값에서 연도와 월을 읽어 날짜를 만듭니다.
    date_parts = data["연월"].astype("string").str.extract(
        r"(?P<연도>\d{4})\D+(?P<월>\d{1,2})"
    )
    data["날짜"] = pd.to_datetime(
        date_parts["연도"] + "-" + date_parts["월"].str.zfill(2),
        format="%Y-%m",
        errors="coerce",
    )
    subtotal_rows = int(data["날짜"].isna().sum())

    # 날짜가 있는 월별 관광 자료의 인원은 숫자이며 0도 정상 관측값입니다.
    data["관광객수"] = pd.to_numeric(data["관광객수"], errors="coerce")
    invalid_count_rows = int(
        (data["날짜"].notna() & data["관광객수"].isna()).sum()
    )
    if invalid_count_rows:
        raise ValueError(
            f"월별 자료 중 관광객 수를 숫자로 읽지 못한 행이 "
            f"{invalid_count_rows}건 있습니다."
        )

    data = data.loc[data["날짜"].notna()].copy()
    non_2026_rows = int(data["날짜"].dt.year.ne(2026).sum())
    data = data.loc[data["날짜"].dt.year == 2026].copy()

    if data.empty:
        raise ValueError("2026년 월별 관광 자료를 찾지 못했습니다.")
    if (data["관광객수"] < 0).any():
        raise ValueError("관광객 수에 음수 값이 있습니다. 원본을 확인하세요.")
    if (data["관광객수"] % 1 != 0).any():
        raise ValueError("관광객 수에 정수가 아닌 값이 있습니다. 원본을 확인하세요.")

    data["관광객수"] = data["관광객수"].astype("int64")
    data["연도"] = data["날짜"].dt.year
    data["월"] = data["날짜"].dt.month
    data = data[OUTPUT_COLUMNS]
    data = data.sort_values(["국적", "날짜"]).reset_index(drop=True)

    print(f"집계행 등 날짜가 없는 행 제외: {subtotal_rows}건")
    print(f"2026년 외 날짜 제외: {non_2026_rows}건")
    print(
        f"신규 데이터 실제 수록 기간: "
        f"{data['날짜'].min():%Y-%m} ~ {data['날짜'].max():%Y-%m}"
    )
    return data


def print_data_checks(existing_data, new_data, combined_data):
    """통합 행 수, 국가별 최신일, 결측·중복 및 월 누락을 출력합니다."""
    print(f"\n기존 데이터 개수: {len(existing_data):,}건")
    print(f"신규 데이터 개수: {len(new_data):,}건")
    print(f"통합 데이터 개수: {len(combined_data):,}건")
    print(
        f"전체 데이터 기간: "
        f"{combined_data['날짜'].min():%Y-%m} ~ "
        f"{combined_data['날짜'].max():%Y-%m}"
    )

    print("\n국가별 데이터 개수 및 최신 데이터 날짜:")
    country_counts = combined_data["국적"].value_counts().reindex(
        TARGET_COUNTRIES, fill_value=0
    )
    for country in TARGET_COUNTRIES:
        country_dates = combined_data.loc[
            combined_data["국적"] == country, "날짜"
        ]
        latest_date = (
            f"{country_dates.max():%Y-%m}" if not country_dates.empty else "자료 없음"
        )
        print(
            f"{country}: {int(country_counts[country]):,}건, "
            f"최신 {latest_date}"
        )

    print("\n결측값 개수:")
    print(combined_data.isna().sum().to_string())
    print(f"\n완전 중복 행 수: {int(combined_data.duplicated().sum())}")
    print(
        "중복 국적·날짜 조합 수: "
        f"{int(combined_data.duplicated(subset=['국적', '날짜']).sum())}"
    )

    # 가장 이른 달부터 실제 마지막 수록 월까지만 연속성을 확인합니다.
    expected_months = pd.date_range(
        combined_data["날짜"].min(),
        combined_data["날짜"].max(),
        freq="MS",
    )
    print("\n국가별 월별 연속성:")
    for country in TARGET_COUNTRIES:
        country_dates = pd.DatetimeIndex(
            combined_data.loc[
                combined_data["국적"] == country, "날짜"
            ].dropna().unique()
        )
        missing_months = expected_months.difference(country_dates)
        if missing_months.empty:
            print(f"{country}: 누락 월 없음")
        else:
            labels = [month.strftime("%Y-%m") for month in missing_months]
            print(f"{country}: 누락 월 {', '.join(labels)}")


def main():
    # 기존 CSV는 읽기만 하고, 신규 통합본은 별도 파일로 저장합니다.
    existing_data = pd.read_csv(
        EXISTING_CSV_FILE,
        parse_dates=["날짜"],
    )
    if list(existing_data.columns) != OUTPUT_COLUMNS:
        raise ValueError("기존 CSV의 컬럼명 또는 순서가 예상과 다릅니다.")

    new_data = load_2026_data()
    combined_data = pd.concat(
        [existing_data, new_data],
        ignore_index=True,
    )
    combined_data = combined_data[OUTPUT_COLUMNS]
    combined_data = combined_data.sort_values(
        ["국적", "날짜"]
    ).reset_index(drop=True)

    print_data_checks(existing_data, new_data, combined_data)

    # 월별 통계를 생성하거나 0으로 채우지 않고 실제 관측 행만 저장합니다.
    combined_data.to_csv(
        OUTPUT_CSV_FILE,
        index=False,
        encoding="utf-8-sig",
    )
    print(f"\n통합 데이터를 새 파일로 저장했습니다: {OUTPUT_CSV_FILE}")
    print("기존 tourism_clean.csv와 모델 파일은 변경하지 않았습니다.")


if __name__ == "__main__":
    main()

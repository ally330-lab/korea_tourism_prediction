from pathlib import Path

import pandas as pd


# 이 스크립트와 같은 폴더에 원본 엑셀 파일과 결과 CSV 파일을 둡니다.
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "입국 고급검색_261201082559.xls"
OUTPUT_FILE = BASE_DIR / "tourism_clean.csv"

# 분석에 사용할 국가 및 지역 목록입니다.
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

EXPECTED_START = pd.Timestamp("2010-01-01")
EXPECTED_END = pd.Timestamp("2025-12-01")
EXPECTED_ROWS = len(TARGET_COUNTRIES) * len(
    pd.date_range(EXPECTED_START, EXPECTED_END, freq="MS")
)


def main():
    # header=None으로 읽어 상단 3개 헤더 행을 포함한 원본 크기를 확인합니다.
    original = pd.read_excel(
        INPUT_FILE,
        sheet_name="Sheet1",
        header=None,
        engine="xlrd",
    )
    print(f"원본 데이터 크기: {original.shape[0]}행 × {original.shape[1]}열")

    # 4번째 행부터 국적(0), 연월(1), 관광 목적 입국 인원(6)만 가져옵니다.
    data = original.iloc[3:, [0, 1, 6]].copy()
    data.columns = ["국적", "연월", "관광객수"]

    # 국적명에 들어 있는 공백 문자를 모두 제거합니다.
    data["국적"] = data["국적"].astype("string").str.replace(
        r"\s+", "", regex=True
    )

    # 지정한 국가만 남기므로 전체, 소계, 기타 및 다른 국가 자료는 제외됩니다.
    data = data.loc[data["국적"].isin(TARGET_COUNTRIES)].copy()

    # '2010년 01월'과 같은 연월 문자열에서 연도와 월을 찾아 날짜로 변환합니다.
    date_parts = data["연월"].astype("string").str.extract(
        r"(?P<연도>\d{4})\D+(?P<월>\d{1,2})"
    )
    data["날짜"] = pd.to_datetime(
        date_parts["연도"] + "-" + date_parts["월"].str.zfill(2),
        format="%Y-%m",
        errors="coerce",
    )
    invalid_date_rows = int(data["날짜"].isna().sum())

    # 관광객 수가 숫자가 아닌 값은 결측치로 변환해 진단에 표시합니다.
    data["관광객수"] = pd.to_numeric(data["관광객수"], errors="coerce")
    invalid_value_rows = int(data["관광객수"].isna().sum())

    # 날짜가 없는 소계행은 월별 자료가 아니므로 제외합니다.
    data = data.loc[data["날짜"].notna()].copy()
    data["연도"] = data["날짜"].dt.year
    data["월"] = data["날짜"].dt.month

    # 요청한 컬럼 순서로 정리하고 국적 및 날짜 순으로 정렬합니다.
    data = data[["국적", "날짜", "연도", "월", "관광객수"]]
    data = data.sort_values(["국적", "날짜"]).reset_index(drop=True)

    # 국가별 월 자료의 누락 여부와 요청 기간 밖의 날짜를 확인합니다.
    expected_months = pd.date_range(EXPECTED_START, EXPECTED_END, freq="MS")
    missing_months = {}
    out_of_range_rows = int(
        ((data["날짜"] < EXPECTED_START) | (data["날짜"] > EXPECTED_END)).sum()
    )
    for country in TARGET_COUNTRIES:
        country_dates = pd.DatetimeIndex(
            data.loc[data["국적"] == country, "날짜"].dropna().unique()
        )
        missing_months[country] = expected_months.difference(country_dates)

    # 정확히 같은 행과 같은 국적·날짜 조합이 반복되는지 각각 확인합니다.
    duplicate_rows = int(data.duplicated().sum())
    duplicate_country_months = int(
        data.duplicated(subset=["국적", "날짜"]).sum()
    )

    print(f"\n전처리 후 데이터 크기: {data.shape[0]}행 × {data.shape[1]}열")
    print("\n컬럼명 및 자료형:")
    print(data.dtypes.to_string())
    print("\n결측치 개수:")
    print(data.isna().sum().to_string())
    print(f"\n중복 데이터 행 수: {duplicate_rows}")
    print(f"중복 국적·날짜 조합 수: {duplicate_country_months}")
    print(f"날짜 변환 실패 행 수(소계 등): {invalid_date_rows}")
    print(f"관광객 수 변환 실패 또는 결측 행 수: {invalid_value_rows}")
    print(f"요청 기간 밖의 날짜 행 수: {out_of_range_rows}")

    print("\n국가별 데이터 개수:")
    country_counts = data["국적"].value_counts().reindex(
        TARGET_COUNTRIES, fill_value=0
    )
    print(country_counts.to_string())

    print("\n국가별 누락 월:")
    for country, months in missing_months.items():
        month_labels = [month.strftime("%Y-%m") for month in months]
        if month_labels:
            print(f"{country}: {', '.join(month_labels)}")
        else:
            print(f"{country}: 없음")

    print("\n관광객 수 기초 통계량:")
    print(data["관광객수"].describe().to_string())

    if data.shape != (EXPECTED_ROWS, 5):
        print(
            f"\n예상 크기({EXPECTED_ROWS}행 × 5열)와 다릅니다. "
            f"행 차이: {data.shape[0] - EXPECTED_ROWS:+d}"
        )
        print(
            "원인 확인을 위해 위의 날짜/숫자 변환 실패, 결측치, 중복 자료, "
            "국가별 데이터 개수, 누락 월 및 기간 밖 날짜 진단을 확인하세요."
        )
    else:
        print(f"\n예상 크기({EXPECTED_ROWS}행 × 5열)와 일치합니다.")

    # 원본 엑셀은 변경하지 않고 UTF-8 BOM 인코딩 CSV로 저장합니다.
    data.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\n전처리 데이터를 저장했습니다: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

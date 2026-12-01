from pathlib import Path

import pandas as pd


# KOSIS에서 받은 원본과 검증된 실행용 CSV의 경로입니다.
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "kosis_history.xlsx"
UPDATED_FILE = BASE_DIR / "tourism_updated.csv"
OUTPUT_FILE = BASE_DIR / "forecast_history.csv"
SHEET_NAME = "데이터"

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
EXPECTED_MONTHS = pd.date_range("2025-10-01", "2026-09-01", freq="MS")


def load_kosis_data():
    """KOSIS의 넓은 표를 국가별·월별 5개 열 형태로 바꿉니다."""
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(f"KOSIS 원본 파일을 찾을 수 없습니다: {INPUT_FILE}")

    workbook = pd.ExcelFile(INPUT_FILE, engine="openpyxl")
    if SHEET_NAME not in workbook.sheet_names:
        raise ValueError(
            f"원본 Excel에 '{SHEET_NAME}' 시트가 없습니다. "
            f"시트 목록: {workbook.sheet_names}"
        )

    raw = pd.read_excel(
        workbook,
        sheet_name=SHEET_NAME,
        header=None,
        dtype=object,
    )
    print(
        f"원본 파일: {INPUT_FILE.name} ({INPUT_FILE.suffix}), "
        f"시트: {SHEET_NAME}, 크기: {raw.shape[0]}행 × {raw.shape[1]}열"
    )

    if raw.shape[0] < 3 or raw.shape[1] < 3:
        raise ValueError("KOSIS 데이터 시트의 행 또는 열이 예상보다 적습니다.")
    if (
        str(raw.iat[0, 0]).strip() != "국적별(1)"
        or str(raw.iat[0, 1]).strip() != "국적별(2)"
    ):
        raise ValueError("KOSIS 데이터 시트의 국적 열 제목이 예상과 다릅니다.")

    # 첫 행의 월 제목과 둘째 행의 목적 구분을 각각 확인합니다.
    month_headers = raw.iloc[0, 2:].tolist()
    purposes = raw.iloc[1, 2:].astype("string").str.strip()
    if not purposes.eq("관광").all():
        raise ValueError("모든 월 열의 입국 목적이 '관광'인지 확인할 수 없습니다.")

    month_dates = pd.to_datetime(
        [str(value).strip() for value in month_headers],
        format="%Y.%m",
        errors="coerce",
    )
    if month_dates.isna().any():
        raise ValueError("월 제목을 YYYY.MM 날짜 형식으로 읽을 수 없습니다.")
    if not pd.DatetimeIndex(month_dates).equals(EXPECTED_MONTHS):
        labels = [date.strftime("%Y-%m") for date in month_dates]
        raise ValueError(
            "원본 월 범위가 2025년 10월~2026년 9월과 다릅니다: "
            f"{labels}"
        )
    print(
        f"원본 수록 기간: {month_dates.min():%Y-%m} ~ "
        f"{month_dates.max():%Y-%m}; 목적: 관광"
    )

    country_rows = raw.iloc[2:].copy()
    country_rows["국적"] = (
        country_rows.iloc[:, 1].astype("string").str.strip()
    )
    country_rows = country_rows.loc[
        country_rows["국적"].isin(TARGET_COUNTRIES)
    ].copy()

    country_counts = country_rows["국적"].value_counts()
    missing_countries = sorted(
        set(TARGET_COUNTRIES) - set(country_counts.index)
    )
    duplicate_countries = country_counts[country_counts != 1]
    if missing_countries or not duplicate_countries.empty:
        raise ValueError(
            "KOSIS 원본의 국가 행이 10개국 각각 한 건씩인지 확인하세요. "
            f"누락: {missing_countries}, 중복: {duplicate_countries.to_dict()}"
        )

    records = []
    invalid_values = []
    for _, row in country_rows.iterrows():
        country = row["국적"]
        for column_index, date in enumerate(month_dates, start=2):
            value = pd.to_numeric(row.iloc[column_index], errors="coerce")
            if pd.isna(value) or value < 0 or float(value) % 1 != 0:
                invalid_values.append(
                    {
                        "국적": country,
                        "날짜": date.strftime("%Y-%m"),
                        "원본 값": row.iloc[column_index],
                    }
                )
                continue
            records.append(
                {
                    "국적": country,
                    "날짜": date,
                    "연도": int(date.year),
                    "월": int(date.month),
                    "관광객수": int(value),
                }
            )

    if invalid_values:
        print("\n숫자로 변환할 수 없거나 음수·소수인 원본 값:")
        print(pd.DataFrame(invalid_values).to_string(index=False))
        raise ValueError("KOSIS 관광객 수 자료에 잘못된 값이 있습니다.")

    data = pd.DataFrame(records, columns=OUTPUT_COLUMNS)
    data = data.sort_values(["국적", "날짜"]).reset_index(drop=True)
    return data


def validate_data(data):
    """저장 전에 행 수, 결측, 중복 및 국가별 누락 월을 확인합니다."""
    missing_count = int(data.isna().sum().sum())
    duplicate_count = int(data.duplicated().sum())
    duplicate_month_count = int(
        data.duplicated(subset=["국적", "날짜"]).sum()
    )
    country_counts = data["국적"].value_counts().reindex(
        TARGET_COUNTRIES,
        fill_value=0,
    )

    print(f"\n전체 데이터 건수: {len(data)} (예상 120)")
    print(f"결측값: {missing_count}건")
    print(
        f"중복값: {duplicate_count}건 "
        f"(중복 국적·날짜 조합 {duplicate_month_count}건)"
    )
    print("\n국가별 데이터 건수:")
    print(country_counts.to_string())

    missing_months = {}
    for country in TARGET_COUNTRIES:
        country_dates = pd.DatetimeIndex(
            data.loc[data["국적"] == country, "날짜"]
        )
        missing = EXPECTED_MONTHS.difference(country_dates)
        missing_months[country] = missing

    missing_month_count = sum(len(months) for months in missing_months.values())
    print(f"\n국가별 누락 월: {missing_month_count}건")
    for country, months in missing_months.items():
        if len(months):
            labels = [month.strftime("%Y-%m") for month in months]
            print(f"- {country}: {', '.join(labels)}")

    valid = (
        len(data) == 120
        and missing_count == 0
        and duplicate_count == 0
        and duplicate_month_count == 0
        and country_counts.eq(12).all()
        and missing_month_count == 0
    )
    if not valid:
        raise ValueError("forecast_history.csv 데이터 검증에 실패했습니다.")


def compare_with_updated_data(kosis_data):
    """같은 국가·월의 KOSIS 수치와 tourism_updated.csv를 대조합니다."""
    if not UPDATED_FILE.is_file():
        raise FileNotFoundError(
            f"비교할 기존 통합 데이터를 찾을 수 없습니다: {UPDATED_FILE}"
        )

    updated = pd.read_csv(UPDATED_FILE, parse_dates=["날짜"])
    required_columns = {"국적", "날짜", "관광객수"}
    if not required_columns.issubset(updated.columns):
        raise ValueError(
            "tourism_updated.csv에 국적, 날짜, 관광객수 열이 필요합니다."
        )

    updated = updated.loc[
        updated["국적"].isin(TARGET_COUNTRIES)
        & updated["날짜"].isin(EXPECTED_MONTHS),
        ["국적", "날짜", "관광객수"],
    ].copy()
    keys = ["국적", "날짜"]
    if updated.duplicated(subset=keys).any():
        raise ValueError(
            "tourism_updated.csv에 비교 기간의 중복 국적·날짜 자료가 있습니다."
        )

    kosis_compare = kosis_data[["국적", "날짜", "관광객수"]].rename(
        columns={"관광객수": "KOSIS 관광객수"}
    )
    updated_compare = updated.rename(
        columns={"관광객수": "tourism_updated 관광객수"}
    )
    comparison = kosis_compare.merge(
        updated_compare,
        on=keys,
        how="outer",
        indicator=True,
    )
    matches = (
        comparison["_merge"].eq("both")
        & comparison["KOSIS 관광객수"].eq(
            comparison["tourism_updated 관광객수"]
        )
    )
    mismatch_count = int((~matches).sum())
    print(
        "\n기존 tourism_updated.csv와 비교: "
        f"일치 {int(matches.sum())}건, 불일치 {mismatch_count}건"
    )

    if mismatch_count:
        mismatches = comparison.loc[
            ~matches,
            [
                "국적",
                "날짜",
                "KOSIS 관광객수",
                "tourism_updated 관광객수",
                "_merge",
            ],
        ].copy()
        mismatches["날짜"] = mismatches["날짜"].dt.strftime("%Y-%m")
        print("\n불일치 자료 (KOSIS와 tourism_updated):")
        print(mismatches.to_string(index=False))
        raise ValueError(
            "두 데이터의 값 또는 월별 자료 구성이 다릅니다. "
            "불일치 내용을 확인했으며 CSV를 저장하지 않았습니다."
        )

    if len(comparison) != 120 or len(updated) != 120:
        raise ValueError(
            "KOSIS와 tourism_updated.csv 비교 범위가 120건이 아닙니다. "
            f"KOSIS={len(kosis_data)}, tourism_updated={len(updated)}"
        )


def main():
    data = load_kosis_data()
    validate_data(data)
    compare_with_updated_data(data)

    # 두 데이터가 모두 검증된 경우에만 실행용 CSV를 새로 저장합니다.
    data.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\n검증을 통과한 실행용 데이터를 저장했습니다: {OUTPUT_FILE.name}")
    print("데이터 이용 조건을 확인하기 전까지 이 파일을 공개 저장소에 올리지 마세요.")


if __name__ == "__main__":
    main()

import json
import math
from pathlib import Path

import joblib
import pandas as pd


# 프로그램에 필요한 모델, 메타데이터, 실제 관광객 수 파일 경로입니다.
BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "models" / "final_model.joblib"
METADATA_FILE = BASE_DIR / "models" / "model_metadata.json"
UPDATED_DATA_FILE = BASE_DIR / "tourism_updated.csv"
FORECAST_HISTORY_FILE = BASE_DIR / "forecast_history.csv"
CLEAN_DATA_FILE = BASE_DIR / "tourism_clean.csv"

# 메뉴에 표시할 지원 국가 및 지역의 순서입니다.
SUPPORTED_COUNTRIES = [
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
FEATURE_COLUMNS = [
    "국적",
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


def load_model_and_metadata(model_path=MODEL_FILE, metadata_path=METADATA_FILE):
    """저장된 모델과 메타데이터를 불러오고 입력 열 순서를 확인합니다."""
    with metadata_path.open("r", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    model = joblib.load(model_path)

    metadata_features = metadata.get("입력 변수명 및 순서")
    if metadata_features != FEATURE_COLUMNS:
        raise ValueError("메타데이터의 입력 변수명 또는 순서가 모델과 다릅니다.")
    if list(model.feature_names_in_) != FEATURE_COLUMNS:
        raise ValueError("저장된 모델의 입력 변수명 또는 순서가 다릅니다.")
    if set(metadata.get("지원 국가 및 지역", [])) != set(SUPPORTED_COUNTRIES):
        raise ValueError("메타데이터의 지원 국가 목록이 프로그램과 다릅니다.")

    return model, metadata


def get_previous_month_labels(year, month):
    """예측 대상 월보다 앞선 12개월을 오래된 달부터 문자열로 반환합니다."""
    if not 2 <= year <= 9999:
        raise ValueError("연도는 2부터 9999 사이여야 합니다.")
    if not 1 <= month <= 12:
        raise ValueError("월은 1부터 12 사이여야 합니다.")

    previous_month_index = year * 12 + month - 2
    previous_year, zero_based_month = divmod(previous_month_index, 12)
    return get_month_labels_ending(
        previous_year,
        zero_based_month + 1,
        12,
    )


def get_month_labels_ending(year, month, count):
    """주어진 마지막 달을 포함해 연속된 월 이름을 오래된 순서로 만듭니다."""
    if not 1 <= year <= 9999:
        raise ValueError("연도는 1부터 9999 사이여야 합니다.")
    if not 1 <= month <= 12:
        raise ValueError("월은 1부터 12 사이여야 합니다.")

    ending_month_index = year * 12 + month - 1
    labels = []
    for months_before in range(count - 1, -1, -1):
        month_index = ending_month_index - months_before
        label_year, zero_based_month = divmod(month_index, 12)
        if label_year < 1:
            raise ValueError("예측 대상 월의 이전 12개월을 계산할 수 없습니다.")
        labels.append(f"{label_year:04d}-{zero_based_month + 1:02d}")
    return labels


def find_actual_data_files(csv_path=None):
    """사용 가능한 CSV 경로를 실제 데이터 최신순으로 반환합니다."""
    if csv_path is not None:
        path = Path(csv_path)
        return [path] if path.is_file() else []

    return [
        path
        for path in (
            UPDATED_DATA_FILE,
            FORECAST_HISTORY_FILE,
            CLEAN_DATA_FILE,
        )
        if path.is_file()
    ]


def load_forecast_history_from_csv(country, target_label, csv_path):
    """예측 대상 월보다 이전인 자료만 사용해 마지막 연속 12개월을 읽습니다."""
    data = pd.read_csv(csv_path, parse_dates=["날짜"])
    required_columns = {"국적", "날짜", "관광객수"}
    if not required_columns.issubset(data.columns):
        raise ValueError("관광객 CSV에 국적, 날짜, 관광객수 열이 필요합니다.")
    if not pd.api.types.is_datetime64_any_dtype(data["날짜"]):
        raise ValueError("관광객 CSV의 날짜 열을 날짜로 읽을 수 없습니다.")

    country_data = data.loc[
        data["국적"] == country, ["날짜", "관광객수"]
    ].copy()
    country_data["연월"] = country_data["날짜"].dt.strftime("%Y-%m")

    # 과거 시점을 예측할 때 대상 월이나 그 이후의 실제 자료를 차단합니다.
    country_data = country_data.loc[
        country_data["연월"].notna()
        & (country_data["연월"] < target_label)
    ].copy()
    if country_data.empty:
        return None

    latest_actual_label = country_data["연월"].max()
    if country_data["연월"].duplicated().any():
        return None

    latest_year, latest_month = map(int, latest_actual_label.split("-"))
    history_labels = get_month_labels_ending(
        latest_year,
        latest_month,
        12,
    )
    history_data = country_data.loc[
        country_data["연월"].isin(history_labels)
    ].copy()
    if (
        len(history_data) != 12
        or set(history_data["연월"]) != set(history_labels)
    ):
        return None

    values_by_month = history_data.set_index("연월")["관광객수"]
    values = pd.to_numeric(
        values_by_month.reindex(history_labels),
        errors="coerce",
    )
    if values.isna().any():
        return None

    actual_values = {}
    history = []
    for month_label, value in values.items():
        count = float(value)
        if (
            not math.isfinite(count)
            or count < 0
            or not count.is_integer()
        ):
            return None
        actual_values[month_label] = count
        history.append(count)

    return {
        "history": history,
        "last_actual_month": latest_actual_label,
        "actual_values": actual_values,
        "source": Path(csv_path).name,
    }


def read_non_negative_count(month_label, country=None, allow_skip=False):
    """사용자가 입력한 월간 관광객 수가 0 이상의 정수인지 확인합니다."""
    while True:
        country_label = f"{country} " if country else ""
        skip_label = " (건너뛰려면 Enter)" if allow_skip else ""
        value = input(
            f"{month_label} {country_label}실제 관광객 수{skip_label}: "
        ).strip()
        if not value and allow_skip:
            return None
        try:
            count = float(value)
        except ValueError:
            print("관광객 수는 0 이상의 정수로 입력해 주세요.")
            continue

        if (
            not math.isfinite(count)
            or count < 0
            or not count.is_integer()
        ):
            print("관광객 수는 0 이상의 정수로 입력해 주세요.")
            continue
        return int(count)


def collect_history(
    country,
    target_year,
    target_month,
    csv_path=None,
    allow_skip=False,
):
    """예측월 이전의 실제 이력을 CSV 또는 사용자 입력으로 구성합니다."""
    target_label = f"{target_year:04d}-{target_month:02d}"
    source_paths = find_actual_data_files(csv_path)

    for source_path in source_paths:
        try:
            history = load_forecast_history_from_csv(
                country,
                target_label,
                source_path,
            )
        except (
            OSError,
            pd.errors.ParserError,
            UnicodeDecodeError,
            ValueError,
        ) as error:
            print(f"CSV 자료를 사용할 수 없습니다: {error}")
            history = None

        if history is not None:
            print(
                f"{country}: {history['source']}에서 "
                f"{history['last_actual_month']}까지의 실제 자료를 사용합니다."
            )
            return history

        print(
            f"{source_path.name}: {country}의 {target_label} 이전 "
            "연속 12개월 실제 자료가 없어 다음 파일을 확인합니다."
        )
    if not source_paths:
        print(
            "tourism_updated.csv, forecast_history.csv, "
            "tourism_clean.csv를 찾을 수 없습니다."
        )

    print("마지막 실제 통계 월과 그때까지 연속된 12개월의 자료가 필요합니다.")
    if allow_skip:
        print("입력을 생략하려면 마지막 실제 통계 연도에서 Enter를 누르세요.")

    while True:
        year_value = input("마지막 실제 통계 연도(예: 2026): ").strip()
        if not year_value and allow_skip:
            print(f"{country}: 수동 입력을 생략하여 비교에서 제외합니다.")
            return None
        try:
            latest_year = int(year_value)
        except ValueError:
            print("연도를 정수로 입력해 주세요.")
            continue
        if not 2 <= latest_year <= 9999:
            print("연도는 2부터 9999 사이로 입력해 주세요.")
            continue

        while True:
            month_value = input("마지막 실제 통계 월(1~12): ").strip()
            try:
                latest_month = int(month_value)
            except ValueError:
                print("월을 정수로 입력해 주세요.")
                continue
            if not 1 <= latest_month <= 12:
                print("월은 1부터 12 사이로 입력해 주세요.")
                continue
            if (latest_year, latest_month) >= (target_year, target_month):
                print("마지막 실제 통계 월은 예측 대상 월보다 이전이어야 합니다.")
                break
            break
        if (latest_year, latest_month) < (target_year, target_month):
            break

    history_labels = get_month_labels_ending(
        latest_year,
        latest_month,
        12,
    )
    print(
        f"{country}: {latest_year}년 {latest_month}월까지 "
        "연속된 12개월의 실제 관광객 수를 오래된 달부터 입력해 주세요."
    )
    if allow_skip:
        print("입력을 생략하려면 아무 월에서나 Enter를 누르세요.")

    history = []
    actual_values = {}
    for month_label in history_labels:
        count = read_non_negative_count(
            month_label,
            country=country,
            allow_skip=allow_skip,
        )
        if count is None:
            print(f"{country}: 수동 입력이 완료되지 않아 비교에서 제외합니다.")
            return None
        history.append(float(count))
        actual_values[month_label] = float(count)

    return {
        "history": history,
        "last_actual_month": history_labels[-1],
        "actual_values": actual_values,
        "source": "사용자 직접 입력",
    }


def build_feature_row(country, year, month, history):
    """기존 feature_engineering.py와 같은 방식으로 모델 입력 한 행을 만듭니다."""
    if country not in SUPPORTED_COUNTRIES:
        raise ValueError("지원하지 않는 국가 및 지역입니다.")
    if not 2 <= year <= 9999:
        raise ValueError("연도는 2부터 9999 사이여야 합니다.")
    if not 1 <= month <= 12:
        raise ValueError("월은 1부터 12 사이여야 합니다.")
    if len(history) != 12:
        raise ValueError("직전 12개월의 관광객 수가 모두 필요합니다.")

    counts = []
    for value in history:
        try:
            count = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError("관광객 수는 0 이상의 숫자여야 합니다.") from error
        if not math.isfinite(count) or count < 0:
            raise ValueError("관광객 수는 0 이상의 숫자여야 합니다.")
        counts.append(count)

    # history는 오래된 달부터 최근 달 순이며 rolling은 예측월 직전까지만 씁니다.
    feature_values = {
        "국적": country,
        "연도": year,
        "월": month,
        "lag_1": counts[-1],
        "lag_2": counts[-2],
        "lag_3": counts[-3],
        "lag_12": counts[0],
        "rolling_3": sum(counts[-3:]) / 3,
        "rolling_6": sum(counts[-6:]) / 6,
        "rolling_12": sum(counts) / 12,
    }
    return pd.DataFrame([feature_values], columns=FEATURE_COLUMNS)


def predict_tourist_count(model, country, year, month, history):
    """재사용 가능한 입력 구성 및 한 달 관광객 수 예측 함수입니다."""
    model_input = build_feature_row(country, year, month, history)
    prediction = float(model.predict(model_input)[0])
    if not math.isfinite(prediction):
        raise ValueError("모델에서 유효한 숫자 예측값을 얻지 못했습니다.")
    return max(0.0, prediction)


def shift_month_label(year, month, offset):
    """연월에서 지정한 개월 수만큼 이동한 YYYY-MM 문자열을 반환합니다."""
    month_index = year * 12 + month - 1 + offset
    result_year, zero_based_month = divmod(month_index, 12)
    if result_year < 1:
        raise ValueError("계산한 연월이 올바르지 않습니다.")
    return f"{result_year:04d}-{zero_based_month + 1:02d}"


def forecast_to_month(
    model,
    country,
    target_year,
    target_month,
    csv_path=None,
    allow_skip=False,
):
    """실제 이력에서 시작해 대상 월까지 매월 순차적으로 예측합니다."""
    get_previous_month_labels(target_year, target_month)
    if country not in SUPPORTED_COUNTRIES:
        raise ValueError("지원하지 않는 국가 및 지역입니다.")

    history_context = collect_history(
        country,
        target_year,
        target_month,
        csv_path=csv_path,
        allow_skip=allow_skip,
    )
    if history_context is None:
        return None

    history = history_context["history"]
    predicted_values = {}
    latest_actual_year, latest_actual_month = map(
        int,
        history_context["last_actual_month"].split("-"),
    )
    next_label = shift_month_label(
        latest_actual_year,
        latest_actual_month,
        1,
    )
    target_label = f"{target_year:04d}-{target_month:02d}"
    forecast_steps = 0

    while next_label <= target_label:
        year, month = map(int, next_label.split("-"))
        prediction = predict_tourist_count(
            model,
            country,
            year,
            month,
            history,
        )
        # 중간 예측값은 반올림하지 않고 다음 달의 입력 이력에 그대로 씁니다.
        predicted_values[next_label] = prediction
        history = history[1:] + [prediction]
        forecast_steps += 1
        next_label = shift_month_label(year, month, 1)

    return {
        **history_context,
        "prediction": predicted_values[target_label],
        "predicted_values": predicted_values,
        "forecast_steps": forecast_steps,
        "target_month": target_label,
    }


def get_comparison_value(forecast, month_label):
    """증감 비교값과 그 값이 실측인지 예측인지 확인합니다."""
    if month_label in forecast["predicted_values"]:
        return forecast["predicted_values"][month_label], "예측값"
    if month_label in forecast["actual_values"]:
        return forecast["actual_values"][month_label], "실제값"
    raise ValueError(
        f"{month_label} 비교에 필요한 실제 또는 예측 자료가 없습니다."
    )


def print_forecast_guidance(forecast, metadata, target_year, target_month):
    """예측에 사용한 기준 시점과 적용상 주의사항을 안내합니다."""
    alpha = metadata["최적 하이퍼파라미터"]["alpha"]
    final_r2 = metadata["최종 평가 성능"]["r2"]
    print(f"최신 실제 데이터 기준 시점: {forecast['last_actual_month']}")
    print(f"예측 대상: {target_year}년 {target_month}월")
    print(f"순차 예측 단계 수: {forecast['forecast_steps']}개월")
    print(f"사용 모델: {metadata['모델명']}(alpha={alpha:g})")
    print("예측값은 실제 관광객 수를 보장하지 않습니다.")
    print("최신 실제 관광객 통계가 발표된 이후에 사용하는 예측입니다.")
    print("예측 대상 월 및 이후의 실제 관광객 수는 입력 변수에 사용하지 않았습니다.")
    if forecast["forecast_steps"] > 1:
        print("예측 기간이 길어질수록 예측 오차가 누적될 수 있습니다.")
    print(
        f"최종 평가 R² {final_r2:.4f}는 직전 실제 통계를 활용한 "
        "1개월 예측 성능이며, 다개월 재귀 예측 성능을 의미하지 않습니다."
    )


def calculate_change(expected_count, comparison_count):
    """예상 인원 변화, 증감률, 방향을 계산합니다."""
    change = expected_count - comparison_count
    rate = None
    if comparison_count != 0:
        rate = change / comparison_count * 100

    if change > 0:
        direction = "증가"
    elif change < 0:
        direction = "감소"
    else:
        direction = "변화 없음"

    return {
        "change": change,
        "rate": rate,
        "direction": direction,
    }


def choose_country():
    """번호 입력을 검증하고 선택한 국가 및 지역을 반환합니다."""
    print("\n지원 국가 및 지역:")
    for number, country in enumerate(SUPPORTED_COUNTRIES, start=1):
        print(f"{number}. {country}")

    while True:
        value = input("국적 번호를 선택하세요: ").strip()
        try:
            number = int(value)
        except ValueError:
            print("국가 번호를 숫자로 입력해 주세요.")
            continue
        if not 1 <= number <= len(SUPPORTED_COUNTRIES):
            print(f"국가 번호는 1부터 {len(SUPPORTED_COUNTRIES)} 사이여야 합니다.")
            continue
        return SUPPORTED_COUNTRIES[number - 1]


def read_year():
    """예측 연도를 정수로 입력받아 확인합니다."""
    while True:
        value = input("예측 대상 연도(예: 2026): ").strip()
        try:
            year = int(value)
        except ValueError:
            print("연도를 정수로 입력해 주세요.")
            continue
        if not 2 <= year <= 9999:
            print("연도는 2부터 9999 사이로 입력해 주세요.")
            continue
        return year


def read_month():
    """예측 월을 1부터 12 사이의 정수로 입력받습니다."""
    while True:
        value = input("예측 대상 월(1~12): ").strip()
        try:
            month = int(value)
        except ValueError:
            print("월을 정수로 입력해 주세요.")
            continue
        if not 1 <= month <= 12:
            print("월은 1부터 12 사이로 입력해 주세요.")
            continue
        return month


def run_prediction(model, metadata, csv_path=None):
    """기능 A: 국적과 예측 월을 입력받아 방한 관광객 수를 예측합니다."""
    country = choose_country()
    year = read_year()
    month = read_month()
    forecast = forecast_to_month(
        model,
        country,
        year,
        month,
        csv_path=csv_path,
    )
    if forecast is None:
        return

    print("\n예측 결과")
    print(f"선택한 국적: {country}")
    print(f"예상 방한 관광객 수: {round(forecast['prediction']):,}명")
    print(f"실제 데이터 출처: {forecast['source']}")
    print_forecast_guidance(forecast, metadata, year, month)


def compare_country_demand(model, year, month, csv_path=None):
    """같은 예측 월에 대한 10개 국가의 예상 관광객 수를 비교합니다."""
    predictions = []
    excluded = []

    for country in SUPPORTED_COUNTRIES:
        print(f"\n{country} 자료를 확인합니다.")
        forecast = forecast_to_month(
            model,
            country,
            year,
            month,
            csv_path=csv_path,
            allow_skip=True,
        )
        if forecast is None:
            if find_actual_data_files(csv_path):
                reason = "연속 12개월 자료 부족, 수동 입력 생략"
            else:
                reason = "CSV 파일 없음, 수동 입력 생략"
            excluded.append({"국적": country, "제외 사유": reason})
            continue

        predictions.append(
            {
                "국적": country,
                "예상 관광객 수": forecast["prediction"],
                "최신 실제 월": forecast["last_actual_month"],
                "예측 단계 수": forecast["forecast_steps"],
                "데이터 출처": forecast["source"],
            }
        )

    predictions.sort(key=lambda result: result["예상 관광객 수"], reverse=True)
    return predictions, excluded


def run_country_comparison(model, metadata, csv_path=None):
    """기능 B: 같은 연월의 국가별 관광 수요 예측을 출력합니다."""
    year = read_year()
    month = read_month()
    predictions, excluded = compare_country_demand(
        model,
        year,
        month,
        csv_path,
    )

    print(f"\n{year}년 {month}월 국가별 예상 관광객 수")
    if predictions:
        # 개별 국가와 합계에 같은 반올림값을 사용해 숫자가 일치하게 합니다.
        displayed_predictions = [
            round(result["예상 관광객 수"]) for result in predictions
        ]
        total_prediction = sum(displayed_predictions)
        for rank, result in enumerate(predictions, start=1):
            print(
                f"{rank:>2}. {result['국적']}: "
                f"{displayed_predictions[rank - 1]:,}명 "
                f"(실제 기준 {result['최신 실제 월']}, "
                f"{result['예측 단계 수']}개월 예측)"
            )
        print(f"\n비교 대상 예상 관광객 수 합계: {total_prediction:,}명")
        print(f"가장 많을 것으로 예상되는 국가: {predictions[0]['국적']}")
    else:
        print("예측에 필요한 과거 자료가 없어 비교할 국가가 없습니다.")

    if excluded:
        print("\n비교에서 제외한 국가 및 사유:")
        for result in excluded:
            print(f"- {result['국적']}: {result['제외 사유']}")

    alpha = metadata["최적 하이퍼파라미터"]["alpha"]
    print(f"\n사용 모델: {metadata['모델명']}(alpha={alpha:g})")
    if predictions and any(result["예측 단계 수"] > 1 for result in predictions):
        print("예측 기간이 길어질수록 예측 오차가 누적될 수 있습니다.")
    print("예측 대상 월 및 이후의 실제 관광객 수는 입력 변수에 사용하지 않았습니다.")
    final_r2 = metadata["최종 평가 성능"]["r2"]
    print(
        f"최종 평가 R² {final_r2:.4f}는 직전 실제 통계를 활용한 "
        "1개월 예측 성능이며, 다개월 재귀 예측 성능을 의미하지 않습니다."
    )
    print("예측 결과가 실제 관광객 수를 보장하지 않습니다.")


def run_change_prediction(model, metadata, csv_path=None):
    """기능 C: 전월 및 전년 동월 대비 예상 관광객 수 증감을 안내합니다."""
    country = choose_country()
    year = read_year()
    month = read_month()
    forecast = forecast_to_month(
        model,
        country,
        year,
        month,
        csv_path=csv_path,
    )
    if forecast is None:
        return

    raw_prediction = forecast["prediction"]
    previous_month_label = shift_month_label(year, month, -1)
    previous_year_label = shift_month_label(year, month, -12)
    previous_month_count, previous_month_source = get_comparison_value(
        forecast,
        previous_month_label,
    )
    previous_year_month_count, previous_year_source = get_comparison_value(
        forecast,
        previous_year_label,
    )

    month_change = calculate_change(raw_prediction, previous_month_count)
    year_change = calculate_change(raw_prediction, previous_year_month_count)

    def format_change(change):
        return f"{round(change):+,}명"

    def format_rate(rate):
        if rate is None:
            return "계산 불가 (비교 기준 0명)"
        if rate > 0:
            return f"+{rate:.2f}%"
        return f"{rate:.2f}%"

    print("\n관광객 수 증감 예측 결과")
    print(f"선택한 국적: {country}")
    print(f"예상 관광객 수: {round(raw_prediction):,}명")
    print(
        f"전월 기준 관광객 수 ({previous_month_label} "
        f"{previous_month_source}): {round(previous_month_count):,}명"
    )
    print(
        f"전년도 동월 기준 관광객 수 ({previous_year_label} "
        f"{previous_year_source}): {round(previous_year_month_count):,}명"
    )
    print(
        "전월 대비 예상 증감 인원: "
        f"{format_change(month_change['change'])} ({month_change['direction']})"
    )
    print(
        "전년 동월 대비 예상 증감 인원: "
        f"{format_change(year_change['change'])} ({year_change['direction']})"
    )
    print(f"전월 대비 예상 증감률: {format_rate(month_change['rate'])}")
    print(f"전년 동월 대비 예상 증감률: {format_rate(year_change['rate'])}")
    print_forecast_guidance(forecast, metadata, year, month)


def main():
    try:
        model, metadata = load_model_and_metadata()
    except FileNotFoundError as error:
        print(f"필요한 모델 파일을 찾을 수 없습니다: {error}")
        return
    except (json.JSONDecodeError, ValueError) as error:
        print(f"모델 또는 메타데이터를 확인할 수 없습니다: {error}")
        return

    while True:
        print("\n국적별 방한 외국인 관광객 수 예측 프로그램")
        print("1. 국적별 방한 관광객 수 예측")
        print("2. 국가별 관광 수요 비교")
        print("3. 관광객 수 증감률 예측")
        print("4. 프로그램 종료")
        choice = input("메뉴를 선택하세요: ").strip()

        if choice == "1":
            run_prediction(model, metadata)
        elif choice == "2":
            run_country_comparison(model, metadata)
        elif choice == "3":
            run_change_prediction(model, metadata)
        elif choice == "4":
            print("프로그램을 종료합니다.")
            return
        else:
            print("메뉴 번호 1, 2, 3 또는 4를 입력해 주세요.")


if __name__ == "__main__":
    main()

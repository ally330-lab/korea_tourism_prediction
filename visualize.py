from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import StrMethodFormatter


# 이 파일과 같은 폴더의 전처리 데이터를 읽고 그래프를 figures 폴더에 저장합니다.
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "tourism_clean.csv"
FIGURES_DIR = BASE_DIR / "figures"

# 검증 및 최종 평가 기간은 이번 탐색적 데이터 분석에서 제외합니다.
ANALYSIS_START_YEAR = 2010
ANALYSIS_END_YEAR = 2023


def main():
    # 날짜 열을 날짜 자료형으로 읽고, 요청한 분석 기간만 먼저 선택합니다.
    data = pd.read_csv(INPUT_FILE, parse_dates=["날짜"])
    analysis_data = data.loc[
        data["연도"].between(ANALYSIS_START_YEAR, ANALYSIS_END_YEAR)
    ].copy()

    # 그래프에서 한글이 깨지지 않도록 글꼴과 그래프 모양을 설정합니다.
    sns.set_theme(style="whitegrid")
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    # 그래프를 저장할 폴더가 없으면 새로 만듭니다.
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"분석 데이터 개수: {len(analysis_data):,}행")

    # 연도별로 10개 국가·지역의 관광객 수를 합산합니다.
    yearly_total = (
        analysis_data.groupby("연도", as_index=False)["관광객수"].sum()
    )
    print("\n연도별 관광객 수 합계:")
    print(yearly_total.to_string(index=False))

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.lineplot(
        data=yearly_total,
        x="연도",
        y="관광객수",
        marker="o",
        ax=ax,
    )
    ax.set(
        title="연도별 방한 관광객 수 합계 (2010~2023년)",
        xlabel="연도",
        ylabel="관광객 수",
    )
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "yearly_tourist_total.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # 국적별 월간 관광객 수의 평균을 계산하고 평균이 작은 순서로 표시합니다.
    country_average = (
        analysis_data.groupby("국적", as_index=False)["관광객수"]
        .mean()
        .sort_values("관광객수")
    )
    print("\n국적별 평균 월간 관광객 수:")
    print(country_average.to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(
        data=country_average,
        x="관광객수",
        y="국적",
        color="steelblue",
        ax=ax,
    )
    ax.set(
        title="국적별 평균 월간 관광객 수 (2010~2023년)",
        xlabel="평균 관광객 수",
        ylabel="국적",
    )
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "average_monthly_tourists_by_country.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # 각 달에 해당하는 모든 연도의 관광객 수를 모아 월별 평균을 계산합니다.
    monthly_average = (
        analysis_data.groupby("월")["관광객수"]
        .mean()
        .reindex(range(1, 13))
        .rename_axis("월")
        .reset_index(name="관광객수")
    )
    print("\n월별 평균 관광객 수:")
    print(monthly_average.to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=monthly_average,
        x="월",
        y="관광객수",
        color="cornflowerblue",
        ax=ax,
    )
    ax.set(
        title="월별 평균 관광객 수 (2010~2023년)",
        xlabel="월",
        ylabel="평균 관광객 수",
    )
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "average_tourists_by_month.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # 기간 안의 월간 관측값 분포를 확인하며, 0인 관측값도 그대로 포함합니다.
    print("\n관광객 수 기초 통계량:")
    print(analysis_data["관광객수"].describe().to_string())

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(
        data=analysis_data,
        x="관광객수",
        bins=30,
        ax=ax,
    )
    ax.set(
        title="월간 관광객 수 분포 (2010~2023년)",
        xlabel="관광객 수",
        ylabel="관측 횟수",
    )
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "monthly_tourist_count_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"\n그래프 4개를 저장했습니다: {FIGURES_DIR}")


if __name__ == "__main__":
    main()

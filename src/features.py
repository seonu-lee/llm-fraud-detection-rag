"""상태 없는 피처 + 시점 기준(point-in-time) 피처, 7-A 캐시 (01-feature-pipeline 2~5-3, 7-A단계).

여기 있는 변환은 실험 설정과 무관해서 전체 기간에 한 번 계산하고 base.parquet로 캐시한다.
(PointInTimeRobustZScore는 floor 값만 학습 구간에서 fit하고, 분할이 고정이라 캐시에 포함)
"""
import json
import os
import time

import numpy as np
import pandas as pd

from .data import DATA_DIR, TRAIN_END_DAY, load_raw_data

SECONDS_PER_HOUR = 3600
SECONDS_PER_DAY = 86400

# 시간 분할 기준으로만 쓰고 모델 입력에서는 뺄 컬럼
SPLIT_ONLY_COLS = ["Transaction_day", "Transaction_month"]

BROWSER_FAMILIES = ["samsung", "edge", "chrome", "safari", "ie", "firefox", "opera"]
BROWSER_CATEGORIES = BROWSER_FAMILIES + ["other", "Missing"]

# 같은 사용자 안에서 "기준일"(거래일 - D)이 고정되는 것을 데이터로 확인한 D 컬럼 (5-1)
D_NORM_COLS = ["D1", "D2", "D4", "D10", "D11", "D15"]

# 사용자 식별 변수: 범주형 대신 숫자형으로 입력 (고유값별 사기율 암기 완화, 6-4 입력 점검)
NUMERIC_ID_COLS = ["card1", "card2", "addr1"]


# ---------- 2~3. 시간 피처 / UID ----------

def add_time_features(df):
    """TransactionDT(초 단위 경과 시간)로 시간 파생변수를 만든다."""
    df["Transaction_hour"] = ((df["TransactionDT"] / SECONDS_PER_HOUR) % 24).astype(np.int8)
    df["Transaction_day"] = (df["TransactionDT"] / SECONDS_PER_DAY).astype(np.int16)
    df["Transaction_weekday"] = (df["Transaction_day"] % 7).astype(np.int8)
    df["Transaction_month"] = (df["Transaction_day"] / 30).astype(np.int8)
    return df


def add_uid(df):
    """card1 + card2 + addr1 조합으로 추정 사용자 ID를 만든다 (여러 사람이 섞인 그룹, 집계 키 전용)."""
    df["UID"] = (
        df["card1"].astype(str) + "_"
        + df["card2"].astype(str) + "_"
        + df["addr1"].astype(str)
    )
    return df


def add_browser_family(df, col="id_31"):
    """id_31(브라우저 + 버전)에서 버전을 뗀 브라우저 계열. 상태 없는 변환."""
    s = df[col].astype(object).str.lower()

    def to_family(v):
        if not isinstance(v, str):
            return "Missing"
        for fam in BROWSER_FAMILIES:  # 구체적인 이름부터 확인
            if v.startswith(fam) or f" {fam}" in v or (fam == "ie" and v.startswith("ie ")):
                return fam
        return "other"

    df["browser_family"] = pd.Categorical(s.map(to_family), categories=BROWSER_CATEGORIES)
    return df


# ---------- 4. 시점 기준 금액 피처 ----------

class PointInTimeRobustZScore:
    """UID별 거래금액 robust z-score를 그 거래 직전까지의 과거 거래로만 계산한다."""

    def __init__(self, group_col="UID", value_col="TransactionAmt", time_col="TransactionDT",
                 floor_ratio=0.3, min_history=3, out_col="amt_robust_zscore"):
        self.group_col = group_col
        self.value_col = value_col
        self.time_col = time_col
        self.floor_ratio = floor_ratio
        self.min_history = min_history
        self.out_col = out_col

    def fit(self, df):
        # floor 기준값만 학습 구간에서 배운다
        q1, q3 = df[self.value_col].quantile([0.25, 0.75])
        self.iqr_floor_ = (q3 - q1) * self.floor_ratio
        return self

    def transform(self, df):
        df = df.sort_values([self.time_col, "TransactionID"]).copy()
        uid = df[self.group_col]

        # 자기 거래를 빼기 위해 같은 UID 안에서 한 칸 밀기 → 첫 거래는 NaN
        prev_amt = df.groupby(self.group_col, observed=True)[self.value_col].shift(1)
        expanding = prev_amt.groupby(uid, observed=True).expanding(min_periods=self.min_history)

        def to_row_index(s):
            return s.reset_index(level=0, drop=True).reindex(df.index)

        med = to_row_index(expanding.median())
        q1 = to_row_index(expanding.quantile(0.25))
        q3 = to_row_index(expanding.quantile(0.75))

        iqr = (q3 - q1).where(lambda s: s >= self.iqr_floor_)  # floor 미만은 신뢰 불가 → NaN
        df[self.out_col] = ((df[self.value_col] - med) / (iqr / 1.349)).astype(np.float32)
        return df.sort_index()


def add_uid_history_count(df, group_col="UID", time_col="TransactionDT", out_col="uid_history_count"):
    """그 거래 직전까지 같은 그룹의 과거 거래 수 (첫 거래 = 0)."""
    order = df.sort_values([time_col, "TransactionID"]).index
    counts = df.loc[order].groupby(group_col, observed=True).cumcount()
    df[out_col] = counts.reindex(df.index).astype(np.int32)
    return df


def add_pit_amount_zscore(df, group_col="UID", value_col="TransactionAmt",
                          time_col="TransactionDT", min_history=3, out_col="amt_zscore"):
    """UID별 일반 z-score를 그 거래 직전까지의 과거 거래로만 계산한다."""
    order = df.sort_values([time_col, "TransactionID"]).index
    s = df.loc[order]

    prev_amt = s.groupby(group_col, observed=True)[value_col].shift(1)
    expanding = prev_amt.groupby(s[group_col], observed=True).expanding(min_periods=min_history)
    mean = expanding.mean().reset_index(level=0, drop=True)
    std = expanding.std().reset_index(level=0, drop=True)

    std = std.where(std > 0)  # 표준편차 0이면 계산 불가
    z = (s[value_col] - mean.reindex(s.index)) / std.reindex(s.index)
    df[out_col] = z.reindex(df.index).astype(np.float32)
    return df


def add_log_amount(df):
    """로그 금액. 트리엔 원본과 완전 중복이라 LLM 프롬프트 전용."""
    df["TransactionAmt_log"] = np.log1p(df["TransactionAmt"]).astype(np.float32)
    return df


# ---------- 5-1 ~ 5-3. D 정규화 / 좁은 UID ----------

def add_d_normalized(df, cols=D_NORM_COLS, day_col="Transaction_day"):
    """{col}_norm = 거래일 - D ("기준일"). D1 = 0은 기준일을 알 수 없어 NaN."""
    for col in cols:
        d = df[col]
        if col == "D1":
            d = d.where(d > 0)
        df[f"{col}_norm"] = (df[day_col] - d).astype(np.float32)
    return df


def add_uid_fine(df, day_col="Transaction_day"):
    """UID_fine = card1 + addr1 + D1n (D1 = 0/결측은 "D1zero"로 묶음). 분석/집계 키 전용."""
    d1n = (df[day_col] - df["D1"].where(df["D1"] > 0)).round()
    key = d1n.astype("Int64").astype(str).where(d1n.notna(), "D1zero")
    df["UID_fine"] = df["card1"].astype(str) + "_" + df["addr1"].astype(str) + "_" + key
    return df


# ---------- 7-A. 캐시 ----------

def build_base(data_dir=DATA_DIR, train_end=TRAIN_END_DAY):
    """상태 없는 변환 + 시점 기준 피처를 전체 기간에 계산한다."""
    start = time.time()
    df = load_raw_data(data_dir)
    df = add_time_features(df)
    df = add_uid(df)
    df = add_browser_family(df)

    rz = PointInTimeRobustZScore().fit(df[df["Transaction_day"] <= train_end])  # floor만 학습 구간
    df = rz.transform(df)
    df = add_uid_history_count(df)
    df = add_pit_amount_zscore(df)
    df = add_log_amount(df)

    df = add_d_normalized(df)
    df = add_uid_fine(df)
    df = add_uid_history_count(df, group_col="UID_fine", out_col="uid_history_count_fine")

    # UID/UID_fine을 만든 뒤에 숫자형으로 (키 문자열이 기존과 같게)
    for col in NUMERIC_ID_COLS:
        df[col] = pd.to_numeric(df[col].astype(str), errors="coerce").astype(np.float32)

    meta = {"train_end_day": train_end, "iqr_floor": float(rz.iqr_floor_),
            "shape": list(df.shape), "seconds": round(time.time() - start)}
    return df, meta


def load_or_build_base(feature_dir, recompute=False, data_dir=DATA_DIR):
    """feature_dir/base.parquet가 있으면 불러오고, 없거나 recompute=True면 계산 후 저장한다."""
    base_path = os.path.join(feature_dir, "base.parquet")
    meta_path = os.path.join(feature_dir, "base_meta.json")
    if os.path.exists(base_path) and not recompute:
        with open(meta_path) as f:
            return pd.read_parquet(base_path), json.load(f)

    os.makedirs(feature_dir, exist_ok=True)
    base, meta = build_base(data_dir)
    base.to_parquet(base_path, index=False)
    with open(meta_path, "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return base, meta

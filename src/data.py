"""데이터 로드와 시간 분할 (01-feature-pipeline 1~3단계)."""
import gc

import numpy as np
import pandas as pd

DATA_DIR = "/kaggle/input/competitions/ieee-fraud-detection"

# 기존 노트북 01 기준 범주형 컬럼 목록
CATEGORICAL_COLS = (
    ["ProductCD", "card1", "card2", "card3", "card4", "card5", "card6",
     "addr1", "addr2", "P_emaildomain", "R_emaildomain"]
    + [f"M{i}" for i in range(1, 10)]
    + ["DeviceType", "DeviceInfo"]
    + [f"id_{i}" for i in range(12, 39)]
)

# 시간 분할: 학습 1~120일 / 검증 121~150일 / 테스트 151~182일
TRAIN_END_DAY = 120
VALID_END_DAY = 150


def reduce_mem_usage(df):
    """숫자 컬럼을 값 범위에 맞는 더 작은 타입으로 바꿔 메모리를 줄인다.
    float은 정밀도 손실을 막기 위해 float32까지만 내린다."""
    for col in df.columns:
        col_type = df[col].dtype
        if col_type == object:
            continue
        if np.issubdtype(col_type, np.integer):
            c_min, c_max = df[col].min(), df[col].max()
            for int_type in (np.int8, np.int16, np.int32):
                if np.iinfo(int_type).min < c_min and c_max < np.iinfo(int_type).max:
                    df[col] = df[col].astype(int_type)
                    break
        elif np.issubdtype(col_type, np.floating):
            df[col] = df[col].astype(np.float32)
    return df


def load_raw_data(data_dir=DATA_DIR):
    """transaction + identity를 읽어 병합하고 has_identity를 만든다."""
    trans = reduce_mem_usage(pd.read_csv(f"{data_dir}/train_transaction.csv"))
    ident = reduce_mem_usage(pd.read_csv(f"{data_dir}/train_identity.csv"))

    # identity가 없는 거래도 보존하기 위해 left join
    df = trans.merge(ident, on="TransactionID", how="left")
    df["has_identity"] = df["TransactionID"].isin(ident["TransactionID"]).astype(np.int8)

    # 범주형: 숫자형 범주도 문자열로 바꾼 뒤 category로 (결측은 NaN 유지)
    for col in [c for c in CATEGORICAL_COLS if c in df.columns]:
        if df[col].dtype != object:
            df[col] = df[col].astype(str).where(df[col].notna(), np.nan)
        df[col] = df[col].astype("category")

    del trans, ident
    gc.collect()
    return df


def time_split(df, train_end=TRAIN_END_DAY, valid_end=VALID_END_DAY):
    """Transaction_day 기준으로 학습/검증/테스트를 나눈다."""
    train = df[df["Transaction_day"] <= train_end].copy()
    valid = df[(df["Transaction_day"] > train_end) & (df["Transaction_day"] <= valid_end)].copy()
    test = df[df["Transaction_day"] > valid_end].copy()
    return train, valid, test

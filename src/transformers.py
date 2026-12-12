"""데이터에서 배우는 변환 (01-feature-pipeline 5, 6-1~6-5, 7-B단계).

모든 클래스는 fit(학습 구간) → transform(모든 구간) 구조이고, 기준은 학습 구간으로만 정한다.
"""
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .data import CATEGORICAL_COLS
from .feature_sets import FIXED_LISTS

NUMERIC_MISSING_COLS = (
    ["dist1", "dist2"]
    + [f"D{i}" for i in range(1, 16)]
    + [f"id_{i:02d}" for i in range(1, 12)]
)
UID_COLS = ("card1", "card2", "addr1")


def _is_num_col(c, prefix):
    return c.startswith(prefix) and c[len(prefix):].isdigit()


def group_by_missing_position(df, cols, agreement=0.99):
    """결측 위치 일치율로 컬럼 그룹을 만든다.
    결측률이 높은 컬럼부터 보면서, 각 그룹의 첫 컬럼과 NaN 위치가 agreement 이상 같으면 그 그룹에 넣는다."""
    masks = df[cols].isna()
    groups = []
    for col in masks.mean().sort_values(ascending=False).index:
        for g in groups:
            if (masks[col].values == masks[g[0]].values).mean() >= agreement:
                g.append(col)
                break
        else:
            groups.append([col])
    return groups


# ---------- 5. 결측 처리 ----------

class MissingHandler:
    """범주형 결측/희귀값 정리 + 수치형 결측 그룹 플래그. 기준은 fit 데이터로만 정한다."""

    def __init__(self, cat_cols=CATEGORICAL_COLS, numeric_cols=NUMERIC_MISSING_COLS,
                 protected_cols=UID_COLS, min_count=300, agreement=0.99, min_group_size=2):
        self.cat_cols = cat_cols
        self.numeric_cols = numeric_cols
        self.protected_cols = protected_cols
        self.min_count = min_count
        self.agreement = agreement
        self.min_group_size = min_group_size

    @staticmethod
    def _to_str(s):
        return s.astype(object).where(s.notna(), "Missing").astype(str)

    def fit(self, df):
        # 1) 범주형: 남길 값 목록
        self.levels_ = {}
        for col in [c for c in self.cat_cols if c in df.columns]:
            counts = self._to_str(df[col]).value_counts()
            keep = counts.index if col in self.protected_cols else counts[counts >= self.min_count].index
            self.levels_[col] = sorted(set(keep) | {"Missing", "Other"})

        # 2) 수치형: 결측 위치가 같은 컬럼끼리 그룹
        cols = [c for c in self.numeric_cols if c in df.columns and df[c].isna().any()]
        masks = df[cols].isna()
        groups = []
        for col in masks.mean().sort_values(ascending=False).index:
            for g in groups:
                if (masks[col] == masks[g[0]]).mean() >= self.agreement:
                    g.append(col)
                    break
            else:
                groups.append([col])
        self.missing_groups_ = groups
        self.flag_groups_ = [g for g in groups if len(g) >= self.min_group_size]  # 플래그 만들 그룹
        return self

    def transform(self, df):
        df = df.copy()
        df["addr_missing"] = df["addr1"].isna().astype(np.int8)

        for i, cols in enumerate(self.flag_groups_, start=1):
            df[f"num_missing_g{i}"] = (df[cols].isna().mean(axis=1) >= 0.5).astype(np.int8)

        for col, levels in self.levels_.items():
            s = self._to_str(df[col])
            s = s.where(s.isin(levels), "Other")
            df[col] = pd.Categorical(s, categories=levels)
        return df


# ---------- 6-2, 6-3. 상관 기반 대표 컬럼 선택 ----------

class VCorrSelector:
    """결측 위치 그룹 안에서 |Spearman 상관| >= threshold인 컬럼끼리 묶고,
    묶음마다 고유값이 가장 많은 컬럼만 남긴다. 기준은 fit 데이터(학습 구간)로만 정한다."""

    def __init__(self, cols, threshold=0.75, agreement=0.99):
        self.cols = cols
        self.threshold = threshold
        self.agreement = agreement

    @staticmethod
    def _spearman(df, cols):
        sub = df[cols].dropna()  # 그룹 안 값이 다 있는 행
        ranks = sub.rank().to_numpy(dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(ranks, rowvar=False)
        corr = np.nan_to_num(np.abs(corr))  # 상수 컬럼(분산 0)은 상관 0으로
        return pd.DataFrame(corr, index=cols, columns=cols), len(sub)

    def fit(self, df):
        self.groups_ = group_by_missing_position(df, self.cols, self.agreement)
        nunique = df[self.cols].nunique()
        self.constant_cols_ = nunique[nunique <= 1].index.tolist()

        self.keep_cols_, self.rep_map_, self.pair_corr_, self.group_info_ = [], {}, {}, []
        for gi, cols in enumerate(self.groups_, start=1):
            cols = [c for c in cols if c not in self.constant_cols_]
            if not cols:
                continue
            order = sorted(cols, key=lambda c: (-nunique[c], int(c[1:])))  # 고유값 많은 순
            if len(order) == 1:
                kept, n_rows = order, len(df)
            else:
                corr, n_rows = self._spearman(df, order)
                left, kept = list(order), []
                while left:
                    seed = left[0]  # 남은 것 중 고유값 최대 → 대표
                    members = [c for c in left[1:] if corr.at[seed, c] >= self.threshold]
                    for c in members:
                        self.rep_map_[c] = seed
                        self.pair_corr_[c] = corr.at[seed, c]
                    kept.append(seed)
                    left = [c for c in left[1:] if c not in members]
            self.keep_cols_ += kept
            self.group_info_.append({"group": gi, "n_cols": len(cols), "n_keep": len(kept), "corr_rows": n_rows})

        self.keep_cols_ = sorted(self.keep_cols_, key=lambda c: int(c[1:]))
        self.drop_cols_ = sorted(set(self.cols) - set(self.keep_cols_), key=lambda c: int(c[1:]))
        return self

    def transform(self, df):
        return df.drop(columns=[c for c in self.drop_cols_ if c in df.columns])


# ---------- 6-5. LLM용 PCA ----------

def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


class VGroupPCA:
    """LLM용: 결측 위치 그룹별 PCA. 기준은 fit 데이터(학습 구간)로만 정한다.
    그룹이 다 빈 행은 PC = NaN, 일부만 빈 행은 학습 구간 중앙값으로 채운다."""

    def __init__(self, cols, variance=0.90, agreement=0.99, prefix="Vg"):
        self.cols = cols
        self.variance = variance
        self.agreement = agreement
        self.prefix = prefix

    @staticmethod
    def _present(x):
        return x.notna().any(axis=1).to_numpy()  # 그룹 값이 하나라도 있는 행

    def fit(self, df):
        self.groups_ = group_by_missing_position(df, self.cols, self.agreement)
        self.models_ = []
        for gi, cols in enumerate(self.groups_, start=1):
            x = df[cols]
            xg = signed_log1p(x[self._present(x)].astype(np.float64))
            median = xg.median()
            xg = xg.fillna(median)
            scaler = StandardScaler().fit(xg)
            pca = PCA(n_components=self.variance, svd_solver="full").fit(scaler.transform(xg))
            self.models_.append({
                "group": gi, "cols": cols, "median": median, "scaler": scaler, "pca": pca,
                "names": [f"{self.prefix}{gi}_PC{j + 1}" for j in range(pca.n_components_)],
            })
        self.pc_cols_ = [n for m in self.models_ for n in m["names"]]
        return self

    def transform(self, df):
        """PC 컬럼만 담은 DataFrame을 돌려준다."""
        out = {}
        for m in self.models_:
            x = df[m["cols"]]
            present = self._present(x)
            pcs = np.full((len(df), len(m["names"])), np.nan, dtype=np.float32)
            if present.any():
                xg = signed_log1p(x[present].astype(np.float64)).fillna(m["median"])
                pcs[present] = m["pca"].transform(m["scaler"].transform(xg))
            out.update({name: pcs[:, j] for j, name in enumerate(m["names"])})
        return pd.DataFrame(out, index=df.index)


# ---------- 7-B. FeaturePipeline ----------

class FeaturePipeline:
    """데이터에서 배우는 변환을 학습 구간으로 fit하고 모든 구간에 transform한다.

    입력은 7-A 캐시(base.parquet)를 time_split한 것.
    min_count 비교(100/300/1000)는 FeaturePipeline(min_count=...)로 다시 fit한다.
    """

    def __init__(self, min_count=300, v_thresholds=(0.75, 0.90), c_threshold=0.95,
                 pca_variance=0.90, fixed=FIXED_LISTS):
        self.min_count = min_count
        self.v_thresholds = v_thresholds
        self.c_threshold = c_threshold
        self.pca_variance = pca_variance
        self.fixed = fixed

    def fit(self, train):
        start = time.time()
        cat_cols = [c for c in CATEGORICAL_COLS if c not in self.fixed["numeric_id"]]
        self.mh_ = MissingHandler(cat_cols=cat_cols, min_count=self.min_count).fit(train)

        self.v_cols_ = [c for c in train.columns if _is_num_col(c, "V")]
        self.c_cols_ = [c for c in train.columns if _is_num_col(c, "C")]
        self.vsel_ = {t: VCorrSelector(self.v_cols_, threshold=t).fit(train) for t in self.v_thresholds}
        self.csel_ = VCorrSelector(self.c_cols_, threshold=self.c_threshold).fit(train)
        self.v_constant_ = sorted(set().union(*(s.constant_cols_ for s in self.vsel_.values())))

        pca_cols = [c for c in self.v_cols_ if c not in self.v_constant_ + self.fixed["tc_drop"]]
        self.vpca_ = VGroupPCA(pca_cols, variance=self.pca_variance).fit(train)

        self.output_cols_ = self.transform(train.head(1000)).columns.tolist()
        self.fit_seconds_ = round(time.time() - start)
        return self

    def transform(self, df):
        out = self.mh_.transform(df)
        out = out.drop(columns=[c for c in self.fixed["dup_drop"] if c in out.columns])
        return pd.concat([out, self.vpca_.transform(out)], axis=1)

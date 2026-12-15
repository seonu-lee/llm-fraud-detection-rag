"""분석으로 정한 고정 목록 + 실험별 모델 입력 컬럼 목록 (01-feature-pipeline 6-4, 6-6, 7-C단계).

고정 목록은 검증 라벨을 쓴 "결정"이라 파이프라인이 다시 계산하지 않는다. 결정 근거는 노션 진행로그 참고.
"""
import json

from .features import D_NORM_COLS, NUMERIC_ID_COLS

# 정답 / 시간순으로 증가하는 값(외삽 문제) / 분석·집계 키
MODEL_EXCLUDE_COLS = ["isFraud", "TransactionID", "TransactionDT",
                      "Transaction_day", "Transaction_month", "UID", "UID_fine"]

# 트리엔 원본(TransactionAmt)과 완전 중복 → LLM 프롬프트 전용
LLM_ONLY_COLS = ["TransactionAmt_log"]

# 6-4 시간 일관성 검사: 1~90일 학습 → 검증 구간 AUC < 0.5 (모두 원래 신호 없는 V)
TC_DROP_COLS = ["V41", "V144", "V145", "V146", "V147", "V148", "V149",
                "V152", "V155", "V156", "V166", "V322", "V331", "V332"]

# 6-6 완전 중복: addr_missing == (addr1 결측), train/valid/test 일치율 100%
DUP_DROP_COLS = ["addr_missing"]

# ⑨ 라벨 전파 분석에서 포함/제외를 비교할 사용자 식별 변수 (D1_norm = 카드 시작일, UID_fine 구성 요소)
USER_ID_COLS = NUMERIC_ID_COLS + ["D1_norm"]

FIXED_LISTS = {
    "model_exclude": MODEL_EXCLUDE_COLS,
    "llm_only": LLM_ONLY_COLS,
    "tc_drop": TC_DROP_COLS,
    "tc_watch": [],  # 6-4 단측 95% 미만 (표시용, 코드에서 쓰지 않음). 목록은 Kaggle Output의 fixed_lists.json
    "dup_drop": DUP_DROP_COLS,
    "numeric_id": NUMERIC_ID_COLS,
    "user_id": USER_ID_COLS,
    "d_norm_src": D_NORM_COLS,
}

D_NORM_OUT = [f"{c}_norm" for c in D_NORM_COLS]
UID_HIST_COLS = {"wide": "uid_history_count", "fine": "uid_history_count_fine"}


def load_fixed_lists(path):
    """Kaggle에서 저장한 fixed_lists.json을 불러온다 (tc_watch 포함)."""
    with open(path) as f:
        return json.load(f)


def feature_set(pipe, v="full", d="both", id31=True, uid_hist="both", user_ids=True):
    """실험 설정에 맞는 모델 입력 컬럼 목록을 돌려준다 (순서는 pipe.output_cols_ 기준).

    v: full(V 원본) / sel75 / sel90 / pca
    d: raw(D 원래 값만) / norm(정규화한 6개는 _norm만) / both
    id31: id_31 포함 여부 (browser_family는 항상 포함)
    uid_hist: wide / fine / both
    user_ids: card1, card2, addr1, D1_norm 포함 여부 (⑨)
    """
    assert v in ("full", "sel75", "sel90", "pca") and d in ("raw", "norm", "both")
    assert uid_hist in ("wide", "fine", "both")
    fx = pipe.fixed

    drop = set(fx["model_exclude"] + fx["llm_only"] + fx["tc_drop"] + fx["dup_drop"] + pipe.v_constant_)
    drop |= set(pipe.c_cols_) - set(pipe.csel_.keep_cols_)
    if d == "raw":
        drop |= set(D_NORM_OUT)
    elif d == "norm":
        drop |= set(fx["d_norm_src"])
    if not id31:
        drop.add("id_31")
    if uid_hist != "both":
        drop.add(UID_HIST_COLS["fine" if uid_hist == "wide" else "wide"])
    if not user_ids:
        drop |= set(fx["user_id"])

    v_pool = set(pipe.v_cols_) | set(pipe.vpca_.pc_cols_)
    v_keep = set({"full": pipe.v_cols_, "sel75": pipe.vsel_[0.75].keep_cols_,
                  "sel90": pipe.vsel_[0.90].keep_cols_, "pca": pipe.vpca_.pc_cols_}[v])
    return [c for c in pipe.output_cols_ if c not in drop and (c not in v_pool or c in v_keep)]

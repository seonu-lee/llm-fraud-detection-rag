# llm-fraud-detection-rag

> When is an LLM worth it for fraud detection? Local LLM + RAG vs LightGBM on IEEE-CIS

로컬 오픈웨이트 LLM + RAG 기반 금융 사기탐지를 기존 LightGBM 모델과 같은 기준으로 비교하고, 두 모델을 섞은 하이브리드 구조의 **비용 효율**을 검증해 "언제 LLM을 쓰는 게 이득인가"에 대한 의사결정 기준을 제시하는 프로젝트입니다.

🚧 진행 중 (2026.12 ~ 2027.02)

## 배경

- 이전 프로젝트 [cost-sensitive-fraud-detection](https://github.com/seonu-lee/cost-sensitive-fraud-detection)에서 만든 IEEE-CIS LightGBM 사기탐지 모델을 베이스라인으로 사용합니다.
- 메인 참고 논문: FinFRE-RAG (ACL 2026) — 피처 축소 + 유사 거래 검색 + few-shot으로 LLM이 표 형태 거래 데이터를 판단

## 진행 단계

| Phase | 내용 |
|---|---|
| 0 | 기존 피처 파이프라인 함수화, 시간 기준 분할로 LightGBM 베이스라인 재학습 |
| 1 | 개념 정리, 실험 설계 (데이터 분할, 피처 세트, GPU 예산) |
| 2 | 본실험: LLM 단독 / LLM + RAG / 피처 해석성 비교 / QLoRA 파인튜닝 vs RAG |
| 3 | 하이브리드 구조, 비용 분석, 설명 검증 (LLM 근거 vs SHAP) |
| 4 | 데모, 최종 정리 |

## 레포 구조

```
llm-fraud-detection-rag/
├── 00_setup_check.ipynb ...  # Kaggle 노트북 (Kaggle GitHub 연동이 루트에 저장, 번호로 정렬)
├── src/                      # 재사용 함수 (01-feature-pipeline에서 이전)
│   ├── data.py               #   로드/병합, 시간 분할
│   ├── features.py           #   상태 없는 피처 + 시점 기준 피처, base.parquet 캐시
│   ├── transformers.py       #   train fit 변환 (MissingHandler, VCorrSelector, VGroupPCA, FeaturePipeline)
│   └── feature_sets.py       #   고정 제외 목록 + 실험별 입력 컬럼 목록 (feature_set)
└── docs/                     # 설계 문서, 실험 기록
```

## 실행 환경

- 개발: 로컬 노트북
- 실험: Kaggle Notebooks (GPU T4 x2)
- 데이터: [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) (용량 문제로 레포에 포함하지 않음)

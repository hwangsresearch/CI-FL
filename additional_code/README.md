# Additional Experiments

CI-FL 논문의 추가 실험 코드입니다.

## 구조

```
additional_code/
  data_processing/       # 데이터 전처리
  experiments/           # 추가 실험
  visualization/         # 시각화
  utility/               # 유틸리티
```

## 파일 설명

### data_processing/ (3개)

| 파일 | 설명 |
|------|------|
| `build_mimic_features.py` | MIMIC-IV에서 tabular 특성 추출 (활력징후/검사값/진단 -> CSV) |
| `build_eicu_features.py` | eICU에서 tabular 특성 추출 (동일 파이프라인) |
| `build_timeseries_features.py` | MIMIC-IV 48시간 시계열 텐서 생성 (N, 48, 22) -> .npz |

### experiments/ (7개)

| 파일 | 설명 | 대응 논문 섹션 |
|------|------|--------------|
| `run_auprc.py` | CI-FL/FedAvg AUROC + AUPRC 평가 (시계열) | Main results |
| `run_direction.py` | LoRA 업데이트 방향 일관성 분석 (cosine similarity) | Cache mechanism 분석 |
| `run_direction_and_randomdrop.py` | CI-FL vs Random drop 방향 정렬 + FedAvg/HierFedAvg/CI-FL 비교 | Ablation |
| `run_e1.py` | N={6,20,50}, K={20,50} sweep (scalability) | Scalability |
| `run_hier_fedavg.py` | FedAvg vs HierFedAvg vs CI-FL 비교 | Baselines |
| `run_saturation.py` | 100-round 캐시 포화 실험 (hit rate + slot drift) | Convergence |
| `run_w5.py` | Dirichlet alpha sweep (non-IID 강도별 비교) | Heterogeneity |

### visualization/ (4개)

| 파일 | 설명 |
|------|------|
| `make_plots.py` | 전체 figure 생성 wrapper |
| `plot_e1.py` | E1 실험 heatmap (N x K -> hit rate / AUROC) |
| `plot_saturation.py` | 캐시 포화 곡선 (hit rate + slot drift over rounds) |
| `plot_w5.py` | non-IID 강도별 hit rate / AUROC 곡선 |

### utility/ (2개)

| 파일 | 설명 |
|------|------|
| `inspect_data.py` | 데이터셋 통계 요약 (shape, class distribution, missing) |
| `sanity_check_partitioning.py` | non-IID 파티션 검증 (Dirichlet 기반 분할 통계) |

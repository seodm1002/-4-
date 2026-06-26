# Leakage Check

## 목적

`TopoCulture`는 “다음 달 문화 수요 proxy”를 예측하는 구조이기 때문에,  
미래 정보를 실수로 feature에 넣는 순간 검증 수치가 왜곡될 수 있습니다.  
이 문서는 **예측 시점에 사용할 수 있는 정보와 사용할 수 없는 정보를 분리**해 target leakage 위험을 점검한 기록입니다.

## 사용 가능 여부 점검표

| 항목 | 사용 시점 | 예측 시점 사용 가능 여부 | 비고 |
| --- | --- | --- | --- |
| `lag_1`, `lag_2`, `lag_3` | 과거 월 | 가능 | 모두 과거 수요 proxy에서 생성 |
| `rolling_mean_3`, `rolling_std_3` | 과거 월 | 가능 | `shift(1)` 이후 rolling 계산 |
| `month_num`, `quarter`, `is_peak_season` | 현재 월 캘린더 | 가능 | 미래 실적 데이터 아님 |
| `weekend_intensity` | 현재 월 계획 변수 | 가능 | 월 편성 시점에 설정 가능 |
| `tourism_pull_index` | 현재 월 지역 특성 proxy | 가능 | 미래 관람객 실측값 아님 |
| `cultural_event_supply` | 현재 월 행사 공급 신호 | 가능 | 같은 월 기준으로만 사용 |
| `official_event_count` | 현재 월 공식 수집 행사 수 | 가능 | 다음 달 이벤트 수는 직접 사용하지 않음 |
| `official_facility_count`, `official_library_count` | 정적/갱신형 | 가능 | 현재 시점 시설 보유 신호 |
| `next_month_demand_index` | 다음 달 target | 불가능 | 학습 타깃으로만 사용 |
| 다음 달 행사 수 / 다음 달 시설 수 | 미래 월 | 불가능 | feature에서 제외해야 함 |

## 코드 기준 확인 포인트

- `src/data_collect.py`에서 `next_month_demand_index`는 `grouped.shift(-1)`로 생성됩니다.
- `lag_1`, `lag_2`, `lag_3`, `rolling_mean_3`, `rolling_std_3`는 모두 `shift(1)` 이후 계산됩니다.
- 즉, 다음 달 target이 feature로 직접 들어가는 구조는 아닙니다.

## 현재 해석

- 이 모델은 **실제 관람객 수 예측기**가 아니라, 공공데이터 기반 문화 수요 proxy의 상대 변화를 읽는 정책 보조 모델입니다.
- 따라서 leakage audit의 목적도 “실측 미래값 예언”이 아니라, **미래 신호를 몰래 feature로 사용하지 않았는지 확인하는 것**입니다.

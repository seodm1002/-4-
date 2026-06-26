# Data Card

## 1. 프로젝트 목적

`TopoCulture`는 지역별 문화 수요와 문화 접근 취약도를 함께 보고, 제한된 예산 안에서 어떤 프로그램을 어느 지역에 먼저 배치할지 추천하는 문화정책 보조 시스템입니다.  
이 프로젝트의 핵심은 “정확한 관람객 수 예측” 자체보다, 공공데이터를 활용해 **다음 달 문화 수요의 상대적 변화와 문화 공백 위험을 먼저 탐지**하는 데 있습니다.

## 2. 사용한 공공데이터

- 문화행사 정보 API: `B553457/cultureinfo/period2`
- 문화기반시설 API: `B553457/rgnCltrFcltExmnv1`
- 시설 운영 구분:
  - `clifClhsv1`
  - `clifNtnLbrryv1`

실수집이 가능한 경우에는 위 API 응답을 `data/raw/culture_api_bundle.json`에 저장하고, 이를 다시 지역 단위 스냅샷과 월별 이벤트 신호로 가공합니다.  
API 키가 없거나 일부 호출이 실패하는 경우에는 샘플 fallback 또는 기존 processed snapshot으로 데모가 유지됩니다.

## 3. 데이터 생성 흐름

1. 문화행사 API에서 기간별 행사 정보를 수집합니다.
2. 문화기반시설 API에서 시설 및 도서관 관련 정보를 수집합니다.
3. 주소와 지역 alias를 기준으로 행정권역을 매칭합니다.
4. 지역별 문화행사 공급, 시설 공급, 교통 접근성, 야간문화 공백 등의 스냅샷을 만듭니다.
5. 월별 패널 데이터(`topoculture_panel`)를 생성하고, 다음 달 수요 지수 예측용 학습 테이블로 변환합니다.

실수집 파이프라인을 돌리면 지역 매칭 품질은 `outputs/reports/data_quality_report.json`에 따로 저장합니다.  
이 리포트에는 행사/시설 레코드 수, 지역 매칭률, 미매칭 예시가 포함됩니다.

## 4. 학습 데이터 범위

- 총 행 수: `192`
- 지역 수: `6`
  - `Busan`, `Gangwon`, `Jeju`, `Jeonbuk`, `Jeonnam`, `Seoul`
- 월 범위: `2023-04` ~ `2025-11`

## 5. 타깃 변수 정의

- 타깃 컬럼: `next_month_demand_index`
- 의미: 다음 달의 문화 수요를 나타내는 **정책용 proxy 지표**

이 값은 실제 티켓 판매량이나 실측 관람객 수를 그대로 사용한 값이 아닙니다.  
현재 프로젝트에서는 공공데이터 기반 지역 상황, 행사 공급, 시설 접근성, 취약 인구 비중, 야간문화 공백 등을 조합해 생성한 `current_demand_index`를 한 달 앞으로 shift하여 학습 타깃으로 사용합니다.

즉, 본 모델은 “실제 매출 예측 모델”이라기보다 **다음 달 문화 수요의 상대적 변화와 정책 우선순위를 포착하기 위한 보조 모델**입니다.

## 6. 주요 입력 변수

- 달 정보: `month_num`, `quarter`, `is_peak_season`
- 수요 압력: `weekend_intensity`, `tourism_pull_index`
- 공급 변수: `cultural_event_supply`, `facility_supply_index`
- 시설 변수: `museum_count`, `library_count`
- 취약도 변수: `vulnerable_population_index`, `late_culture_gap`
- 접근성 변수: `transit_access_index`
- 공식 데이터 기반 신호:
  - `official_event_count`
  - `official_facility_count`
  - `official_library_count`
  - `official_api_enabled`
- 시계열 변수:
  - `lag_1`, `lag_2`, `lag_3`
  - `rolling_mean_3`, `rolling_std_3`
- 파생 변수:
  - `trend_12`
  - `trend_23`
  - `volatility_ratio`
  - `supply_pressure`
  - `late_gap_x_vuln`

## 7. 현재 해석 원칙

- `predicted_demand_index`는 절대 수요량이 아니라 **상대적 수요 수준**입니다.
- `blind_spot_score`는 실제 사회적 손실값이 아니라 **문화 접근 취약도 기반 우선 검토 지표**입니다.
- 따라서 본 시스템은 “예측 결과를 바로 확정 정책으로 쓰는 도구”가 아니라,  
  **어느 지역을 먼저 검토할지 빠르게 좁히는 사전 의사결정 도구**로 해석해야 합니다.

## 8. 한계

- 타깃이 실측 관객 수가 아닌 proxy 지표입니다.
- 지역 수가 6개로 제한되어 있어 전국 일반화에는 추가 데이터가 필요합니다.
- 주소 기반 지역 매칭 품질은 `outputs/reports/data_quality_report.json`으로 별도 점검하도록 설계했습니다.
- 현재 모델은 월별 패턴과 지역 스냅샷을 잘 활용하지만, 실제 프로그램 편성 효과를 실험적으로 검증한 단계는 아닙니다.
- leakage 위험 점검은 `docs/leakage_check.md`에 별도로 정리했습니다.

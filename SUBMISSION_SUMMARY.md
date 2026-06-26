# Submission Summary

## Project Name

TopoCulture 문화배치 AI

## One-Line Description

문화행사·문화시설 공공데이터를 활용해 지역별 문화 수요와 문화 접근 취약도를 분석하고, 제한된 예산 안에서 어떤 지역에 어떤 문화 프로그램을 우선 배치할지 추천하는 AI 기반 문화정책 편성 보조 서비스

## Contest Category

- 공모 분야: 문화데이터 활용
- 공모 부문: 제품·서비스 사례
- 제품·서비스 유형: 기타
- 유형 설명: Streamlit 기반 웹 MVP / GitHub 저장소와 시연 자료를 통해 확인 가능

## Core Value

TopoCulture는 문화행사나 문화시설을 단순 조회하는 서비스가 아니라, 공공데이터를 바탕으로 지역별 문화 접근 취약도와 예상 수요를 함께 분석하고 예산 제약 안에서 실제 프로그램 배치 우선순위를 추천한다.

## Differentiation

- 예측에서 끝나지 않고 프로그램 배치 최적화까지 수행
- 형평 우선형 전략에서 지역당 최대 1개, 최소 3개 지역 커버 등 실제 제약조건 반영
- 공공데이터 수집, 지역 매칭, leakage 점검, validation report를 포함한 제출형 구조
- 문화 사각지대 완화와 예산 배분 객관성 확보에 초점

## URL Field Text

Streamlit 기반 웹 MVP이며, GitHub 저장소와 시연 자료를 통해 코드, 실행 방법, 데이터 활용 구조를 확인할 수 있음.

## Evaluator Note

평가자는 저장소에서 `dashboard/app.py`를 실행하면 Streamlit 기반 데모 화면을 확인할 수 있다.

```bash
pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

핵심 로직은 `src/train_xgboost.py`의 수요 분석 모델과 `src/program_optimizer.py`의 문화 프로그램 배치 최적화 모듈에 구현되어 있다.

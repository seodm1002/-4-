# TopoCulture

TopoCulture is an AI-assisted cultural policy planning MVP for the 4th Culture, Sports and Tourism AI/Data Utilization Contest.

It uses public cultural event and cultural facility data to estimate regional cultural demand proxies and cultural access vulnerability, then recommends which cultural programs should be placed first under a limited budget.

## Evaluator Quick Start

The main demo file is:

```text
dashboard/app.py
```

Run the Streamlit dashboard with:

```bash
pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

If you only want to check the core logic without opening the dashboard, run:

```bash
python -m pytest tests/test_smoke.py tests/test_program_optimizer.py -q
```

The dashboard shows:

- Regional cultural demand proxy
- Cultural access vulnerability
- Recommended program placement portfolio
- Budget and fairness-constrained optimization result

The most important implementation files are:

| Purpose | File |
| --- | --- |
| Streamlit demo | `dashboard/app.py` |
| Public data client | `src/culture_api.py` |
| Dataset creation | `src/data_collect.py` |
| ML model training and prediction | `src/train_xgboost.py` |
| Program placement optimizer | `src/program_optimizer.py` |
| Data pipeline | `src/public_data_pipeline.py` |

## What It Solves

Local governments and cultural institutions often need to decide where to place programs with limited budgets. Event data and facility data exist separately, but they do not directly answer a practical planning question:

> Which region should receive which cultural program first?

TopoCulture turns public cultural data into a decision-support workflow for cultural program allocation.

## Key Features

- Regional cultural demand proxy estimation
- Cultural access vulnerability scoring
- Public cultural event and facility data aggregation
- Budget-constrained cultural program portfolio recommendation
- Fairness-aware allocation constraints
- Streamlit dashboard MVP
- Validation documents for model assumptions, leakage checks, and data quality

## AI And Optimization

TopoCulture uses a machine learning regression model to estimate the next-month cultural demand proxy. The current default model is a lag-residual Extra Trees model, designed to combine previous demand trends with regional feature corrections.

The service then creates candidate cultural programs such as:

- Night culture pop-up
- Family weekend experience
- Mobile library and culture service
- Regional festival expansion

The optimizer selects a program portfolio under budget and policy constraints. In the equity-first strategy, the optimizer enforces constraints such as:

- At most one program per region
- At least three regions covered
- At least one program matched to the selected priority audience

## Public Data Used

| Data | Provider | Platform | URL |
| --- | --- | --- | --- |
| Korea Culture Information Service | Korea Culture Information Service Agency | Public Data Portal OpenAPI | https://www.data.go.kr/data/15138937/openapi.do |
| National Cultural Infrastructure Survey Information Service | Korea Culture Information Service Agency | Public Data Portal OpenAPI | https://www.data.go.kr/data/15125097/openapi.do |

## Project Structure

```text
configs/                 Configuration files
dashboard/               Streamlit dashboard
src/                     Data pipeline, model, optimizer, persistence code
tests/                   Smoke and optimizer tests
data/sample/             Sample fallback data for demo execution
docs/                    Data card, model card, validation report
outputs/reports/         Small generated reports for review
```

## How To Run

```bash
pip install -r requirements.txt
python -m pytest tests/test_smoke.py tests/test_program_optimizer.py -q
python -m streamlit run dashboard/app.py
```

## Optional Public API Collection

Create a `.env` file with your public data portal API key:

```text
CULTURE_API_KEY=your_key_here
```

Then run:

```bash
python -m src.public_data_pipeline
```

The project also works without an API key using sample fallback data.

## Important Interpretation

TopoCulture is not a model that claims to predict exact ticket sales or exact visitor counts. It is a policy decision-support MVP that estimates relative cultural demand and access vulnerability from public data, then recommends program allocation priorities.

The scores should be interpreted as planning support indicators, not final administrative decisions.

enhanced_data_analyst/
├── app.py
├── .env
├── requirements.txt
├── Data/
│   └── sales_data_sample.csv
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── models.py
│   ├── schemas.py
│   └── api/
│       ├── __init__.py
│       └── v1/
│           ├── __init__.py
│           ├── endpoints.py
│           └── router.py
├── core/
│   ├── __init__.py
│   ├── config.py
│   └── logger.py
├── services/
│   ├── __init__.py
│   └── data_analyst.py
├── agents/
│   ├── __init__.py
│   ├── state.py
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── data_understanding.py
│   │   ├── eda_engine.py
│   │   ├── analysis_planner.py
│   │   ├── code_executor.py
│   │   ├── insights_generator.py
│   │   ├── visualizer.py
│   │   └── reporter.py
│   └── workflow.py
├── utils/
│   ├── __init__.py
│   ├── data_profiling.py
│   ├── statistical_analysis.py
│   ├── visualization.py
│   ├── query_enrichment.py
│   └── html_formatter.py
└── tests/
    ├── __init__.py
    └── test_data_analyst.py
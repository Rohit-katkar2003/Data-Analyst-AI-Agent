# Enhanced AI Data Analyst Agent 🤖📊

An intelligent, automated data analysis system that transforms your CSV files and natural language questions into comprehensive insights, visualizations, and actionable recommendations.

## ✨ Features

- **Natural Language Queries**: Ask questions in plain English like "Why did sales drop in Q3?"
- **Automated Data Profiling**: Comprehensive schema detection, missing value analysis, and outlier detection
- **Advanced Statistical Analysis**: Normality tests, correlation analysis, chi-square tests, and trend detection
- **AI-Powered Insights**: LLM-generated business insights with root cause analysis
- **Publication-Quality Visualizations**: 6+ types of advanced charts and graphs
- **Interactive HTML Reports**: Beautiful, downloadable reports with all findings
- **RESTful API**: FastAPI backend for easy integration
- **Streamlit Frontend**: User-friendly web interface (optional)

## 🚀 Quick Start

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/Rohit-katkar2003/Data-Analyst-AI-Agent.git
cd Data-Analyst-AI-Agent
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Set up your Google API key:**
```bash
# Create .env file
echo "GOOGLE_API_KEY=put_your_api_key" > .env
```

4. **Run the FastAPI backend:**
```bash
python app.py
```

The API will be available at `http://localhost:8000`

### Using the API

**Analyze data:**
```bash
curl -X POST "http://localhost:8000/api/v1/analyze" \
  -F "user_query=Analyze this sales data" \
  -F "file=@Data/sales_data_sample.csv"
```

**Download report:**
```bash
curl -X GET "http://localhost:8000/api/v1/analyze/report" --output report.html format
```

### Using with Streamlit (Optional)

1. Install Streamlit:
```bash
pip install streamlit
```

2. Run the Streamlit app:
```bash
streamlit run streamlit_app.py
```

3. Visit `http://localhost:8501` in your browser

## 📁 Project Structure

```
enhanced-data-analyst/
├── app.py                 # Main FastAPI application
├── .env                   # Environment variables
├── requirements.txt       # Dependencies
├── Data/                  # Sample datasets
│
├── app/                   # FastAPI application core
│   ├── main.py           # API entry point
│   ├── models.py         # Data models
│   ├── schemas.py        # Pydantic schemas
│   └── api/v1/           # API endpoints
│
├── core/                  # Core configurations
│   ├── config.py         # Settings and configuration
│   └── logger.py         # Logging setup
│
├── services/              # Business logic services
│   └── data_analyst.py   # Main analysis service
│
├── agents/                # LangGraph workflow agents
│   ├── state.py          # Workflow state definition
│   ├── nodes/            # Individual analysis nodes
│   └── workflow.py       # Main workflow orchestration
│
├── utils/                 # Utility functions
│   ├── data_profiling.py # Schema and quality analysis
│   ├── statistical_analysis.py # Statistical tests
│   ├── visualization.py  # Chart generation
│   ├── query_enrichment.py # Query enhancement
│   └── html_formatter.py # Report generation
│
└── tests/                 # Unit tests
```

## 🛠️ API Endpoints

### POST `/api/v1/analyze`
- **Description**: Upload CSV file and get AI analysis
- **Form Data**:
  - `user_query`: Your natural language question (required)
  - `file`: CSV file upload (required)
- **Response**: JSON with insights, data quality score, and execution time

### GET `/api/v1/analyze/report`
- **Description**: Download the generated HTML report
- **Response**: HTML file download

## 📊 Sample Analysis Output

- **Data Quality Score**: Overall assessment (0-100%)
- **Key Insights**: 3-5 actionable business insights with:
  - What happened (specific findings with numbers)
  - Why it happened (root cause analysis)
  - Business impact (consequences)
  - Recommended actions (specific steps)
- **Visualizations**: 
  - Distribution analysis with KDE
  - Categorical analysis with percentages
  - Time series with trend lines
  - Correlation heatmaps
  - Box plots for outlier detection
  - Scatter plot matrices

## 🧪 Testing

Run unit tests:
```bash
python example_usage.py
```

## 📝 Requirements

- **Python**: 3.10
- **Google API Key**: Required for Gemini AI integration
- **Dependencies**: Listed in `requirements.txt`

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built with [FastAPI](https://fastapi.tiangolo.com/) for the backend
- Powered by [LangChain](https://www.langchain.com/) and [LangGraph](https://langchain-ai.github.io/langgraph/)
- AI model: [Google Gemini 2.0 Flash](https://ai.google.dev/gemini-api)
- Visualization libraries: Matplotlib, Seaborn, Pandas

---

**Made with Rohit❤️ for data-driven decision making** 🚀


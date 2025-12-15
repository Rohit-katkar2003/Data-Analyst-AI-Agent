from typing import Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from core.config import settings
from agents.state import AnalystState
import re

def plan_analysis_node(state: AnalystState) -> AnalystState:
    """Generate intelligent analysis plan"""
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        google_api_key=settings.GOOGLE_API_KEY,
        temperature=0.2,
        max_tokens=2000
    )
    
    prompt = ChatPromptTemplate.from_template("""
    You are an expert data scientist. Create Python code to answer this business question.
    
    User Question: {user_query}
    
    Available Data Schema:
    {schema_info}
    
    Data Quality Issues:
    {missing_info}
    {outlier_info}
    
    Requirements:
    1. Analyze the data to directly answer the user's question
    2. Create aggregations, groupings, or comparisons as needed
    3. Handle missing values by dropping or filling appropriately
    4. Store results in a variable 'result' as a dictionary with clear keys
    5. Include relevant calculations (averages, totals, percentages, changes)
    6. Use pandas (pd) and numpy (np) - already imported as 'df', 'pd', 'np'
    7. Add comments explaining each step
    8. Make sure the result dictionary has descriptive keys
    
    Example result format:
    result = {{
        'summary_stats': df.describe(),
        'top_categories': df['column'].value_counts().head(10),
        'time_comparison': quarterly_comparison_df,
        'key_metrics': {{'total': 1000, 'average': 50, 'growth_rate': 0.15}}
    }}
    
    Return ONLY executable Python code, no markdown, no explanations.
    """)
    
    chain = prompt | llm | StrOutputParser()
    plan = chain.invoke({
        "user_query": state["enriched_query"],
        "schema_info": state["schema_info"],
        "missing_info": state["missing_info"],
        "outlier_info": state["outlier_info"]
    })
    
    plan = re.sub(r"```python|```", "", plan).strip()
    state["analysis_plan"] = plan
    return state
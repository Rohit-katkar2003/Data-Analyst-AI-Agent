from typing import Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from core.config import settings
from agents.state import AnalystState

def generate_insights_node(state: AnalystState) -> AnalystState:
    """Generate actionable business insights"""
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        google_api_key=settings.GOOGLE_API_KEY,
        temperature=0.2,
        max_tokens=2000
    )
    
    prompt = ChatPromptTemplate.from_template("""
    You are a senior business analyst presenting to executives. Analyze the data and provide insights.
    
    Business Question: {user_query}
    
    Data Analysis Results:
    {eda_summary}
    
    Computation Output:
    {code_output}
    
    Data Quality: {data_quality_score:.1%}
    
    Your Task:
    Provide 3-5 KEY INSIGHTS that directly answer the business question. Use this EXACT format:
    
    🎯 **INSIGHT #1: [Clear one-line summary]**
    - What: [Specific finding with exact numbers from the data]
    - Why: [Root cause analysis based on evidence]
    - Impact: [Business consequence or implication]
    - Action: [Specific, actionable recommendation]
    
    🎯 **INSIGHT #2: [Clear one-line summary]**
    - What: [Specific finding with exact numbers from the data]
    - Why: [Root cause analysis based on evidence]
    - Impact: [Business consequence or implication]
    - Action: [Specific, actionable recommendation]
    
    CRITICAL RULES:
    1. Use ONLY numbers and facts that appear in the data analysis above
    2. Do NOT make up or assume values that aren't shown
    3. Each insight must directly relate to answering the user's question
    4. Be specific - use actual column names, categories, and values from the data
    5. If you cannot find specific data to support a claim, don't make that claim
    6. Focus on the most impactful findings only (3-5 insights maximum)
    7. Keep each section concise (1-2 sentences max)
    
    Remember: Accuracy is more important than quantity. Only include insights you can support with the data provided.
    """)
    
    chain = prompt | llm | StrOutputParser()
    insights = chain.invoke({
        "user_query": state["user_query"],
        "eda_summary": state["eda_summary"][:4000],  # More context
        "code_output": state["code_output"][:3000],
        "data_quality_score": state["data_quality_score"]
    })
    
    state["insights"] = insights
    return state
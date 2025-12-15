def enrich_query(user_query: str) -> str:
    """Transform user query into comprehensive analysis requirements"""
    return f"""
Business Intelligence Request:
{user_query}

Comprehensive Analysis Framework:
1. DESCRIPTIVE ANALYSIS
   - What are the current values and distributions?
   - What patterns exist in the data?
   - What is the data quality and completeness?

2. DIAGNOSTIC ANALYSIS
   - Why did observed patterns occur?
   - What are the root causes of anomalies?
   - What correlations and relationships exist?

3. PREDICTIVE INSIGHTS
   - What trends are emerging?
   - What can we expect if patterns continue?
   - What risks or opportunities exist?

4. PRESCRIPTIVE RECOMMENDATIONS
   - What specific actions should be taken?
   - What are the priority areas for intervention?
   - What metrics should be monitored?

Focus Areas:
- Time-based comparisons (YoY, MoM, QoQ)
- Segmentation analysis (by category, region, product)
- Performance benchmarking
- Anomaly detection and impact quantification
- Statistical significance testing
- Root cause hypothesis with supporting evidence
"""
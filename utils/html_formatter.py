import re
from datetime import datetime

def format_insights_to_html(insights_text: str) -> str:
    """Convert markdown-style insights to proper HTML"""
    html_parts = []
    
    # Split by insight markers
    insights = re.split(r'🎯\s*\*\*INSIGHT\s*#?\d+:', insights_text)
    
    for insight in insights[1:]:  # Skip first empty element
        # Extract title (everything up to first newline or **)
        title_match = re.search(r'^(.*?)(?:\*\*|\n)', insight)
        if title_match:
            title = title_match.group(1).strip()
        else:
            title = "Analysis Finding"
        
        # Extract sections
        what_match = re.search(r'-\s*What:\s*(.*?)(?=-\s*Why:|$)', insight, re.DOTALL)
        why_match = re.search(r'-\s*Why:\s*(.*?)(?=-\s*Impact:|$)', insight, re.DOTALL)
        impact_match = re.search(r'-\s*Impact:\s*(.*?)(?=-\s*Action:|$)', insight, re.DOTALL)
        action_match = re.search(r'-\s*Action:\s*(.*?)(?=🎯|$)', insight, re.DOTALL)
        
        what = what_match.group(1).strip() if what_match else ""
        why = why_match.group(1).strip() if why_match else ""
        impact = impact_match.group(1).strip() if impact_match else ""
        action = action_match.group(1).strip() if action_match else ""
        
        # Build HTML for this insight
        insight_html = f'''
        <div class="insight">
            <h3>🎯 {title}</h3>
            <div class="insight-content">
                {f'<p><strong>What:</strong> {what}</p>' if what else ''}
                {f'<p><strong>Why:</strong> {why}</p>' if why else ''}
                {f'<p><strong>Impact:</strong> {impact}</p>' if impact else ''}
                {f'<p><strong>Action:</strong> {action}</p>' if action else ''}
            </div>
        </div>
        '''
        html_parts.append(insight_html)
    
    return '\n'.join(html_parts)

def generate_html_report(report_data: dict, state: dict, filename: str = "enhanced_analyst_report.html") -> str:
    """Generate beautiful HTML report"""
    insights_html = format_insights_to_html(report_data['insights'])
    
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>AI Data Analysis Report</title>
        <style>
            * {{ margin: 0; padding: 0; box-sizing: border-box; }}
            body {{ 
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                padding: 20px; 
                color: #333; 
            }}
            .container {{ 
                max-width: 1400px; 
                margin: auto; 
                background: white; 
                padding: 40px; 
                border-radius: 20px; 
                box-shadow: 0 20px 60px rgba(0,0,0,0.3); 
            }}
            .header {{ 
                text-align: center; 
                padding: 30px 0; 
                border-bottom: 3px solid #667eea; 
                margin-bottom: 40px;
            }}
            h1 {{ 
                color: #667eea; 
                font-size: 2.5em; 
                margin-bottom: 10px;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
            }}
            .meta {{ color: #666; font-size: 0.9em; }}
            .score-card {{ 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white; 
                padding: 30px; 
                border-radius: 15px; 
                margin: 30px 0; 
                text-align: center;
                box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
            }}
            .score-card h2 {{ font-size: 3em; margin: 10px 0; }}
            .section {{ 
                margin: 40px 0; 
                padding: 30px;
                background: #f8f9fa;
                border-radius: 15px;
                border-left: 5px solid #667eea;
            }}
            h2 {{ color: #667eea; font-size: 1.8em; margin-bottom: 20px; }}
            h3 {{ color: #764ba2; margin: 20px 0 10px 0; font-size: 1.3em; }}
            .insight {{ 
                background: white;
                padding: 25px; 
                margin: 20px 0; 
                border-radius: 10px;
                box-shadow: 0 5px 15px rgba(0,0,0,0.1);
                border-left: 5px solid #667eea;
                transition: transform 0.3s ease;
            }}
            .insight:hover {{ transform: translateX(5px); }}
            .insight h3 {{
                color: #667eea;
                font-size: 1.2em;
                margin: 0 0 15px 0;
                padding-bottom: 10px;
                border-bottom: 2px solid #f0f0f0;
            }}
            .insight-content p {{
                margin: 12px 0;
                line-height: 1.6;
                color: #444;
            }}
            .insight-content strong {{
                color: #667eea;
                font-weight: 600;
            }}
            .plots {{ 
                display: grid; 
                grid-template-columns: repeat(auto-fit, minmax(500px, 1fr)); 
                gap: 30px; 
                margin: 30px 0; 
            }}
            .plot-container {{
                background: white;
                padding: 20px;
                border-radius: 15px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.1);
            }}
            img {{ 
                max-width: 100%; 
                height: auto; 
                border-radius: 10px;
            }}
            .stat-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 20px;
                margin: 20px 0;
            }}
            .stat-box {{
                background: white;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 5px 15px rgba(0,0,0,0.1);
                text-align: center;
            }}
            .stat-box .number {{ font-size: 2em; color: #667eea; font-weight: bold; }}
            .stat-box .label {{ color: #666; margin-top: 10px; }}
            pre {{ 
                background: #1e1e1e; 
                color: #d4d4d4; 
                padding: 20px; 
                border-radius: 10px; 
                overflow-x: auto;
                font-size: 0.9em;
            }}
            .footer {{ 
                margin-top: 50px; 
                padding-top: 30px;
                border-top: 2px solid #eee;
                text-align: center; 
                color: #999; 
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🎯 AI-Powered Data Analysis Report</h1>
                <p class="meta">Generated on {report_data['date']}</p>
                <p class="meta"><strong>Query:</strong> {report_data['query']}</p>
            </div>

            <div class="score-card">
                <h3>Data Quality Score</h3>
                <h2>{report_data['data_quality_score']:.0%}</h2>
                <p>{'🟢 Excellent' if report_data['data_quality_score'] > 0.9 else '🟡 Good' if report_data['data_quality_score'] > 0.7 else '🔴 Needs Attention'}</p>
            </div>

            <div class="section">
                <h2>📊 Data Quality Overview</h2>
                <div class="stat-grid">
                    <div class="stat-box">
                        <div class="number">{len(state['df'])}</div>
                        <div class="label">Total Records</div>
                    </div>
                    <div class="stat-box">
                        <div class="number">{len(state['df'].columns)}</div>
                        <div class="label">Columns</div>
                    </div>
                    <div class="stat-box">
                        <div class="number">{state['df'].isnull().sum().sum()}</div>
                        <div class="label">Missing Values</div>
                    </div>
                </div>
                <h3>Missing Data Analysis</h3>
                <pre>{report_data['missing_info']}</pre>
                <h3>Outlier Detection</h3>
                <pre>{report_data['outlier_info']}</pre>
            </div>

            <div class="section">
                <h2>🎯 Key Business Insights</h2>
                {insights_html}
            </div>
            
            <div class="section">
                <h2>💻 Analysis Code & Output</h2>
                <h3>Generated Analysis Code:</h3>
                <pre style="background: #282c34; color: #abb2bf;">{state['executed_code']}</pre>
                <h3>Analysis Results:</h3>
                <pre>{state['code_output']}</pre>
            </div>

            <div class="section">
                <h2>📈 Visual Analytics</h2>
                <div class="plots">
    """

    for i, img_b64 in enumerate(state["visualizations"][:6]):
        html_content += f"""
                    <div class="plot-container">
                        <img src="data:image/png;base64,{img_b64}" alt="Visualization {i+1}">
                    </div>
        """

    html_content += f"""
                </div>
            </div>

            <div class="section">
                <h2>🔬 Statistical Analysis</h2>
                <pre>{report_data['statistical_tests']}</pre>
            </div>

            <div class="section">
                <h2>📉 Trend Analysis</h2>
                <pre>{report_data['trend_analysis']}</pre>
            </div>

            <div class="footer">
                <p>🤖 Generated by AI Data Analyst Agent</p>
                <p>Powered by LangChain + Gemini 2.0 Flash • Enhanced Analytics Engine</p>
            </div>
        </div>
    </body>
    </html>
    """

    with open(filename, "w", encoding="utf-8") as f:
        f.write(html_content)
    
    return filename
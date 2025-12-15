# app.py - Flask Backend Server

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import pandas as pd
import tempfile
import re
from app import run_enhanced_analyst

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

# Global variable to store the last generated report path
last_report_path = None

@app.route('/analyze', methods=['POST'])
def analyze():
    """Handle data analysis requests"""
    global last_report_path
    
    try:
        # Get uploaded file and query
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        query = request.form.get('query', '')
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not query:
            return jsonify({'error': 'No query provided'}), 400
        
        # Save uploaded file temporarily
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.csv')
        file.save(temp_file.name)
        temp_file.close()
        
        try:
            # Read CSV
            df = pd.read_csv(temp_file.name, encoding='latin-1')
            
            # Run analysis
            print(f"🚀 Starting analysis for query: {query}")
            result = run_enhanced_analyst(df, query)
            
            # Store report path
            last_report_path = os.path.abspath('enhanced_analyst_report.html')
            
            # Parse insights from the result
            insights = parse_insights(result['insights'])
            
            # Prepare response
            response_data = {
                'success': True,
                'data_quality_score': result['data_quality_score'],
                'total_rows': len(df),
                'total_columns': len(df.columns),
                'missing_count': int(df.isnull().sum().sum()),
                'insights': insights,
                'visualizations': result['visualizations'],
                'report_path': last_report_path
            }
            
            print("✅ Analysis completed successfully")
            return jsonify(response_data)
            
        finally:
            # Clean up temp file
            os.unlink(temp_file.name)
            
    except Exception as e:
        print(f"❌ Error during analysis: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/download-report', methods=['GET'])
def download_report():
    if last_report_path and os.path.exists(last_report_path):
        return send_file(
            last_report_path,
            as_attachment=True,
            download_name='analyst_report.html',
            mimetype='text/html'
        )


def parse_insights(insights_text: str) -> list:
    """Parse insights text into structured format"""
    insights = []
    
    # Split by insight markers
    insight_blocks = re.split(r'🎯\s*\*\*INSIGHT\s*#?\d+:', insights_text)
    
    for block in insight_blocks[1:]:  # Skip first empty element
        insight = {}
        
        # Extract title
        title_match = re.search(r'^(.*?)(?:\*\*|\n)', block)
        if title_match:
            insight['title'] = title_match.group(1).strip()
        
        # Extract sections
        what_match = re.search(r'-\s*What:\s*(.*?)(?=-\s*Why:|$)', block, re.DOTALL)
        why_match = re.search(r'-\s*Why:\s*(.*?)(?=-\s*Impact:|$)', block, re.DOTALL)
        impact_match = re.search(r'-\s*Impact:\s*(.*?)(?=-\s*Action:|$)', block, re.DOTALL)
        action_match = re.search(r'-\s*Action:\s*(.*?)(?=🎯|$)', block, re.DOTALL)
        
        if what_match:
            insight['what'] = what_match.group(1).strip()
        if why_match:
            insight['why'] = why_match.group(1).strip()
        if impact_match:
            insight['impact'] = impact_match.group(1).strip()
        if action_match:
            insight['action'] = action_match.group(1).strip()
        
        if insight:  # Only add if we found something
            insights.append(insight)
    
    return insights


if __name__ == '__main__':
    print("=" * 80)
    print("🚀 AI Data Analyst Backend Server")
    print("=" * 80)
    print("Server starting on http://localhost:5000")
    print("Open the HTML file in your browser to use the application")
    print("=" * 80)
    app.run(debug=True, port=5000)
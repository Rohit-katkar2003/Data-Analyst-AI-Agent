import pandas as pd
from services.data_analyst import DataAnalystService

def main():
    # Load your data
    df = pd.read_csv("Data/sales_data_sample.csv", encoding='latin-1')
    
    # Your business question
    query = "Why did sales drop in Q3? What are the root causes and what actions should we take?"
    
    # Initialize service and run analysis
    analyst = DataAnalystService()
    result = analyst.run_analysis(df, query)
    
    if result["success"]:
        print("\n" + "="*80)
        print("📊 KEY INSIGHTS")
        print("="*80)
        print(result["result"]["insights"])
        print("\n" + "="*80)
        print(result["result"]["final_report"])
        print(f"\n🎉 Analysis completed in {result['execution_time']:.2f} seconds!")
        print("Open 'enhanced_analyst_report.html' in your browser to view the full report!")
    else:
        print(f"❌ Analysis failed: {result['error']}")

if __name__ == "__main__":
    main()
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class AnalysisRequest(BaseModel):
    user_query: str = Field(..., description="The business question to analyze")
    file_path: Optional[str] = Field(None, description="Path to the CSV file")
    include_visualizations: bool = Field(True, description="Whether to include visualizations")


class AnalysisResponse(BaseModel):
    success: bool = Field(True, description="Whether the analysis was successful")
    insights: str = Field(..., description="Generated business insights")
    report_path: str = Field(..., description="Path to the generated HTML report")
    data_quality_score: float = Field(..., description="Data quality score (0-1)")
    execution_time: float = Field(..., description="Time taken for analysis in seconds")
    total_rows: int = Field(..., description="Total number of rows in dataset")
    total_columns: int = Field(..., description="Total number of columns in dataset")
    missing_count: int = Field(..., description="Total number of missing values")
    summary: str = Field(..., description="Brief summary of the analysis")
    error_message: Optional[str] = Field(None, description="Error message if analysis failed")

class DataQualityReport(BaseModel):
    completeness: float
    uniqueness: float
    consistency: float
    validity: float
    overall_score: float
    missing_info: str
    outlier_info: str 


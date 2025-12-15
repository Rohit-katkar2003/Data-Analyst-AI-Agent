from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse
import pandas as pd
import io
import os
from typing import Optional
from app.schemas import AnalysisRequest, AnalysisResponse
from services.data_analyst import DataAnalystService
from core.logger import setup_logger

logger = setup_logger(__name__)
router = APIRouter()
analyst_service = DataAnalystService()

@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_data(
    user_query: str = Form(...),
    file: UploadFile = File(...),
    include_visualizations: bool = Form(True)
):
    """
    Analyze uploaded CSV data with the enhanced data analyst agent
    """
    try:
        # Read the uploaded file
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        logger.info(f"Received file with shape: {df.shape}")
        
        # Run analysis
        result = analyst_service.run_analysis(df, user_query, include_visualizations)
        
        if not result["success"]:
            raise HTTPException(status_code=500, detail=result["error"])
        
        analysis_result = result["result"]
        execution_time = result["execution_time"]
        
        return AnalysisResponse(
            success=True,
            insights=analysis_result["insights"],
            report_path="enhanced_analyst_report.html",
            data_quality_score=analysis_result["data_quality_score"],
            execution_time=execution_time
        )
        
    except Exception as e:
        logger.error(f"Error in analyze_data: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/report", response_class=FileResponse)
async def get_report():
    """
    Download the generated HTML report
    """
    if os.path.exists("enhanced_analyst_report.html"):
        return FileResponse(
            "enhanced_analyst_report.html",
            media_type="text/html",
            filename="enhanced_analyst_report.html"
        )
    else:
        raise HTTPException(status_code=404, detail="Report not found")
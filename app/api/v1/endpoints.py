# app/api/v1/endpoints.py
from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse
import pandas as pd
import io
import os
from typing import Optional
from app.schemas import AnalysisResponse  # Fixed import
from services.data_analyst import DataAnalystService
from core.logger import setup_logger

logger = setup_logger(__name__)
router = APIRouter()
analyst_service = DataAnalystService()

def read_csv_with_encoding(file_content: bytes) -> pd.DataFrame:
    """Try multiple encodings to read CSV file"""
    encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
    
    for encoding in encodings:
        try:
            logger.info(f"Trying to read CSV with {encoding} encoding...")
            df = pd.read_csv(io.BytesIO(file_content), encoding=encoding)
            logger.info(f"Successfully read CSV with {encoding} encoding")
            return df
        except UnicodeDecodeError:
            logger.warning(f"Failed to read with {encoding} encoding")
            continue
        except Exception as e:
            logger.warning(f"Error with {encoding} encoding: {str(e)}")
            continue
    
    # If all encodings fail, try without specifying encoding
    try:
        df = pd.read_csv(io.BytesIO(file_content))
        logger.info("Successfully read CSV with default encoding")
        return df
    except Exception as e:
        logger.error(f"All encoding attempts failed: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Unable to read CSV file: {str(e)}")

@router.post("/", response_model=AnalysisResponse)
async def analyze_data(
    user_query: str = Form(...),
    file: UploadFile = File(...),
    include_visualizations: bool = Form(True)
):
    """
    Analyze uploaded CSV data with the enhanced data analyst agent
    """
    try:
        # Read the uploaded file with proper encoding handling
        contents = await file.read()
        logger.info("Reading uploaded file...")
        df = read_csv_with_encoding(contents)
        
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
            execution_time=execution_time,
            total_rows=len(df),
            total_columns=len(df.columns),
            missing_count=df.isnull().sum().sum(),
            summary=analysis_result["eda_summary"][:500] + "..." if len(analysis_result["eda_summary"]) > 500 else analysis_result["eda_summary"]
        )
        
    except HTTPException:
        raise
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
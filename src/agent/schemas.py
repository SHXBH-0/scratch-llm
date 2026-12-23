"""
Pydantic Schemas for Agent Actions, Tool Invocations, and Final Answers.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class ToolCallRequest(BaseModel):
    tool_name: str = Field(..., description="Name of the tool to invoke")
    arguments: Dict[str, Any] = Field(default_factory=dict, description="Dictionary of arguments matching tool schema")

class MetricCalculationArgs(BaseModel):
    metric_type: str = Field(..., description="Name of metric: precision, recall, f1_score, accuracy, specificity, mse, rmse, mae, r2")
    tp: Optional[float] = Field(None, description="True Positives")
    fp: Optional[float] = Field(None, description="False Positives")
    fn: Optional[float] = Field(None, description="False Negatives")
    tn: Optional[float] = Field(None, description="True Negatives")
    y_true: Optional[List[float]] = Field(None, description="True numerical values for regression")
    y_pred: Optional[List[float]] = Field(None, description="Predicted numerical values for regression")

class CSVAnalysisArgs(BaseModel):
    filepath: str = Field(..., description="Path to CSV file (must be inside allowed directory)")
    action: str = Field("summary", description="Analysis action: summary, info, correlation, filter_pass")
    column: Optional[str] = Field(None, description="Specific column to analyze")

class DatabaseQueryArgs(BaseModel):
    sql_query: str = Field(..., description="Read-only SELECT SQL query to execute on course database")

class RetrievalArgs(BaseModel):
    query: str = Field(..., description="Knowledge query to search in curriculum vector store")
    top_k: int = Field(3, description="Number of chunks to retrieve")

class AgentStepTrace(BaseModel):
    step_num: int
    thought: str
    action: str
    tool_name: Optional[str] = None
    tool_input: Optional[Dict[str, Any]] = None
    tool_output: Optional[Any] = None
    verified: bool = False
    verification_notes: Optional[str] = None

class AgentResponse(BaseModel):
    final_answer: str
    citations: List[str] = Field(default_factory=list)
    steps_taken: int
    tools_used: List[str] = Field(default_factory=list)
    trace: List[AgentStepTrace] = Field(default_factory=list)
    safety_passed: bool = True
    refusal: bool = False

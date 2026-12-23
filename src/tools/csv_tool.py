"""
CSV Analysis Tool.
Safely inspects tabular datasets (summary statistics, null values, correlations)
without arbitrary code execution or unsafe eval.
"""

import pandas as pd
from typing import Dict, Any, Optional
from src.safety.validation import validate_csv_path

def analyse_small_csv(
    filepath: str,
    action: str = "summary",
    column: Optional[str] = None
) -> Dict[str, Any]:
    """
    Safely inspect and analyze a CSV dataset.
    Supported actions: 'summary', 'info', 'column', 'correlation', 'pass_rate'.
    """
    is_valid, err = validate_csv_path(filepath)
    if not is_valid:
        return {"error": err}

    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        return {"error": f"Failed to read CSV: {str(e)}"}

    action_clean = action.lower().strip()

    if action_clean == "summary":
        desc = df.describe().round(3).to_dict()
        return {
            "filepath": filepath,
            "rows": len(df),
            "columns": list(df.columns),
            "missing_values": df.isnull().sum().to_dict(),
            "summary_statistics": desc
        }

    elif action_clean == "column":
        if not column or column not in df.columns:
            return {"error": f"Column '{column}' not found. Available columns: {list(df.columns)}"}
        col_data = df[column]
        if pd.api.types.is_numeric_dtype(col_data):
            return {
                "column": column,
                "mean": round(float(col_data.mean()), 3),
                "std": round(float(col_data.std()), 3),
                "min": round(float(col_data.min()), 3),
                "max": round(float(col_data.max()), 3),
                "median": round(float(col_data.median()), 3)
            }
        else:
            return {
                "column": column,
                "unique_values": int(col_data.nunique()),
                "top_values": col_data.value_counts().head(5).to_dict()
            }

    elif action_clean == "correlation":
        num_df = df.select_dtypes(include=["number"])
        if num_df.empty:
            return {"error": "No numeric columns available for correlation analysis."}
        corr = num_df.corr().round(3).to_dict()
        return {"correlation_matrix": corr}

    elif action_clean == "pass_rate":
        if "passed" in df.columns:
            total = len(df)
            passed = int(df["passed"].sum())
            return {
                "total_students": total,
                "students_passed": passed,
                "students_failed": total - passed,
                "pass_percentage": round((passed / total) * 100, 2)
            }
        else:
            return {"error": "Column 'passed' not found in dataset."}

    else:
        return {"error": f"Unsupported action '{action}'. Supported: summary, column, correlation, pass_rate."}

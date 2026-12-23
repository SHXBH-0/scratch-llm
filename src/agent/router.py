"""
Tool Router Module.
Dispatches validated structured tool requests to the appropriate tool execution handler.
"""

from typing import Dict, Any
from src.tools.calculator_tool import calculate_metric
from src.tools.csv_tool import analyse_small_csv
from src.tools.sql_tool import query_course_db
from src.tools.retrieval_tool import retrieve_course_material

class ToolRouter:
    def __init__(self):
        self.tool_registry = {
            "calculate_metric": calculate_metric,
            "analyse_small_csv": analyse_small_csv,
            "query_course_db": query_course_db,
            "retrieve_course_material": retrieve_course_material
        }

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a tool with provided arguments and handle errors gracefully."""
        if tool_name not in self.tool_registry:
            return {
                "error": f"Tool '{tool_name}' not found. Available tools: {list(self.tool_registry.keys())}"
            }

        tool_func = self.tool_registry[tool_name]
        try:
            return tool_func(**arguments)
        except TypeError as te:
            return {"error": f"Invalid arguments for tool '{tool_name}': {str(te)}"}
        except Exception as e:
            return {"error": f"Tool execution failed: {str(e)}"}

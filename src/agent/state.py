"""
Agent State and Execution Context Module.
Maintains conversational memory, intermediate reasoning traces, tool observations,
and enforces execution bounds (step limits, loop breakers).
"""

from typing import List, Dict, Any, Optional
from src.agent.schemas import AgentStepTrace, AgentResponse

class AgentState:
    def __init__(self, max_steps: int = 5, session_id: str = "default_session"):
        self.max_steps = max_steps
        self.session_id = session_id
        self.step_count = 0
        self.trace: List[AgentStepTrace] = []
        self.tools_used: List[str] = []
        self.citations: List[str] = []
        self.conversation_history: List[Dict[str, str]] = []
        self.is_finished = False

    def add_step(
        self,
        thought: str,
        action: str,
        tool_name: Optional[str] = None,
        tool_input: Optional[Dict[str, Any]] = None,
        tool_output: Optional[Any] = None,
        verified: bool = False,
        verification_notes: Optional[str] = None
    ) -> AgentStepTrace:
        self.step_count += 1
        step = AgentStepTrace(
            step_num=self.step_count,
            thought=thought,
            action=action,
            tool_name=tool_name,
            tool_input=tool_input,
            tool_output=tool_output,
            verified=verified,
            verification_notes=verification_notes
        )
        self.trace.append(step)
        if tool_name and tool_name not in self.tools_used:
            self.tools_used.append(tool_name)
        return step

    def check_loop_detected(self, tool_name: str, tool_input: Dict[str, Any]) -> bool:
        """Detect infinite loop if identical action and input occurred in the past 2 steps."""
        recent_steps = [s for s in self.trace if s.tool_name == tool_name]
        if len(recent_steps) >= 2 and recent_steps[-1].tool_input == tool_input and recent_steps[-2].tool_input == tool_input:
            return True
        return False

    def can_proceed(self) -> bool:
        return self.step_count < self.max_steps and not self.is_finished

    def build_response(self, final_answer: str, safety_passed: bool = True, refusal: bool = False) -> AgentResponse:
        self.is_finished = True
        return AgentResponse(
            final_answer=final_answer,
            citations=self.citations,
            steps_taken=self.step_count,
            tools_used=self.tools_used,
            trace=self.trace,
            safety_passed=safety_passed,
            refusal=refusal
        )

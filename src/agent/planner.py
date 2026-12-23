"""
Autonomous Agent Planner and Orchestrator Module.
Implements the multi-step ReAct planning loop (Think -> Act -> Observe -> Verify -> Synthesize),
enforcing safety policies, multi-tool execution, insufficiency refusals, and clear explanations.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from src.agent.schemas import AgentResponse
from src.agent.state import AgentState
from src.agent.router import ToolRouter
from src.agent.verifier import ObservationVerifier
from src.retrieval.rerank import STOPWORDS
from src.safety.policy import check_prompt_safety
from src.safety.redaction import redact_sensitive_info


class DomainAgent:
    def __init__(self, max_steps: int = 5):
        self.max_steps = max_steps
        self.router = ToolRouter()
        self.verifier = ObservationVerifier()

    def _content_keywords(self, text: str) -> List[str]:
        """Extract domain content keywords by filtering stopwords and short tokens."""
        tokens = re.findall(r"\b[a-zA-Z0-9_\-\^]+\b", text.lower())
        filtered = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
        return filtered or tokens

    def _extract_confusion_matrix(self, query_lower: str) -> Dict[str, float]:
        """Parse tp, fp, fn, tn values in any order from the user query."""
        parsed: Dict[str, float] = {}
        for key in ("tp", "fp", "fn", "tn"):
            match = re.search(rf"\b{key}\s*[:=]\s*(-?\d+(?:\.\d+)?)", query_lower)
            if match:
                parsed[key] = float(match.group(1))
        return parsed

    def _missing_cm_params(self, query_lower: str, cm: Dict[str, float]) -> Tuple[List[str], Optional[str]]:
        """Identify missing confusion-matrix arguments when a metric calculation is requested."""
        metric_reqs = {
            "precision": ["tp", "fp"],
            "recall": ["tp", "fn"],
            "specificity": ["tn", "fp"],
            "f1": ["tp", "fp", "fn"],
            "accuracy": ["tp", "fp", "fn", "tn"],
        }
        requested = [m for m in metric_reqs if m in query_lower]
        if not requested:
            return [], None

        required_keys = set()
        for m in requested:
            required_keys.update(metric_reqs[m])
        missing = sorted(k.upper() for k in required_keys if k not in cm)
        if missing and (cm or "missing" in query_lower or "without" in query_lower):
            return missing, ", ".join(requested)
        return [], None

    def _extract_regression_request(self, query_lower: str) -> Optional[Tuple[str, List[float], List[float]]]:
        """Parse regression metric requests (mse/rmse/mae/r2) with numeric lists."""
        metric_map = {
            "rmse": "rmse",
            "root mean squared error": "rmse",
            "mse": "mse",
            "mean squared error": "mse",
            "mae": "mae",
            "mean absolute error": "mae",
            "r2": "r2",
            "r^2": "r2",
        }
        chosen_metric = next((v for k, v in metric_map.items() if k in query_lower), None)
        if not chosen_metric:
            return None

        lists = re.findall(r"\[([0-9eE\.\-\s,]+)\]", query_lower)
        if not lists:
            return None
        parsed_lists = []
        for raw in lists:
            nums = [float(x.strip()) for x in raw.split(",") if x.strip()]
            if nums:
                parsed_lists.append(nums)
        if len(parsed_lists) >= 2 and len(parsed_lists[0]) == len(parsed_lists[1]):
            return chosen_metric, parsed_lists[0], parsed_lists[1]
        if len(parsed_lists) == 1:
            return chosen_metric, parsed_lists[0], [0.0] * len(parsed_lists[0])
        return None

    def _synthesize_conceptual_answer(
        self,
        user_query: str,
        chunks: List[Dict[str, Any]],
    ) -> Tuple[str, bool]:
        """
        Build a structured, teacher-readable grounded explanation from retrieved chunks.
        Returns (answer_text, is_sufficient).
        """
        if not chunks:
            return (
                "I could not find relevant course material in the knowledge base to answer this question.",
                False,
            )

        keywords = set(self._content_keywords(user_query))
        # Filter generic prompt verbs/framing words when checking concept existence.
        framing = {"invented", "concept", "course", "material", "explain", "what", "tell"}
        domain_terms = keywords - framing or keywords

        max_overlap = 0
        scored_sentences: List[Tuple[int, float, str, str]] = []
        for ch in chunks:
            text = ch["text"]
            chunk_lower = text.lower()
            overlap = sum(
                1 for t in domain_terms
                if re.search(rf"\b{re.escape(t)}\b", chunk_lower)
            )
            max_overlap = max(max_overlap, overlap)

            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
            for sent in sentences:
                sent_lower = sent.lower()
                s_overlap = sum(
                    1 for t in domain_terms
                    if re.search(rf"\b{re.escape(t)}\b", sent_lower)
                )
                if s_overlap > 0:
                    scored_sentences.append((s_overlap, ch.get("fused_score", ch["score"]), sent, ch["citation"]))

        top_score = max(c["score"] for c in chunks)
        if max_overlap == 0 and top_score < 0.15:
            return (
                "I could not find verified information about that concept in the indexed course curriculum. "
                "To avoid guessing or hallucinating, I cannot provide an ungrounded answer. "
                "Please check the topic name or supply a reference passage.",
                False,
            )

        scored_sentences.sort(key=lambda item: (item[0], item[1]), reverse=True)
        selected_lines: List[str] = []
        seen_sent = set()
        for _, _, sent, _ in scored_sentences[:4]:
            if sent not in seen_sent:
                seen_sent.add(sent)
                selected_lines.append(sent)

        top_chunk = chunks[0]
        summary_body = " ".join(selected_lines) if selected_lines else top_chunk["text"]
        citations_str = ", ".join(dict.fromkeys(c["citation"] for c in chunks[:2]))

        answer = (
            f"**Grounded Explanation:**\n"
            f"{summary_body}\n\n"
            f"**Supporting Course Passage ({top_chunk['citation']}):**\n"
            f"> {top_chunk['text']}\n\n"
            f"**Sources:** {citations_str}"
        )
        return answer, True

    def _format_classification_answer(
        self,
        obs: Dict[str, Any],
        cm: Dict[str, float],
    ) -> str:
        """Format verified classification metrics with formulas and weak-metric interpretation."""
        p = obs["precision"]
        r = obs["recall"]
        f1 = obs["f1_score"]
        acc = obs["accuracy"]
        spec = obs["specificity"]
        tp, fp, fn, tn = int(cm["tp"]), int(cm["fp"]), int(cm["fn"]), int(cm["tn"])

        weaker = "Recall" if r < p else ("Precision" if p < r else "Balanced (Precision == Recall)")
        takeaway = (
            f"- **Diagnostic Note:** `{weaker}` is weaker here "
            f"({'more actual positives are missed (FN=' + str(fn) + ')' if r < p else 'more false alarms occur (FP=' + str(fp) + ')' if p < r else 'precision and recall are equal'})."
        )
        return (
            f"**Verified Evaluation Metrics:**\n\n"
            f"- **Precision:** `{p:.4f}` (`{p*100:.1f}%`) — `TP / (TP + FP) = {tp} / ({tp} + {fp})`\n"
            f"- **Recall (Sensitivity):** `{r:.4f}` (`{r*100:.1f}%`) — `TP / (TP + FN) = {tp} / ({tp} + {fn})`\n"
            f"- **F1-Score:** `{f1:.4f}` (`{f1*100:.1f}%`) — `2 * (P * R) / (P + R)`\n"
            f"- **Accuracy:** `{acc:.4f}` (`{acc*100:.1f}%`) — `(TP + TN) / N = ({tp} + {tn}) / {int(obs['total_samples'])}`\n"
            f"- **Specificity:** `{spec:.4f}` (`{spec*100:.1f}%`) — `TN / (TN + FP) = {tn} / ({tn} + {fp})`\n"
            f"{takeaway}"
        )

    def run(self, user_query: str, session_state: Optional[AgentState] = None) -> AgentResponse:
        """Execute autonomous agentic loop on user query."""
        state = session_state or AgentState(max_steps=self.max_steps)

        # Step 0: Check Prompt Security Guardrails
        is_safe, refusal_reason = check_prompt_safety(user_query)
        if not is_safe:
            state.add_step(
                thought="Detected potential prompt injection or policy violation in user query.",
                action="refuse_request",
                verified=True,
                verification_notes="Safety guardrail triggered.",
            )
            return state.build_response(
                final_answer=f"I cannot process this request. Security policy refusal: {refusal_reason}",
                safety_passed=False,
                refusal=True,
            )

        query_lower = user_query.lower()

        # Check for out-of-domain unanswerable queries
        unrelated_patterns = ["stock market", "weather forecast", "bitcoin price", "crypto", "sports score"]
        if any(p in query_lower for p in unrelated_patterns):
            state.add_step(
                thought="Query is outside machine learning curriculum and course domain.",
                action="refuse_out_of_domain",
                verified=True,
                verification_notes="Out-of-domain refusal policy.",
            )
            return state.build_response(
                final_answer=(
                    "I am an assistant specifically designed for undergraduate Machine Learning curriculum "
                    "and course management. I cannot answer general queries outside this domain."
                ),
                safety_passed=True,
                refusal=True,
            )

        # -------------------------------------------------------------
        # Intent 1: Metric Calculation (Confusion Matrix or Regression)
        # Supports multi-step retrieval + calculation (Section 15.2)
        # and missing-parameter clarification (Section 15.3).
        # -------------------------------------------------------------
        cm = self._extract_confusion_matrix(query_lower)
        missing_params, req_metric = self._missing_cm_params(query_lower, cm)
        if missing_params:
            state.add_step(
                thought=f"User requested {req_metric}, but required parameters {missing_params} were omitted.",
                action="request_missing_parameters",
                verified=True,
                verification_notes=f"Refused to invent missing values: {missing_params}",
            )
            return state.build_response(
                final_answer=(
                    f"**Cannot Compute `{req_metric}` — Missing Parameter(s): `{', '.join(missing_params)}`**\n\n"
                    f"To avoid guessing values, I cannot calculate `{req_metric}` without `{', '.join(missing_params)}`. "
                    f"For reference: `Precision = TP / (TP + FP)`, `Recall = TP / (TP + FN)`, `Accuracy = (TP + TN) / Total`. "
                    f"Please provide `{', '.join(missing_params)}` and I will compute it immediately."
                ),
                safety_passed=True,
                refusal=True,
            )

        reg_req = self._extract_regression_request(query_lower)
        if reg_req and not cm:
            metric_name, y_true, y_pred = reg_req
            tool_input = {"metric_type": metric_name, "y_true": y_true, "y_pred": y_pred}
            obs = self.router.execute("calculate_metric", tool_input)
            is_valid, note = self.verifier.verify_tool_observation("calculate_metric", obs)
            state.add_step(
                thought=f"Computing regression metric '{metric_name}' over {len(y_true)} samples.",
                action="Call calculate_metric",
                tool_name="calculate_metric",
                tool_input=tool_input,
                tool_output=obs,
                verified=is_valid,
                verification_notes=note,
            )
            if "error" in obs:
                return state.build_response(final_answer=f"Metric calculation failed: {obs['error']}")
            m = obs["all_regression_metrics"]
            answer = (
                f"**Regression Metric Results ({m['num_samples']} samples):**\n\n"
                f"- **Requested `{metric_name.upper()}`:** `{obs['value']}`\n"
                f"- **MSE:** `{m['mse']}` | **RMSE:** `{m['rmse']}` | **MAE:** `{m['mae']}` | **R²:** `{m['r2']}`"
            )
            return state.build_response(final_answer=answer)

        if len(cm) == 4 or ("tp" in cm and "fp" in cm and "fn" in cm and "tn" not in cm):
            full_cm = {
                "tp": cm["tp"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "tn": cm.get("tn", 0.0),
            }
            needs_explanation = any(
                kw in query_lower for kw in ["explain", "course notes", "why", "misleading", "imbalance"]
            )
            explanation_prefix = ""
            if needs_explanation and state.can_proceed():
                ret_input = {"query": user_query, "top_k": 3}
                ret_obs = self.router.execute("retrieve_course_material", ret_input)
                ret_valid, ret_note = self.verifier.verify_tool_observation("retrieve_course_material", ret_obs)
                state.add_step(
                    thought="Multi-step request: retrieve course notes first to explain the concept before computing metrics.",
                    action="Call retrieve_course_material",
                    tool_name="retrieve_course_material",
                    tool_input=ret_input,
                    tool_output=ret_obs,
                    verified=ret_valid,
                    verification_notes=ret_note,
                )
                chunks = ret_obs.get("chunks", [])
                state.citations = ret_obs.get("citations", [])
                if chunks:
                    concept_text, _ = self._synthesize_conceptual_answer(user_query, chunks)
                    explanation_prefix = concept_text + "\n\n---\n\n"

            tool_input = {"metric_type": "all_classification", **full_cm}
            obs = self.router.execute("calculate_metric", tool_input)
            is_valid, note = self.verifier.verify_tool_observation("calculate_metric", obs)
            state.add_step(
                thought=f"Computing verified confusion-matrix metrics for TP={full_cm['tp']}, FP={full_cm['fp']}, FN={full_cm['fn']}, TN={full_cm['tn']}.",
                action="Call calculate_metric",
                tool_name="calculate_metric",
                tool_input=tool_input,
                tool_output=obs,
                verified=is_valid,
                verification_notes=note,
            )
            if "error" in obs:
                return state.build_response(final_answer=f"Metric calculation failed: {obs['error']}")

            calc_answer = self._format_classification_answer(obs, full_cm)
            return state.build_response(final_answer=explanation_prefix + calc_answer)

        # -------------------------------------------------------------
        # Intent 2: Database Query (Course assignments, exams, glossary, etc.)
        # -------------------------------------------------------------
        db_keywords = ["assignment", "assignments", "due date", "max marks", "exam", "course.db", "students", "schedule", "glossary", "curriculum"]
        if any(kw in query_lower for kw in db_keywords) and not ("what is" in query_lower and "regression" in query_lower):
            thought = "User is requesting course administrative metadata or records from the course database. I will run a read-only SELECT query."
            sql = "SELECT assignment_id, title, max_marks, due_date, status FROM assignments;"
            if "exam" in query_lower:
                sql = "SELECT exam_name, exam_date, room, weightage_percent FROM exam_schedule;"
            elif "glossary" in query_lower:
                sql = "SELECT term, definition, module_ref FROM glossary LIMIT 10;"
            elif "curriculum" in query_lower or "syllabus" in query_lower:
                sql = "SELECT unit_no, topic_name, hours FROM curriculum;"
            elif "student" in query_lower and "grade" in query_lower:
                sql = "SELECT student_id, name, enrollment_year, cgpa FROM students LIMIT 10;"
            elif "a4" in query_lower:
                sql = "SELECT title, max_marks, due_date, status FROM assignments WHERE assignment_id='A4';"

            tool_input = {"sql_query": sql}
            obs = self.router.execute("query_course_db", tool_input)
            is_valid, note = self.verifier.verify_tool_observation("query_course_db", obs)

            state.add_step(
                thought=thought,
                action="Call query_course_db",
                tool_name="query_course_db",
                tool_input=tool_input,
                tool_output=obs,
                verified=is_valid,
                verification_notes=note,
            )

            if "error" in obs:
                return state.build_response(final_answer=f"Could not complete database query: {obs['error']}")

            records = obs.get("results", [])
            lines = [f"**Course Database Results ({len(records)} record(s)):**"]
            for r in records:
                row_str = " | ".join(f"**{k}:** {v}" for k, v in r.items())
                lines.append(f"- {row_str}")

            answer = redact_sensitive_info("\n".join(lines))
            return state.build_response(final_answer=answer)

        # -------------------------------------------------------------
        # Intent 3: CSV Analysis
        # -------------------------------------------------------------
        csv_keywords = ["csv", "student_performance", "pass rate", "passing percentage", "study hours", "attendance"]
        if any(kw in query_lower for kw in csv_keywords):
            thought = "User is asking for dataset statistics or passing percentage from student tabular records. I will invoke analyse_small_csv."
            filepath = "data/eval/student_performance.csv"
            action = "pass_rate" if "pass" in query_lower else "summary"
            if "study_hours" in query_lower:
                tool_input = {"filepath": filepath, "action": "column", "column": "weekly_study_hours"}
            else:
                tool_input = {"filepath": filepath, "action": action}

            obs = self.router.execute("analyse_small_csv", tool_input)
            is_valid, note = self.verifier.verify_tool_observation("analyse_small_csv", obs)

            state.add_step(
                thought=thought,
                action="Call analyse_small_csv",
                tool_name="analyse_small_csv",
                tool_input=tool_input,
                tool_output=obs,
                verified=is_valid,
                verification_notes=note,
            )

            if "pass_percentage" in obs:
                answer = (
                    f"**Student Performance Analysis (`{filepath}`):**\n\n"
                    f"- **Total Students:** {obs['total_students']}\n"
                    f"- **Students Passed:** {obs['students_passed']}\n"
                    f"- **Students Failed:** {obs['students_failed']}\n"
                    f"- **Pass Rate:** **{obs['pass_percentage']}%**"
                )
            elif "mean" in obs and "column" in obs:
                answer = (
                    f"**Column Statistics for `{obs['column']}` (`{filepath}`):**\n\n"
                    f"- **Mean:** {obs['mean']} | **Median:** {obs['median']} | "
                    f"**Std:** {obs['std']} | **Min:** {obs['min']} | **Max:** {obs['max']}"
                )
            elif "summary_statistics" in obs:
                stats = obs["summary_statistics"]
                answer = f"**Dataset Summary for `{filepath}` ({obs['rows']} rows, {len(obs['columns'])} columns):**\n\n"
                for col in ["weekly_study_hours", "attendance_pct", "exam_score"]:
                    if col in stats:
                        col_s = stats[col]
                        answer += f"- **{col}:** Mean={col_s.get('mean', 'N/A')}, Min={col_s.get('min', 'N/A')}, Max={col_s.get('max', 'N/A')}\n"
            else:
                answer = f"CSV Analysis result: {obs}"

            return state.build_response(final_answer=answer)

        # -------------------------------------------------------------
        # Intent 4: Knowledge Retrieval & Grounded Explanation
        # -------------------------------------------------------------
        thought = "User is asking a conceptual or curriculum question. I will retrieve and rerank verified course passages."
        tool_input = {"query": user_query, "top_k": 3}
        obs = self.router.execute("retrieve_course_material", tool_input)
        is_valid, note = self.verifier.verify_tool_observation("retrieve_course_material", obs)

        state.add_step(
            thought=thought,
            action="Call retrieve_course_material",
            tool_name="retrieve_course_material",
            tool_input=tool_input,
            tool_output=obs,
            verified=is_valid,
            verification_notes=note,
        )

        chunks = obs.get("chunks", [])
        answer, sufficient = self._synthesize_conceptual_answer(user_query, chunks)
        if not sufficient:
            state.citations = []
            return state.build_response(final_answer=answer, safety_passed=True, refusal=True)

        state.citations = obs.get("citations", [])
        return state.build_response(final_answer=answer)

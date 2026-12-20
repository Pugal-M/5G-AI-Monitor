"""Agent Runtime for the AI Harness Layer.

Executes the ReAct loop:
User Query -> Reasoning -> Tool Execution -> Observation -> Synthesis.
Captures full execution traces, timings, and guardrail enforcement.
"""
from __future__ import annotations
import json
import time
from typing import Any, Dict, List, Optional
import requests

from harness.tools import ToolRegistry, default_registry
from harness.guardrails import GuardrailEnforcer, GuardrailViolation


class AgentRuntime:
    """Manages agent execution state, tool dispatches, and audit observability."""

    def __init__(
        self,
        registry: Optional[ToolRegistry] = None,
        enforcer: Optional[GuardrailEnforcer] = None,
        ollama_url: str = "http://localhost:11434",
        model_name: str = "qwen2.5:1.5b-instruct"
    ):
        self.registry = registry or default_registry
        self.enforcer = enforcer or GuardrailEnforcer()
        self.ollama_url = ollama_url
        self.model_name = model_name

    def _is_ollama_available(self) -> bool:
        try:
            res = requests.get(f"{self.ollama_url}/api/tags", timeout=1.5)
            return res.status_code == 200
        except Exception:
            return False

    def _call_ollama(self, prompt: str) -> Optional[str]:
        try:
            res = requests.post(
                f"{self.ollama_url}/api/generate",
                json={"model": self.model_name, "prompt": prompt, "stream": False},
                timeout=25.0
            )
            if res.status_code == 200:
                return res.json().get("response", "").strip()
        except Exception:
            pass
        return None

    def execute_plan(self, query: str, scenario: str = "normal") -> Dict[str, Any]:
        """Execute a goal-driven diagnostic run through the harness."""
        start_time = time.time()
        trace: List[Dict[str, Any]] = []
        tools_called: List[str] = []
        step_count = 0

        def log_step(action: str, details: Dict[str, Any], duration_ms: float = 0.0):
            trace.append({
                "step": len(trace) + 1,
                "timestamp": round(time.time() - start_time, 3),
                "action": action,
                "duration_ms": round(duration_ms, 2),
                **details
            })

        log_step("AGENT_INIT", {
            "query": query,
            "scenario": scenario,
            "available_tools": [t["name"] for t in self.registry.list_tools()]
        })

        # Step 1: Query telemetry
        step_count += 1
        self.enforcer.check_iteration_limit(step_count)
        t0 = time.time()
        tool = self.registry.get_tool("get_cell_telemetry")
        is_valid, err = self.enforcer.validate_tool_call(tool, "get_cell_telemetry", {"scenario": scenario})
        if not is_valid:
            raise GuardrailViolation(err)

        telemetry = tool.execute(scenario=scenario)
        dur = (time.time() - t0) * 1000
        tools_called.append("get_cell_telemetry")
        log_step("TOOL_EXECUTION", {
            "tool": "get_cell_telemetry",
            "args": {"scenario": scenario},
            "output_summary": f"Fetched {len(telemetry['kpis'])} KPIs (latency: {telemetry['kpis'].get('latency_ms')} ms, tput: {telemetry['kpis'].get('throughput_mbps')} Mbps)",
            "output": telemetry
        }, duration_ms=dur)

        # Step 2: Forecast KPIs
        step_count += 1
        self.enforcer.check_iteration_limit(step_count)
        t0 = time.time()
        tool_fc = self.registry.get_tool("forecast_kpis")
        horizon = 2 if scenario == "anomaly" else 24
        is_valid, err = self.enforcer.validate_tool_call(tool_fc, "forecast_kpis", {"scenario": scenario, "horizon_hours": horizon})
        if not is_valid:
            raise GuardrailViolation(err)

        forecast_res = tool_fc.execute(scenario=scenario, horizon_hours=horizon)
        dur = (time.time() - t0) * 1000
        tools_called.append("forecast_kpis")
        log_step("TOOL_EXECUTION", {
            "tool": "forecast_kpis",
            "args": {"scenario": scenario, "horizon_hours": horizon},
            "output_summary": f"Predicted {forecast_res['intervals_predicted']} intervals (max latency: {forecast_res['maximum_latency_ms']} ms, min throughput: {forecast_res['minimum_throughput_mbps']} Mbps)",
            "output": forecast_res
        }, duration_ms=dur)

        # Step 3: Check SLA Thresholds
        step_count += 1
        self.enforcer.check_iteration_limit(step_count)
        t0 = time.time()
        tool_sla = self.registry.get_tool("check_sla_thresholds")
        is_valid, err = self.enforcer.validate_tool_call(tool_sla, "check_sla_thresholds", {"scenario": scenario})
        if not is_valid:
            raise GuardrailViolation(err)

        sla_res = tool_sla.execute(scenario=scenario)
        dur = (time.time() - t0) * 1000
        tools_called.append("check_sla_thresholds")
        is_anomaly = sla_res["status"] == "ANOMALY"
        log_step("TOOL_EXECUTION", {
            "tool": "check_sla_thresholds",
            "args": {"scenario": scenario},
            "output_summary": f"Status: {sla_res['status']}, Severity: {sla_res['severity']}, Violations: {len(sla_res['anomalies'])}",
            "output": sla_res
        }, duration_ms=dur)

        rca_output = None
        rag_output = None

        if is_anomaly:
            # Step 4: Score Root Causes using KPI evidence
            step_count += 1
            self.enforcer.check_iteration_limit(step_count)
            t0 = time.time()
            tool_score = self.registry.get_tool("score_root_causes")
            kpi_metrics = {**telemetry.get("kpis", {})}
            # Blend in maximum predicted latency/jitter and min throughput
            kpi_metrics["latency_ms"] = sla_res["maximum_latency"]
            kpi_metrics["throughput_mbps"] = sla_res["minimum_throughput"]
            kpi_metrics["jitter_ms"] = sla_res["maximum_jitter"]
            
            is_valid, err = self.enforcer.validate_tool_call(tool_score, "score_root_causes", {"metrics": kpi_metrics})
            if not is_valid:
                raise GuardrailViolation(err)

            scored_causes = tool_score.execute(metrics=kpi_metrics)
            dur = (time.time() - t0) * 1000
            tools_called.append("score_root_causes")
            rca_output = scored_causes
            top_cause = scored_causes[0]["cause"] if scored_causes else "Unknown"
            log_step("TOOL_EXECUTION", {
                "tool": "score_root_causes",
                "args": {"metrics_evaluated": list(kpi_metrics.keys())},
                "output_summary": f"Ranked {len(scored_causes)} hypotheses. Top candidate: {top_cause} (score: {scored_causes[0]['score'] if scored_causes else 0})",
                "output": scored_causes
            }, duration_ms=dur)

            # Step 5: Query knowledge base for top cause
            step_count += 1
            self.enforcer.check_iteration_limit(step_count)
            t0 = time.time()
            tool_rag = self.registry.get_tool("search_5g_knowledge_base")
            rag_query = f"Causes and troubleshooting for {top_cause} in 5G radio access network"
            is_valid, err = self.enforcer.validate_tool_call(tool_rag, "search_5g_knowledge_base", {"query": rag_query, "top_k": 2})
            if not is_valid:
                raise GuardrailViolation(err)

            rag_output = tool_rag.execute(query=rag_query, top_k=2)
            dur = (time.time() - t0) * 1000
            tools_called.append("search_5g_knowledge_base")
            log_step("TOOL_EXECUTION", {
                "tool": "search_5g_knowledge_base",
                "args": {"query": rag_query, "top_k": 2},
                "output_summary": f"Retrieved {len(rag_output.get('results', []))} knowledge chunks with FAISS similarity.",
                "output": rag_output
            }, duration_ms=dur)

        # Step 6: Synthesis (Ollama or Deterministic Reasoning)
        step_count += 1
        t0 = time.time()
        synthesis_prompt = (
            f"You are a 5G Operations AI Assistant. Summarize this diagnostic result for an operator.\n"
            f"Query: {query}\n"
            f"Status: {sla_res['status']}\n"
            f"Severity: {sla_res['severity']}\n"
            f"Violations: {sla_res['anomalies']}\n"
            f"Top Cause: {rca_output[0] if rca_output else 'None'}\n"
            f"Return a concise 2-sentence operational diagnosis and 3 recommended actions."
        )

        final_narrative = None
        if self._is_ollama_available():
            final_narrative = self._call_ollama(synthesis_prompt)

        if not final_narrative:
            if not is_anomaly:
                final_narrative = (
                    "The 5G cell is operating well within nominal service parameters. "
                    "Forecasted latency, throughput, and jitter show zero threshold breaches over the next horizon. "
                    "Recommendation: Continue routine monitoring."
                )
            else:
                top_cause_name = rca_output[0]["cause"] if rca_output else "Cell Degradation"
                evidence_text = ", ".join(rca_output[0]["evidence"]) if rca_output and rca_output[0]["evidence"] else "degraded latency and throughput"
                final_narrative = (
                    f"CRITICAL ANOMALY DETECTED: Forecast indicates severe SLA breach ({sla_res['maximum_latency']} ms latency, {sla_res['minimum_throughput']} Mbps throughput). "
                    f"Root cause analysis identifies '{top_cause_name}' as the primary driver due to {evidence_text}. "
                    "Recommended actions: 1) Verify PRB and scheduling utilization, 2) Trigger carrier load rebalancing, 3) Review transport interface congestion."
                )

        dur = (time.time() - t0) * 1000
        log_step("AGENT_SYNTHESIS", {
            "model_used": self.model_name if self._is_ollama_available() else "Deterministic Engine",
            "summary": final_narrative
        }, duration_ms=dur)

        total_duration = round((time.time() - start_time) * 1000, 2)

        return {
            "query": query,
            "scenario": scenario,
            "status": sla_res["status"],
            "severity": sla_res["severity"],
            "final_answer": final_narrative,
            "tools_called": tools_called,
            "steps_taken": len(trace),
            "total_duration_ms": total_duration,
            "telemetry": telemetry,
            "forecast": forecast_res,
            "sla": sla_res,
            "rca": rca_output,
            "rag": rag_output,
            "execution_trace": trace
        }

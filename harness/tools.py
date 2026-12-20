"""Tool Registry for the 5G AI Harness.

Provides registered, read-only tools that the AI agent can discover and invoke.
"""
from __future__ import annotations
import inspect
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

class Tool:
    def __init__(
        self,
        name: str,
        description: str,
        func: Callable,
        parameters: Dict[str, Any],
        is_read_only: bool = True
    ):
        self.name = name
        self.description = description
        self.func = func
        self.parameters = parameters
        self.is_read_only = is_read_only

    def to_schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "is_read_only": self.is_read_only
        }

    def execute(self, **kwargs) -> Any:
        return self.func(**kwargs)


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, Tool] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: Optional[Dict[str, Any]] = None,
        is_read_only: bool = True
    ):
        def decorator(func: Callable):
            params = parameters or {
                "type": "object",
                "properties": {},
                "required": []
            }
            tool = Tool(
                name=name,
                description=description,
                func=func,
                parameters=params,
                is_read_only=is_read_only
            )
            self._tools[name] = tool
            return func
        return decorator

    def get_tool(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def list_tools(self) -> List[Dict[str, Any]]:
        return [tool.to_schema() for tool in self._tools.values()]

    def has_tool(self, name: str) -> bool:
        return name in self._tools


default_registry = ToolRegistry()


# =====================================================================
# TOOL IMPLEMENTATIONS (WRAPPING 5G CORE SERVICES)
# =====================================================================

@default_registry.register(
    name="get_cell_telemetry",
    description="Fetch the latest 5G cell telemetry snapshot (latency, throughput, jitter, PRB utilization, user count, SINR, and backhaul utilization).",
    parameters={
        "type": "object",
        "properties": {
            "scenario": {
                "type": "string",
                "enum": ["normal", "anomaly"],
                "description": "Whether to query the normal telemetry baseline or an active anomalous cell incident.",
                "default": "normal"
            }
        },
        "required": []
    },
    is_read_only=True
)
def get_cell_telemetry(scenario: str = "normal") -> Dict[str, Any]:
    data_dir = ROOT / "data"
    csv_file = data_dir / ("anomaly_5g.csv" if scenario == "anomaly" else "normal_5g.csv")
    if not csv_file.exists():
        from src.data_generator import save_data
        save_data(data_dir)
    
    df = pd.read_csv(csv_file)
    latest = df.iloc[-1].to_dict()
    
    # If anomaly scenario, include rich incident radio KPIs
    if scenario == "anomaly":
        latest.update({
            "prb_utilization": 94.5,
            "active_users": 185,
            "sinr_db": 19.2,
            "cqi": 12.0,
            "retransmission_rate": 2.8,
            "backhaul_utilization": 54.0,
            "cpu_utilization": 60.0,
            "hardware_alarm": False
        })
    else:
        latest.update({
            "prb_utilization": 48.0,
            "active_users": 65,
            "sinr_db": 24.5,
            "cqi": 14.5,
            "retransmission_rate": 0.4,
            "backhaul_utilization": 32.0,
            "cpu_utilization": 35.0,
            "hardware_alarm": False
        })
    return {
        "timestamp": str(latest.get("timestamp")),
        "scenario": scenario,
        "kpis": {k: v for k, v in latest.items() if k != "timestamp"}
    }


@default_registry.register(
    name="forecast_kpis",
    description="Run the trained Random Forest multi-output regressor to forecast latency, throughput, and jitter ahead in 15-minute intervals.",
    parameters={
        "type": "object",
        "properties": {
            "scenario": {
                "type": "string",
                "enum": ["normal", "anomaly"],
                "description": "Target scenario to forecast.",
                "default": "normal"
            },
            "horizon_hours": {
                "type": "integer",
                "description": "Forecast horizon in hours (e.g., 2 or 24).",
                "default": 2
            }
        },
        "required": []
    },
    is_read_only=True
)
def forecast_kpis(scenario: str = "normal", horizon_hours: int = 2) -> Dict[str, Any]:
    from src.predictor import forecast
    data_dir = ROOT / "data"
    model_path = ROOT / "models" / "random_forest.pkl"
    source = data_dir / ("normal_5g.csv" if scenario == "normal" else "anomaly_5g.csv")
    if not source.exists():
        from src.data_generator import save_data
        save_data(data_dir)
        
    history = pd.read_csv(source)
    if scenario == "anomaly":
        event_rows = history.index[history["is_anomaly"] == 1]
        if len(event_rows) > 0:
            final_event = event_rows[event_rows >= event_rows[-1] - 7]
            history = history.loc[:final_event[4]]
            
    preds = forecast(history, model_path, horizon_hours)
    return {
        "scenario": scenario,
        "horizon_hours": horizon_hours,
        "intervals_predicted": len(preds),
        "maximum_latency_ms": round(float(preds["latency_ms"].max()), 2),
        "minimum_throughput_mbps": round(float(preds["throughput_mbps"].min()), 2),
        "maximum_jitter_ms": round(float(preds["jitter_ms"].max()), 2),
        "summary_predictions": preds.head(4).to_dict("records")
    }


@default_registry.register(
    name="check_sla_thresholds",
    description="Evaluate forecast metrics against deterministic 5G SLA thresholds (Latency <= 50ms, Throughput >= 250Mbps, Jitter <= 10ms).",
    parameters={
        "type": "object",
        "properties": {
            "scenario": {
                "type": "string",
                "enum": ["normal", "anomaly"],
                "description": "Scenario to evaluate.",
                "default": "normal"
            }
        },
        "required": []
    },
    is_read_only=True
)
def check_sla_thresholds(scenario: str = "normal") -> Dict[str, Any]:
    from src.anomaly_agent import check_thresholds
    from src.predictor import forecast
    
    data_dir = ROOT / "data"
    model_path = ROOT / "models" / "random_forest.pkl"
    source = data_dir / ("normal_5g.csv" if scenario == "normal" else "anomaly_5g.csv")
    history = pd.read_csv(source)
    
    horizon = 2 if scenario == "anomaly" else 24
    if scenario == "anomaly":
        event_rows = history.index[history["is_anomaly"] == 1]
        if len(event_rows) > 0:
            final_event = event_rows[event_rows >= event_rows[-1] - 7]
            history = history.loc[:final_event[4]]
            
    preds = forecast(history, model_path, horizon)
    return check_thresholds(preds)


@default_registry.register(
    name="search_5g_knowledge_base",
    description="Search 5G technical documentation using local BGE-M3 embeddings and FAISS index for root-cause diagnosis and recommended actions.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query describing symptoms or suspected issues (e.g., 'cell congestion high PRB utilization')."
            },
            "top_k": {
                "type": "integer",
                "description": "Number of relevant documents to retrieve.",
                "default": 3
            }
        },
        "required": ["query"]
    },
    is_read_only=True
)
def search_5g_knowledge_base(query: str, top_k: int = 3) -> Dict[str, Any]:
    from src.rag_retriever import search
    return search(query, top_k=top_k)


@default_registry.register(
    name="score_root_causes",
    description="Score candidate root-cause hypotheses against actual cell KPIs and penalize contradictions.",
    parameters={
        "type": "object",
        "properties": {
            "metrics": {
                "type": "object",
                "description": "Dictionary of network metrics (prb_utilization, active_users, latency_ms, etc.)."
            }
        },
        "required": ["metrics"]
    },
    is_read_only=True
)
def score_root_causes(metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
    from agents.evidence_scorer import score_root_causes as _score, rank_root_causes as _rank
    scores = _score(metrics)
    ranked = _rank(scores)
    
    output = []
    for cause, details in ranked:
        output.append({
            "cause": cause,
            "score": details["score"],
            "evidence": details["evidence"],
            "contradictions": details["contradictions"]
        })
    return output

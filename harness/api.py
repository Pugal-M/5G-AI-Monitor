"""FastAPI service exposing the 5G AI Harness Layer."""
from __future__ import annotations
from typing import Any, Dict, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from harness.tools import default_registry
from harness.guardrails import GuardrailEnforcer, GuardrailViolation
from harness.runtime import AgentRuntime

app = FastAPI(
    title="5G AI Harness API",
    description="Control and execution harness layer for 5G autonomous network monitoring and diagnosis.",
    version="1.0.0"
)

runtime = AgentRuntime(registry=default_registry, enforcer=GuardrailEnforcer())


class DiagnoseRequest(BaseModel):
    query: str = Field(..., example="Diagnose cell performance and check for latency degradation")
    scenario: str = Field("normal", example="anomaly", description="'normal' or 'anomaly'")


class DirectToolRequest(BaseModel):
    arguments: Dict[str, Any] = Field(default_factory=dict, example={"scenario": "normal"})


@app.get("/v1/health")
def health() -> Dict[str, str]:
    return {"status": "healthy", "service": "5G AI Harness Layer"}


@app.get("/v1/tools")
def list_tools():
    """List all registered tools available to the harness."""
    return {
        "count": len(default_registry.list_tools()),
        "tools": default_registry.list_tools()
    }


@app.post("/v1/agent/diagnose")
def run_diagnosis(request: DiagnoseRequest):
    """Run an autonomous diagnostic investigation through the AI Harness."""
    try:
        result = runtime.execute_plan(query=request.query, scenario=request.scenario)
        return result
    except GuardrailViolation as gv:
        raise HTTPException(status_code=403, detail=f"Guardrail policy violation: {str(gv)}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Harness execution error: {str(exc)}")


@app.post("/v1/tools/{tool_name}/execute")
def execute_tool(tool_name: str, request: DirectToolRequest):
    """Execute a single registered tool with guardrail verification."""
    tool = default_registry.get_tool(tool_name)
    if not tool:
        raise HTTPException(status_code=404, detail=f"Tool '{tool_name}' not found in registry.")

    enforcer = GuardrailEnforcer()
    is_valid, error = enforcer.validate_tool_call(tool, tool_name, request.arguments)
    if not is_valid:
        raise HTTPException(status_code=403, detail=error)

    try:
        output = tool.execute(**request.arguments)
        return {
            "tool": tool_name,
            "status": "success",
            "output": output
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

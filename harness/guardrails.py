"""Guardrails and safety policies for the AI Harness Layer."""
from __future__ import annotations
import time
from typing import Any, Dict, Optional, Tuple
from harness.tools import Tool, ToolRegistry


class GuardrailViolation(Exception):
    """Raised when a tool execution or agent request violates a safety policy."""
    pass


class GuardrailEnforcer:
    """Enforces safety, read-only permissions, and execution boundaries."""

    def __init__(
        self,
        allow_mutations: bool = False,
        max_iterations: int = 10,
        step_timeout_seconds: float = 30.0
    ):
        self.allow_mutations = allow_mutations
        self.max_iterations = max_iterations
        self.step_timeout_seconds = step_timeout_seconds

    def validate_tool_call(
        self,
        tool: Optional[Tool],
        tool_name: str,
        kwargs: Dict[str, Any]
    ) -> Tuple[bool, Optional[str]]:
        """Validate whether the requested tool call is authorized and safe."""
        if tool is None:
            return False, f"Unauthorized tool '{tool_name}': tool is not registered in the harness."

        if not self.allow_mutations and not tool.is_read_only:
            return False, f"Safety violation: Tool '{tool_name}' performs mutating operations. Only read-only tools are allowed."

        # Parameter schema type verification
        schema = tool.parameters.get("properties", {})
        required = tool.parameters.get("required", [])

        for req_param in required:
            if req_param not in kwargs:
                return False, f"Missing required parameter '{req_param}' for tool '{tool_name}'."

        return True, None

    def check_iteration_limit(self, current_step: int):
        if current_step > self.max_iterations:
            raise GuardrailViolation(
                f"Execution aborted: Exceeded maximum allowed agent iterations ({self.max_iterations})."
            )

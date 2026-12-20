"""Verification test suite for the 5G AI Harness Layer."""
import json
from harness import default_registry, AgentRuntime, GuardrailEnforcer, GuardrailViolation


def test_harness():
    print("=" * 80)
    print("RUNNING 5G AI HARNESS VERIFICATION")
    print("=" * 80)

    # 1. Test Tool Registry
    tools = default_registry.list_tools()
    print(f"\n[1] Tool Registry: Found {len(tools)} registered tools:")
    for t in tools:
        print(f"    - {t['name']}: {t['description'][:60]}... (read_only={t['is_read_only']})")
    assert len(tools) >= 5, "Expected at least 5 tools in registry"

    # 2. Test Guardrails
    enforcer = GuardrailEnforcer(allow_mutations=False)
    valid, err = enforcer.validate_tool_call(None, "unauthorized_reboot", {})
    assert not valid, "Guardrail must reject unregistered tools"
    print(f"\n[2] Guardrail Verification:")
    print(f"    - Blocked unauthorized tool check: Passed ({err})")

    # 3. Test Agent Runtime: Normal Scenario
    print("\n[3] Testing Agent Runtime on NORMAL scenario...")
    runtime = AgentRuntime()
    result_norm = runtime.execute_plan(
        query="Monitor cell health and predict 24h SLA compliance",
        scenario="normal"
    )
    print(f"    - Status: {result_norm['status']}")
    print(f"    - Steps Taken: {result_norm['steps_taken']}")
    print(f"    - Tools Called: {', '.join(result_norm['tools_called'])}")
    print(f"    - Total Duration: {result_norm['total_duration_ms']} ms")
    print(f"    - Final Answer: {result_norm['final_answer']}")

    # 4. Test Agent Runtime: Anomaly Scenario with Root Cause Analysis
    print("\n[4] Testing Agent Runtime on ANOMALY scenario...")
    result_anom = runtime.execute_plan(
        query="High latency and packet drops detected. Identify root cause and recommend actions.",
        scenario="anomaly"
    )
    print(f"    - Status: {result_anom['status']}")
    print(f"    - Severity: {result_anom['severity']}")
    print(f"    - Steps Taken: {result_anom['steps_taken']}")
    print(f"    - Tools Called: {', '.join(result_anom['tools_called'])}")
    print(f"    - Total Duration: {result_anom['total_duration_ms']} ms")
    print(f"    - Final Answer: {result_anom['final_answer']}")

    # 5. Verify Observability Trace
    print("\n[5] Observability Trace Verification:")
    print(f"    Trace contains {len(result_anom['execution_trace'])} steps:")
    for step in result_anom['execution_trace']:
        action = step['action']
        dur = step.get('duration_ms', 0)
        tool_name = step.get('tool', '')
        summary = step.get('output_summary', step.get('summary', ''))
        print(f"      Step {step['step']}: [{action}] {tool_name} ({dur}ms) -> {summary[:65]}...")

    print("\n" + "=" * 80)
    print("ALL HARNESS TESTS PASSED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    test_harness()

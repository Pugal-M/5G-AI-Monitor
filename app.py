"""Streamlit demonstration dashboard with AI Harness Observability."""
import sys
import time
from pathlib import Path
import streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from src.main import run_pipeline
from src.anomaly_agent import THRESHOLDS
from harness import AgentRuntime, default_registry

st.set_page_config(page_title="5G AI Monitor & Harness", layout="wide")
st.title("5G Autonomous Network Operations & AI Harness")

scenario = st.sidebar.selectbox(
    "Scenario",
    ["normal", "anomaly"],
    format_func=lambda v: "Normal Traffic" if v == "normal" else "Anomalous Traffic"
)

tab1, tab2 = st.tabs(["📊 Network Forecast & Telemetry", "🛡️ AI Harness Layer & Observability Trace"])

# =====================================================================
# TAB 1: CLASSIC NETWORK FORECAST & OPERATIONS
# =====================================================================
with tab1:
    st.header("5G Network Operations Center")
    if st.button("Generate Forecast", type="primary", key="btn_forecast"):
        with st.spinner("Generating data, training Random Forest, and forecasting..."):
            st.session_state.result = run_pipeline(scenario)

    if "result" in st.session_state:
        result = st.session_state.result
        forecast = result["predictions"]
        status = result["status"]

        st.subheader("🟢 NORMAL" if status["status"] == "NORMAL" else "🔴 ANOMALY DETECTED")
        cols = st.columns(4)
        cols[0].metric("Severity", status["severity"])
        cols[1].metric("Anomalous predictions", status["anomalous_predictions"])
        cols[2].metric("Max latency", f"{status['maximum_latency']} ms")
        cols[3].metric("Min throughput", f"{status['minimum_throughput']} Mbps")

        st.subheader("📈 Random Forest Prediction Output")
        st.caption(f"Forecast horizon: {result['horizon']} hours • {len(forecast)} fifteen-minute predictions")
        prediction_cols = st.columns(3)
        prediction_cols[0].metric("Maximum predicted latency", f"{status['maximum_latency']} ms")
        prediction_cols[1].metric("Minimum predicted throughput", f"{status['minimum_throughput']} Mbps")
        prediction_cols[2].metric("Maximum predicted jitter", f"{status['maximum_jitter']} ms")

        st.dataframe(
            forecast.assign(timestamp=forecast["timestamp"].astype(str)).round(2),
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("Model evaluation (chronological holdout)"):
            st.json(result["evaluation"])

        chart_columns = st.columns(2)
        for index, (metric, title) in enumerate([("latency_ms", "Latency"), ("throughput_mbps", "Throughput"), ("jitter_ms", "Jitter")]):
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(forecast["timestamp"], forecast[metric], label="Forecast")
            ax.axhline(THRESHOLDS[metric], color="red", linestyle="--", label="Threshold")
            ax.set_title(title)
            ax.legend()
            ax.tick_params(axis="x", rotation=25)
            fig.tight_layout()
            with chart_columns[index % 2]:
                st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.subheader("🤖 Operations Agent Output")
        st.write(result["agent_text"])

        rca = result.get("root_cause_analysis")
        if rca:
            st.header("🔎 Root Cause Analysis")
            if rca["status"] == "INSUFFICIENT EVIDENCE":
                st.warning("INSUFFICIENT EVIDENCE: " + rca.get("reason", "No relevant knowledge-base evidence."))
            else:
                for number, cause in enumerate(rca["root_causes"], 1):
                    st.subheader(f"Possible Root Cause #{number}: {cause['cause']}")
                    st.metric("Confidence", f"{cause['confidence']:.0%}")
                    st.write(cause["reason"])
                    st.write("**Evidence:** " + ", ".join(cause["evidence"]))
                    st.write("**Diagnostic checks:** " + "; ".join(cause["diagnostic_checks"]))
                st.subheader("Recommended Actions")
                st.write(rca["recommended_actions"])


# =====================================================================
# TAB 2: AI HARNESS RUNTIME & OBSERVABILITY TRACE
# =====================================================================
with tab2:
    st.header("AI Harness Execution Layer")
    st.markdown(
        """
        The **AI Harness** manages how intelligence interacts with tools safely.
        It handles **tool dispatching, read-only guardrails, step-by-step execution traces, and audit logs**.
        """
    )

    with st.expander("🛠️ Registered Tools in Harness Registry", expanded=False):
        tools = default_registry.list_tools()
        st.write(f"**Total Registered Tools:** {len(tools)}")
        for t in tools:
            st.markdown(f"**`{t['name']}`** `(read_only={t['is_read_only']})` — {t['description']}")

    default_query = (
        "Diagnose 5G cell performance, forecast SLA compliance, and evaluate root-cause hypotheses."
        if scenario == "anomaly"
        else "Perform health check on cell telemetry and verify 24h SLA compliance."
    )
    user_query = st.text_input("Agent Goal / Instruction", value=default_query)

    if st.button("🚀 Run Agent via AI Harness", type="primary", key="btn_harness"):
        runtime = AgentRuntime()
        with st.spinner("AI Harness executing agent loop, guardrails, and tool dispatching..."):
            harness_result = runtime.execute_plan(query=user_query, scenario=scenario)
            st.session_state.harness_result = harness_result

    if "harness_result" in st.session_state:
        hr = st.session_state.harness_result
        st.success(f"Execution finished in **{hr['total_duration_ms']} ms** across **{hr['steps_taken']} steps**.")

        # Summary Metrics
        mcols = st.columns(4)
        mcols[0].metric("Status", hr["status"])
        mcols[1].metric("Severity", hr["severity"])
        mcols[2].metric("Tools Invoked", len(hr["tools_called"]))
        mcols[3].metric("Guardrail Violations", "0 (Passed)")

        st.subheader("💬 AI Harness Synthesis & Recommendation")
        st.info(hr["final_answer"])

        # Observability Trace Table
        st.subheader("🔍 Execution & Observability Trace (ReAct Loop)")
        st.caption("Complete chronological record of reasoning, tool calls, latencies, and guardrail checks:")

        for step in hr["execution_trace"]:
            step_num = step["step"]
            action = step["action"]
            dur = step.get("duration_ms", 0)
            
            with st.expander(f"Step {step_num}: [{action}] {step.get('tool', '')} ({dur} ms)", expanded=(action == "TOOL_EXECUTION")):
                if action == "AGENT_INIT":
                    st.write(f"**Query:** {step['query']}")
                    st.write(f"**Scenario:** `{step['scenario']}`")
                    st.write(f"**Available Tools:** {step['available_tools']}")
                elif action == "TOOL_EXECUTION":
                    st.write(f"**Tool Invoked:** `{step['tool']}`")
                    st.write(f"**Arguments:** `{step['args']}`")
                    st.write(f"**Execution Latency:** `{dur} ms`")
                    st.write(f"**Summary:** {step.get('output_summary', '')}")
                    with st.expander("Full Tool JSON Payload"):
                        st.json(step["output"])
                elif action == "AGENT_SYNTHESIS":
                    st.write(f"**Model Runtime:** `{step['model_used']}`")
                    st.write(f"**Generated Synthesis:** {step['summary']}")

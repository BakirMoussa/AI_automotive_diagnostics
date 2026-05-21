"""
llm/diagnostic_agent.py
-----------------------
Calls a hosted LLM via HuggingFace Inference API to produce two diagnostic
outputs from an anomaly buffer:

  1. Driver message   — plain language, actionable first-aid guidance
  2. Mechanic report  — technical diagnosis with DTC context and repair direction

Supports two models — switch by changing LLM_PROVIDER:
  "deepseek"  →  deepseek-ai/DeepSeek-V4-Pro  (via Novita)
  "glm"       →  zai-org/GLM-5.1              (via Together AI)

Both are accessed through HuggingFace's router using your HF_TOKEN.
No other API keys needed.

Setup:
    Add to your .env file:
        HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxx
"""

import os
import json
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../../.env"))

# ── CONFIG ─────────────────────────────────────────────────────────────────────
# Switch between "deepseek" and "glm" to compare models
LLM_PROVIDER = "glm"

MODELS = {
    "deepseek": "deepseek-ai/DeepSeek-V4-Pro:novita",
    "glm":      "zai-org/GLM-5.1:together",
}

MODEL = MODELS[LLM_PROVIDER]
# ──────────────────────────────────────────────────────────────────────────────

client = InferenceClient(
    api_key=os.environ.get("HF_TOKEN"),
)


# ── KNOWLEDGE BASE ─────────────────────────────────────────────────────────────
KNOWLEDGE_SNIPPETS = {
    "coolant_spike": """
[Technical Reference — Cooling System]
Normal coolant operating range: 85–100°C.
Values above 105°C indicate reduced cooling efficiency.
Values above 115°C indicate a potential critical thermal event.
Common causes: thermostat failure (stuck closed), coolant leak, water pump failure,
blocked radiator, head gasket breach.
Immediate risk: engine detonation, head warp, crankshaft bearing damage.
""",

    "map_maf_break": """
[Technical Reference — Air Intake System]
Under normal operation, manifold pressure (MAP) and mass air flow (MAF) are
positively correlated: higher throttle opening raises both values together.
When MAP drops sharply while MAF remains high or unchanged, this indicates
a physical disconnection in the intake path or a MAP sensor fault.
Possible causes: large intake manifold leak or split hose, MAP sensor wiring fault,
MAP sensor internal failure, throttle body gasket leak.
Impact on engine management: ECU may incorrectly calculate fuel injection,
causing rich/lean misfires and increased emissions.
""",

    "rpm_instability": """
[Technical Reference — Engine Management]
RPM fluctuations beyond ±300 RPM at steady throttle suggest combustion irregularities.
Common causes: ignition coil fault, injector fault, vacuum leak, camshaft sensor fault.
""",
}


def _select_knowledge(anomalous_sensors: list, dtcs: list) -> str:
    sensor_names = [s["sensor"] for s in anomalous_sensors]
    dtc_codes    = [d["code"]   for d in dtcs]

    if "coolant_temp" in sensor_names or "P0217" in dtc_codes:
        return KNOWLEDGE_SNIPPETS["coolant_spike"]

    if ("manifold_pressure" in sensor_names and "mass_air_flow" in sensor_names) \
       or "P0106" in dtc_codes or "P0101" in dtc_codes:
        return KNOWLEDGE_SNIPPETS["map_maf_break"]

    if "rpm" in sensor_names or "P0300" in dtc_codes:
        return KNOWLEDGE_SNIPPETS["rpm_instability"]

    return ""


def _format_buffer_summary(buffer: list, anomalous_sensors: list) -> str:
    if not buffer or not buffer[0]:
        return "Buffer unavailable."

    all_rows = [reading for page in buffer for reading in page]
    if not all_rows:
        return "Buffer empty."

    sensor_names    = [s for s in list(all_rows[0].keys()) if s != "_row_index"]
    anomalous_names = {s["sensor"] for s in anomalous_sensors}

    lines = [f"Buffer: {len(all_rows)} readings across {len(buffer)} pages\n"]
    for sensor in sensor_names:
        values = [r[sensor] for r in all_rows if sensor in r and isinstance(r[sensor], (int, float))]
        if not values:
            continue
        flag = " ← ANOMALOUS" if sensor in anomalous_names else ""
        lines.append(
            f"  {sensor:22s}  min={min(values):8.2f}  max={max(values):8.2f}"
            f"  mean={sum(values)/len(values):8.2f}{flag}"
        )
    return "\n".join(lines)


def _build_prompt(payload: dict, knowledge_snippet: str) -> str:
    buffer_summary    = _format_buffer_summary(payload["buffer"], payload["anomalous_sensors"])
    anomaly_score     = payload["anomaly_score"]
    threshold         = payload["threshold"]
    anomalous_sensors = payload["anomalous_sensors"]
    dtcs              = payload["simulated_dtcs"]

    sensor_list = "\n".join(
        [f"  - {s['sensor']} (reconstruction error: {s['error']:.6f})"
         for s in anomalous_sensors]
    )
    dtc_list = "\n".join(
        [f"  - {d['code']}: {d['description']}" for d in dtcs]
    ) if dtcs else "  None detected"

    knowledge_section = (
        f"\n[Injected Technical Reference]\n{knowledge_snippet}\n"
        if knowledge_snippet else ""
    )

    return f"""You are an automotive diagnostic AI system. An onboard autoencoder has detected an anomaly in a vehicle's sensor data.

## Anomaly Detection Results
- Anomaly score (MSE): {anomaly_score:.5f}  (threshold: {threshold})
- Score ratio: {anomaly_score / threshold:.2f}× above threshold

## Most Anomalous Sensors
{sensor_list}

## Active Fault Codes (DTCs)
{dtc_list}

## Sensor Data Summary (pre/during anomaly window)
{buffer_summary}
{knowledge_section}
## Your Task

Produce a JSON response with exactly these two fields:

1. "driver_message" — A short, calm message for the driver (no technical jargon).
   - Tell them what to LOOK FOR visually (warning lights, smoke, smell, unusual sounds)
   - Tell them what to DO (keep driving carefully / pull over / stop immediately)
   - Suggest visiting a mechanic workshop if needed
   - Maximum 3 sentences. Plain language only.

2. "mechanic_report" — A structured technical report for the workshop technician.
   - State the detected anomaly type and affected sensors
   - List the active DTCs and their likely root causes
   - Suggest a diagnostic sequence (what to check first, second, third)
   - Note any safety-critical concerns
   - Technical language appropriate for a trained automotive technician

3. "severity" — One of: "low", "medium", "high", "critical"

Respond ONLY with valid JSON. No markdown, no explanation outside the JSON.
Example format:
{{
  "driver_message": "...",
  "mechanic_report": "...",
  "severity": "high"
}}"""


def diagnose(payload: dict) -> dict:
    """
    Main entry point. Takes the anomaly payload from the edge device,
    selects the right knowledge context, calls the LLM,
    and returns the parsed driver + mechanic outputs.
    """
    knowledge_snippet = _select_knowledge(
        payload.get("anomalous_sensors", []),
        payload.get("simulated_dtcs",    []),
    )

    prompt = _build_prompt(payload, knowledge_snippet)

    print(f"[LLM] Using provider: {LLM_PROVIDER} ({MODEL})")

    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = response.choices[0].message.content.strip()

    # Strip markdown fences if model wraps response in them
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        result = {
            "driver_message"  : "A vehicle anomaly has been detected. Please visit a mechanic workshop for inspection.",
            "mechanic_report" : f"Autoencoder anomaly detected. LLM response parse failed.\nRaw output:\n{raw}",
            "severity"        : "medium",
        }

    # Tag which model produced this result (useful for comparison)
    result["llm_provider"] = LLM_PROVIDER
    result["llm_model"]    = MODEL

    return result

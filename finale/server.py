from __future__ import annotations

import asyncio
import json
import os
import random
import string
import time
from io import BytesIO
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from pydantic import BaseModel, Field
import importlib
import subprocess
import signal
import shutil
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error
from scipy.stats import ks_2samp


def _gen_job_id(prefix: str) -> str:
    rand = "".join(random.choices(string.ascii_lowercase + string.digits, k=8))
    return f"{prefix}_{int(time.time())}_{rand}"


app = FastAPI(title="Blend Lab API", version="0.1.0")

# CORS for local dev (Vite default port 5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/ShellShowdown2025_DetailedGuide.pdf")
async def get_detailed_guide():
    """Download the detailed guide PDF."""
    pdf_path = Path("ShellShowdown2025_DetailedGuide.pdf")
    if pdf_path.exists():
        return FileResponse(pdf_path)
    else:
        raise HTTPException(status_code=404, detail="PDF not found")


# ---- Mock data / helpers ----

CLAMPING_CONFIG: Dict[str, float] = {
    "BlendProperty1": 0.05,
    "BlendProperty2": 0.02,
    "BlendProperty3": 0.02,
    "BlendProperty4": 0.055,
    "BlendProperty5": 0.025,
    "BlendProperty6": 0.0,
    "BlendProperty7": 0.09,
    "BlendProperty8": 0.08,
    "BlendProperty9": 0.12,
    "BlendProperty10": 0.0,
}


def _mock_predictions(n_rows: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i in range(n_rows):
        row: Dict[str, Any] = {"ID": i}
        for t in range(1, 11):
            val = round(random.uniform(-0.2, 1.2), 6)
            name = f"BlendProperty{t}"
            thresh = CLAMPING_CONFIG.get(name, 0.0)
            row[name] = 0.0 if abs(val) < thresh else val
            row[f"{name}_clamped"] = abs(val) < thresh
        # Simple spec: target 3 and 8 between 0.07 and 0.12
        row["spec_pass"] = (0.07 <= row["BlendProperty3"] <= 0.12) and (0.07 <= row["BlendProperty8"] <= 0.12)
        row["uncertainty"] = round(random.uniform(0.01, 0.1), 3)
        rows.append(row)
    return rows


def _mock_explain() -> Dict[str, Any]:
    features = [
        "Component1_fraction",
        "Component2_fraction",
        "Component3_fraction",
        "Component4_fraction",
        "Component5_fraction",
        "wmean_prop1",
        "wvar_prop3",
        "Component3_Property7",
        "Component5_Property2",
    ]
    def topk():
        vals = [round(random.uniform(-0.2, 0.6), 4) for _ in features]
        pairs = sorted(zip(features, vals), key=lambda x: -abs(x[1]))[:6]
        return [{"feature": f, "shap": v} for f, v in pairs]

    per_target = {f"BlendProperty{i}": topk() for i in range(1, 11)}
    return {
        "catboost": per_target,  # pretend native SHAP
        "tabpfn": per_target,    # approximate perm importance
        "mlp": per_target,       # gradient saliency
    }


# ---- Schemas ----

class PredictRequest(BaseModel):
    fractions: List[float] = Field(..., min_items=5, max_items=5, description="Five fractions summing to 1.0")
    mode: str = Field("ensemble", description="ensemble|fast|edge")
    component_overrides: Optional[Dict[str, float]] = None


class InferenceStartResponse(BaseModel):
    jobId: str


class ExplainRequest(BaseModel):
    row: Optional[Dict[str, Any]] = None
    target: Optional[str] = None
    model: Optional[str] = None


class CopilotQuery(BaseModel):
    mode: str = "general"
    query: str = ""
    context: Optional[Dict[str, Any]] = None


class TrainingStartRequest(BaseModel):
    saved_model_id: str = "best"
    folds: int = 5
    fast_mode: bool = False


class ReportGenerateRequest(BaseModel):
    kind: str = "batch"
    ref: Optional[str] = None
# ---- Data Analysis Chat (LLM) ----

class ChatMessage(BaseModel):
    role: str
    content: str


class DataAnalysisChatRequest(BaseModel):
    analysis: Dict[str, Any]
    messages: List[ChatMessage] = Field(default_factory=list)
    model: Optional[str] = None  # Azure OpenAI deployment name (if omitted, will use env)


def _build_data_analysis_system_prompt(analysis: Dict[str, Any]) -> str:
    stats = analysis.get("stats", {})
    fractions = stats.get("fractions", [])
    targets = stats.get("targets", [])
    missing_pct = stats.get("missing_pct")

    # Summarize target-target correlations (top +/- pairs)
    tgt_corr = analysis.get("targets_corr", [])
    # Build symmetric map and keep upper-triangle unique pairs
    uniq_pairs: List[Dict[str, Any]] = []
    seen = set()
    for c in tgt_corr:
        a, b = c.get("row"), c.get("col")
        if a == b:
            continue
        key = tuple(sorted([a, b]))
        if key in seen:
            continue
        seen.add(key)
        uniq_pairs.append({"a": key[0], "b": key[1], "value": float(c.get("value", 0.0))})
    top_pos = sorted([p for p in uniq_pairs if p["value"] >= 0], key=lambda x: -x["value"])[:10]
    top_neg = sorted([p for p in uniq_pairs if p["value"] < 0], key=lambda x: x["value"])[:10]

    # Baseline difficulty (MAPE)
    baseline_mape = analysis.get("baseline_mape", {})
    hardest = sorted(baseline_mape.items(), key=lambda kv: -kv[1])[:10]
    easiest = sorted(baseline_mape.items(), key=lambda kv: kv[1])[:10]

    # Top correlated features per target (limit per target)
    tfeat = analysis.get("top_feature_corr", {})

    # Clamping info
    clamp_impact = analysis.get("clamp_impact", {})

    # Drift vs reference
    drift = analysis.get("drift")

    def fmt_pct(x: Optional[float]) -> str:
        try:
            return f"{float(x) * 100:.2f}%"
        except Exception:
            return "n/a"

    # Compose a compact, structured system prompt
    lines: List[str] = []
    lines.append("You are a data analysis copilot for the Blend Lab Data Analysis page.")
    lines.append("Use ONLY the provided context to answer questions.")
    lines.append("Style: be very friendly and easy to understand, avoid jargon, do not use markdown, and keep answers concise and to the point.")
    lines.append("If a user asks for something not present, explain the limitation and suggest what is available.")
    lines.append("")
    lines.append("[Dataset Summary]")
    lines.append(f"Rows: {stats.get('num_rows', 'n/a')} | Columns: {stats.get('num_columns', 'n/a')} | Missing%: {fmt_pct(missing_pct)}")
    lines.append(f"Targets ({len(targets)}): {', '.join(targets) if targets else 'n/a'}")
    lines.append(f"Fractions ({len(fractions)}): {', '.join(fractions) if fractions else 'n/a'}")
    lines.append("")
    lines.append("[Target Correlation Matrix]")
    if top_pos:
        lines.append("Top positive correlations:")
        for p in top_pos:
            lines.append(f"- {p['a']} vs {p['b']}: r={p['value']:.3f}")
    if top_neg:
        lines.append("Top negative correlations:")
        for p in top_neg:
            lines.append(f"- {p['a']} vs {p['b']}: r={p['value']:.3f}")
    if not (top_pos or top_neg):
        lines.append("No target correlations available.")
    lines.append("")
    lines.append("[Baseline Difficulty (Ridge 3-fold MAPE)]")
    if hardest:
        lines.append("Hardest targets (higher MAPE):")
        for k, v in hardest:
            lines.append(f"- {k}: MAPE={v:.4f}")
    if easiest:
        lines.append("Easiest targets (lower MAPE):")
        for k, v in easiest:
            lines.append(f"- {k}: MAPE={v:.4f}")
    lines.append("")
    lines.append("[Top Correlated Features per Target]")
    if tfeat:
        for t, rows in list(tfeat.items())[:10]:
            take = rows[:5]
            if not take:
                continue
            items = ", ".join([f"{r.get('feature')}: |r|={float(r.get('corr', 0.0)):.3f}" for r in take])
            lines.append(f"- {t}: {items}")
    else:
        lines.append("No feature correlations available.")
    lines.append("")
    lines.append("[Clamping Proximity]")
    if clamp_impact:
        for t in targets:
            if t in clamp_impact:
                lines.append(f"- {t}: share below clamp threshold ≈ {fmt_pct(clamp_impact.get(t, 0.0))}")
    else:
        lines.append("No clamping info available.")
    lines.append("")
    lines.append("[Distribution Notes]")
    lines.append("Histogram data for component fractions and targets is available (bins + counts). Use it to discuss distribution shape qualitatively (e.g., skewed, multi-modal) upon request.")
    lines.append("")
    lines.append("[Drift vs Default Train]")
    if drift:
        for d in drift[:15]:
            lines.append(f"- {d.get('feature')}: KS={float(d.get('ks', 0.0)):.4f}")
    else:
        lines.append("No drift analysis available for this dataset.")
    lines.append("")
    lines.append("Guidelines: Be concise and friendly, explain terms (correlation, MAPE, KS) in simple words when needed, no markdown, and tie explanations to practical actions.")

    return "\n".join(lines)


def _get_azure_client():
    try:
        from openai import AzureOpenAI  # local import to avoid hard dependency at import time
    except Exception as e:
        raise HTTPException(status_code=500, detail="Azure OpenAI SDK is not installed. Please add 'openai' to requirements.")
    api_key = os.environ.get("AZURE_OPENAI_API_KEY","")
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT","https://ai-mayanksingh22987947ai826255956475.cognitiveservices.azure.com")
    api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
    if not api_key or not endpoint:
        raise HTTPException(status_code=500, detail="Azure OpenAI is not configured (missing env vars)")
    return AzureOpenAI(api_key=api_key, azure_endpoint=endpoint, api_version=api_version)


@app.post("/data-analysis/chat")
async def data_analysis_chat(req: DataAnalysisChatRequest) -> Dict[str, Any]:
    system_prompt = _build_data_analysis_system_prompt(req.analysis)
    # Assemble messages: system + prior chat
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    # Coerce and filter incoming messages to avoid empty items arriving from clients
    sanitized: List[Dict[str, str]] = []
    for m in (req.messages or []):
        role = m.role if m.role in ("system", "user", "assistant") else "user"
        content = m.content
        if not isinstance(content, str):
            try:
                content = json.dumps(content, ensure_ascii=False)
            except Exception:
                content = ""
        content = (content or "").strip()
        if content:
            sanitized.append({"role": role, "content": content})
    # Keep only a reasonable window of chat history
    if len(sanitized) > 24:
        sanitized = sanitized[-24:]
    messages.extend(sanitized)

    # Call Azure OpenAI
    try:
        client = _get_azure_client()
        deployment = req.model or os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1")
        resp = client.chat.completions.create(model=deployment, messages=messages)
        if not (resp and getattr(resp, "choices", None)):
            return {"message": {"role": "assistant", "content": "Sorry, I could not generate a response right now."}}
        text = resp.choices[0].message.content
        return {"message": {"role": "assistant", "content": text or ""}}
    except HTTPException:
        raise
    except Exception as e:
        # Log internally in a real app
        return {"message": {"role": "assistant", "content": "LLM call failed. Please try again later."}, "error": str(e)}


# ---- Live Blend Chat (LLM) ----

class LiveBlendChatRequest(BaseModel):
    row: Dict[str, Any]
    predictions: Optional[Dict[str, Any]] = None
    shap: Optional[Dict[str, Any]] = None
    mlp_gxi: Optional[Dict[str, Any]] = None
    messages: List[ChatMessage] = Field(default_factory=list)
    model: Optional[str] = None


def _build_live_blend_system_prompt(row: Dict[str, Any], predictions: Optional[Dict[str, Any]], shap: Optional[Dict[str, Any]], mlp_gxi: Optional[Dict[str, Any]]) -> str:
    # Inputs summary
    frac_items = sorted([(k, row.get(k)) for k in row.keys() if k.endswith("_fraction")], key=lambda kv: kv[0])
    # Show first 12 properties for brevity
    prop_items = [(k, row.get(k)) for k in row.keys() if "_Property" in k]
    try:
        prop_items.sort(key=lambda kv: (int(kv[0].split("_Property")[-1]), kv[0]))
    except Exception:
        prop_items.sort(key=lambda kv: kv[0])
    prop_items = prop_items[:12]

    # Predictions summary
    preds_items: List[tuple] = []
    if predictions:
        preds_items = sorted([(k, predictions.get(k)) for k in predictions.keys() if str(k).startswith("BlendProperty")], key=lambda kv: int(str(kv[0]).replace("BlendProperty", "")))

    # SHAP summary (MLP/TabPFN contributions per target)
    shap_lines: List[str] = []
    if shap:
        for tn in sorted([k for k in shap.keys() if str(k).startswith("BlendProperty")], key=lambda s: int(str(s).replace("BlendProperty", ""))):
            s = shap.get(tn) or {}
            sv = s.get("shap") or {}
            mlp = sv.get("mlp")
            pfn = sv.get("tabpfn")
            if mlp is None and pfn is None:
                continue
            line = f"- {tn}: MLP={float(mlp):.3f} | TabPFN={float(pfn):.3f}" if (mlp is not None and pfn is not None) else f"- {tn}: contributions available"
            shap_lines.append(line)

    # Gradient x Input summary for fractions and top properties per target
    gxi_lines: List[str] = []
    if mlp_gxi:
        summary = (mlp_gxi.get("summary") or {})
        fr = summary.get("fractions") or (mlp_gxi.get("fractions") or {})
        props = summary.get("properties") or summary.get("top_props") or {}
        for i in range(1, 11):
            tn = f"BlendProperty{i}"
            fr_map = fr.get(tn) or {}
            if isinstance(fr_map, dict) and fr_map:
                top_fr = sorted(fr_map.items(), key=lambda kv: -abs(float(kv[1] or 0)))[:3]
                fr_txt = ", ".join([f"{k}={(float(v)>=0 and '+' or '')+format(float(v), '.3f')}" for k, v in top_fr])
            else:
                fr_txt = "n/a"
            prop_list: List[tuple] = []
            p = props.get(tn)
            if isinstance(p, list):
                for o in p:
                    if isinstance(o, dict) and "feature" in o:
                        prop_list.append((str(o.get("feature")), float(o.get("value") or 0)))
                    elif isinstance(o, (list, tuple)) and len(o) >= 2:
                        prop_list.append((str(o[0]), float(o[1] or 0)))
            elif isinstance(p, dict):
                prop_list.extend([(str(k), float(v or 0)) for k, v in p.items()])
            prop_list = sorted(prop_list, key=lambda kv: -abs(kv[1]))[:3]
            props_txt = ", ".join([f"{k}={(v>=0 and '+' or '')+format(v, '.3f')}" for k, v in prop_list]) if prop_list else "n/a"
            gxi_lines.append(f"- {tn}: Fractions: {fr_txt} | Properties: {props_txt}")

    lines: List[str] = []
    lines.append("You are a data copilot for the Live Blend page, helping non-technical users interpret a single prediction.")
    lines.append("Use ONLY the provided context.")
    lines.append("Style: be very friendly and easy to understand, avoid jargon, do not use markdown, and keep answers concise and to the point.")
    lines.append("")
    lines.append("[Manual Inputs]")
    if frac_items:
        lines.append("Fractions:")
        for k, v in frac_items:
            try:
                lines.append(f"- {k}: {float(v):.3f}")
            except Exception:
                lines.append(f"- {k}: {v}")
    if prop_items:
        lines.append("Some component properties:")
        for k, v in prop_items:
            try:
                lines.append(f"- {k}: {float(v):.3f}")
            except Exception:
                lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("[Predictions]")
    if preds_items:
        for k, v in preds_items:
            try:
                lines.append(f"- {k}: {float(v):.3f}")
            except Exception:
                lines.append(f"- {k}: {v}")
    else:
        lines.append("No predictions available.")
    lines.append("")
    lines.append("[Explainability]")
    if shap_lines:
        lines.append("CatBoost contributions (aggregated):")
        lines.extend(shap_lines)
    else:
        lines.append("CatBoost contributions: n/a")
    if gxi_lines:
        lines.append("Gradient × Input (top impacts):")
        lines.extend(gxi_lines)
    else:
        lines.append("Gradient × Input: n/a")
    lines.append("")
    lines.append("Guidelines: Explain which inputs drive which predictions and how to adjust fractions/properties to move a target in simple words, no markdown, friendly and to the point.")
    return "\n".join(lines)


@app.post("/live-blend/chat")
async def live_blend_chat(req: LiveBlendChatRequest) -> Dict[str, Any]:
    system_prompt = _build_live_blend_system_prompt(req.row or {}, req.predictions, req.shap, req.mlp_gxi)
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    sanitized: List[Dict[str, str]] = []
    for m in (req.messages or []):
        role = m.role if m.role in ("system", "user", "assistant") else "user"
        content = m.content
        if not isinstance(content, str):
            try:
                content = json.dumps(content, ensure_ascii=False)
            except Exception:
                content = ""
        content = (content or "").strip()
        if content:
            sanitized.append({"role": role, "content": content})
    if len(sanitized) > 24:
        sanitized = sanitized[-24:]
    messages.extend(sanitized)

    try:
        client = _get_azure_client()
        deployment = req.model or os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1")
        resp = client.chat.completions.create(model=deployment, messages=messages)
        if not (resp and getattr(resp, "choices", None)):
            return {"message": {"role": "assistant", "content": "Sorry, I could not generate a response right now."}}
        text = resp.choices[0].message.content
        return {"message": {"role": "assistant", "content": text or ""}}
    except HTTPException:
        raise
    except Exception as e:
        return {"message": {"role": "assistant", "content": "LLM call failed. Please try again later."}, "error": str(e)}

# ---- Routes ----

@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "healthy"}


@app.get("/models")
async def list_models() -> Dict[str, Any]:
    models_root = Path(__file__).parent / "models"
    result: List[Dict[str, Any]] = []
    if models_root.exists():
        for p in sorted([d for d in models_root.iterdir() if d.is_dir()]):
            status_file = p / "STATUS.txt"
            status = status_file.read_text().strip() if status_file.exists() else "READY"
            modes: List[str] = []
            if (p / "mlp_ind").exists():
                modes.append("edge")
            if (p / "tabpfn_stage2").exists():
                modes.extend(["fast", "deep"])  # both supported per user rule
            result.append({
                "id": p.name,
                "status": status,
                "modes_supported": sorted(list(set(modes))),
            })
    return {"models": result}


@app.post("/predict")
async def predict(req: PredictRequest) -> Dict[str, Any]:
    # Mock: ignore input and return one row of predictions
    row = _mock_predictions(1)[0]
    return {"predictions": row}


@app.post("/inference/start", response_model=InferenceStartResponse)
async def start_inference(file: UploadFile = File(...), mode: str = "ensemble") -> InferenceStartResponse:
    # In a real impl, store file and dispatch a background job
    job_id = _gen_job_id("infer")
    return InferenceStartResponse(jobId=job_id)


@app.get("/inference/{job_id}/result")
async def get_inference_result(job_id: str, rows: int = 25) -> Dict[str, Any]:
    # Return mocked predictions
    data = _mock_predictions(rows)
    return {"jobId": job_id, "rows": data}


@app.websocket("/ws/infer/{job_id}")
async def ws_infer(ws: WebSocket, job_id: str):
    await ws.accept()
    try:
        for i in range(0, 101, 10):
            evt = {
                "type": "progress",
                "jobId": job_id,
                "percent": i,
                "stage": random.choice(["upload", "parsing", "mlp", "tabpfn", "catboost", "clamp", "finalizing"]),
                "metric_update": {"val_mape": round(random.uniform(10, 40), 3)},
            }
            await ws.send_text(json.dumps(evt))
            await asyncio.sleep(0.4)
        await ws.send_text(json.dumps({"type": "completed", "jobId": job_id}))
        await ws.close()
    except WebSocketDisconnect:
        return


@app.post("/train/start")
async def start_train(req: TrainingStartRequest) -> Dict[str, Any]:
    job_id = _gen_job_id("train")
    return {"jobId": job_id, "saved_model_id": req.saved_model_id, "folds": req.folds, "fast_mode": req.fast_mode}


@app.websocket("/ws/train/{job_id}")
async def ws_train(ws: WebSocket, job_id: str):
    await ws.accept()
    try:
        epochs = 30
        for e in range(epochs + 1):
            evt = {
                "type": "metric_update",
                "jobId": job_id,
                "epoch": e,
                "train_loss": round(1.0 / (e + 1) + random.uniform(0, 0.05), 4),
                "val_mape": {f"BlendProperty{i}": round(random.uniform(2, 45), 3) for i in range(1, 11)},
                "status": "running" if e < epochs else "completed",
            }
            await ws.send_text(json.dumps(evt))
            await asyncio.sleep(0.3)
        await ws.close()
    except WebSocketDisconnect:
        return


@app.post("/explain")
async def explain(req: ExplainRequest) -> Dict[str, Any]:
    return {"explanations": _mock_explain()}


@app.post("/report/generate")
async def generate_report(req: ReportGenerateRequest) -> Dict[str, Any]:
    job_id = _gen_job_id("report")
    return {"jobId": job_id, "kind": req.kind, "ref": req.ref}


@app.websocket("/ws/report/{job_id}")
async def ws_report(ws: WebSocket, job_id: str):
    await ws.accept()
    try:
        for i in range(0, 101, 20):
            await ws.send_text(json.dumps({"type": "progress", "jobId": job_id, "percent": i}))
            await asyncio.sleep(0.3)
        await ws.send_text(json.dumps({"type": "pdf_ready", "jobId": job_id}))
        await ws.close()
    except WebSocketDisconnect:
        return


@app.get("/report/{job_id}.pdf")
async def get_report_pdf(job_id: str):
    # Lightweight in-memory PDF
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except Exception:
        # If reportlab isn't installed, return a plain text stream with PDF mime for demo
        content = f"Report {job_id} (install reportlab for real PDF)".encode()
        return StreamingResponse(BytesIO(content), media_type="application/pdf")

    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    textobject = c.beginText(72, 720)
    textobject.textLine(f"Blend Lab Report: {job_id}")
    textobject.textLine("")
    textobject.textLine("This is a mocked PDF report.")
    c.drawText(textobject)
    c.showPage()
    c.save()
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="application/pdf")


@app.post("/copilot/query")
async def copilot(req: CopilotQuery) -> Dict[str, Any]:
    reply = "Here's a quick take based on the current context. This is a mocked response."
    actions: List[Dict[str, Any]] = []
    if req.mode == "blend":
        actions.append({"type": "adjust_fraction", "component": 3, "delta": -0.05})
    return {"reply": reply, "actions": actions}


# ---------------- Data Analysis ----------------

DATA_DIR = Path(__file__).parent / "data"
CSV_HEADER: Optional[List[str]] = None
SAMPLES_50: List[Dict[str, Any]] = []

# Preload header and 50 sample rows (first 50 rows) from test.csv
try:
    test_csv = DATA_DIR / "test.csv"
    if test_csv.exists():
        df_samples = pd.read_csv(test_csv)
        CSV_HEADER = list(df_samples.columns)
        SAMPLES_50 = df_samples.head(50).to_dict(orient="records")
except Exception:
    CSV_HEADER = None
    SAMPLES_50 = []


def _columns_by_role(df: pd.DataFrame) -> Dict[str, List[str]]:
    frac_cols = [c for c in df.columns if c.endswith("_fraction")] or list(df.columns[:5])
    target_cols = [c for c in df.columns if c.startswith("BlendProperty")]
    # Component properties often follow Component{1..5}_Property{1..10}
    prop_cols = [c for c in df.columns if "_Property" in c and c not in target_cols]
    feature_cols = [c for c in df.columns if c not in target_cols]
    return {
        "fractions": frac_cols,
        "targets": target_cols,
        "properties": prop_cols,
        "features": feature_cols,
    }


def _hist(series: pd.Series, bins: int = 40) -> Dict[str, Any]:
    values = series.replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
    if values.size == 0:
        return {"bins": [], "counts": []}
    counts, edges = np.histogram(values, bins=bins)
    bins_mids = ((edges[:-1] + edges[1:]) / 2.0).tolist()
    return {"bins": bins_mids, "counts": counts.tolist()}


def _ridge_baseline_mape(df: pd.DataFrame, feature_cols: List[str], target_cols: List[str]) -> Dict[str, float]:
    X = df[feature_cols].to_numpy()
    out: Dict[str, float] = {}
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    for t in target_cols:
        y = df[t].to_numpy()
        fold_scores: List[float] = []
        for tr, va in kf.split(X):
            model = Ridge(alpha=1.0)
            model.fit(X[tr], y[tr])
            pred = model.predict(X[va])
            score = float(mean_absolute_percentage_error(np.abs(y[va]) + 1e-12, np.abs(pred) + 1e-12))
            fold_scores.append(score)
        out[t] = float(np.mean(fold_scores))
    return out


def _top_feature_corr(df: pd.DataFrame, feature_cols: List[str], target_cols: List[str], top_k: int = 8) -> Dict[str, List[Dict[str, Any]]]:
    # Compute correlations efficiently
    corr = df[feature_cols + target_cols].corr(method="pearson").loc[feature_cols, target_cols]
    result: Dict[str, List[Dict[str, Any]]] = {}
    for t in target_cols:
        s = corr[t].abs().sort_values(ascending=False).head(top_k)
        result[t] = [{"feature": idx, "corr": float(val)} for idx, val in s.items()]
    return result


def _targets_corr(df: pd.DataFrame, target_cols: List[str]) -> List[Dict[str, Any]]:
    c = df[target_cols].corr().round(4)
    out: List[Dict[str, Any]] = []
    for i, ti in enumerate(target_cols):
        for j, tj in enumerate(target_cols):
            out.append({"row": ti, "col": tj, "value": float(c.iloc[i, j])})
    return out


def _ks_drift(upload_df: pd.DataFrame, ref_df: pd.DataFrame, feature_cols: List[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for f in feature_cols:
        a = ref_df[f].replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
        b = upload_df[f].replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
        if len(a) == 0 or len(b) == 0:
            stat = 0.0
        else:
            stat = float(ks_2samp(a, b).statistic)
        rows.append({"feature": f, "ks": stat})
    rows.sort(key=lambda x: -x["ks"])
    return rows[:15]


def _analyze_dataframe(df: pd.DataFrame, ref_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    roles = _columns_by_role(df)
    frac_cols, target_cols, feature_cols = roles["fractions"], roles["targets"], roles["features"]

    # Basic stats
    stats = {
        "num_rows": int(df.shape[0]),
        "num_columns": int(df.shape[1]),
        "missing_pct": float(df.isna().mean().mean()),
        "fractions": frac_cols,
        "targets": target_cols,
    }

    # Histograms for fractions and targets
    frac_hists = {c: _hist(df[c], bins=40) for c in frac_cols}
    tgt_hists = {c: _hist(df[c], bins=40) for c in target_cols}

    # Top feature correlations per target
    top_corr = _top_feature_corr(df, feature_cols, target_cols)

    # Target-target correlation matrix
    tgt_corr = _targets_corr(df, target_cols)

    # Baseline difficulty via Ridge 3-fold MAPE
    baseline_mape = _ridge_baseline_mape(df, feature_cols, target_cols)

    # Clamping proximity (share of target values below threshold)
    clamp_impact = {}
    for t in target_cols:
        th = CLAMPING_CONFIG.get(t, 0.0)
        if th > 0:
            v = df[t].abs().to_numpy()
            clamp_impact[t] = float((v < th).mean())
        else:
            clamp_impact[t] = 0.0

    # Drift vs reference (if provided)
    drift = None
    if ref_df is not None:
        drift = _ks_drift(df, ref_df, frac_cols + [c for c in feature_cols if c not in frac_cols][:50])

    return {
        "stats": stats,
        "fraction_hist": frac_hists,
        "target_hist": tgt_hists,
        "top_feature_corr": top_corr,
        "targets_corr": tgt_corr,
        "baseline_mape": baseline_mape,
        "clamp_impact": clamp_impact,
        "drift": drift,
    }


@app.get("/data-analysis/default")
async def data_analysis_default() -> Dict[str, Any]:
    csv_path = DATA_DIR / "train.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find default dataset at {csv_path}")
    df = pd.read_csv(csv_path)
    return _analyze_dataframe(df)


@app.post("/data-analysis/upload")
async def data_analysis_upload(file: UploadFile = File(...)) -> Dict[str, Any]:
    content = await file.read()
    df = pd.read_csv(BytesIO(content))
    # Compare against default train.csv for drift
    ref_path = DATA_DIR / "train.csv"
    ref_df = pd.read_csv(ref_path) if ref_path.exists() else None
    return _analyze_dataframe(df, ref_df)


@app.get("/live-samples")
async def live_samples() -> Dict[str, Any]:
    return {"rows": SAMPLES_50, "columns": CSV_HEADER}


# ---------------- Model Train/Infer orchestration ----------------

CURRENT_JOB: Optional[Dict[str, Any]] = None


def _ensure_free_or_raise():
    """Restrict to a single concurrent TRAINING job. Inference is always allowed."""
    global CURRENT_JOB
    if CURRENT_JOB is not None and CURRENT_JOB.get("type") == "training":
        raise HTTPException(status_code=409, detail=f"Training in progress for {CURRENT_JOB['model_id']}")


def _tail_file(path: Path, tail: int = 200) -> List[str]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            lines = f.readlines()
        return [ln.rstrip("\n") for ln in lines[-tail:]]
    except Exception:
        return []


def _model_paths(model_id: str) -> Dict[str, Path]:
    root = Path(__file__).parent / "models" / model_id
    return {
        "root": root,
        "status": root / "STATUS.txt",
        "train_log": root / "training_logs.jsonl",
        "infer_log": root / "inference_logs.jsonl",
        "results": root / "results.csv",
        "input": root / "input.csv",
        "pid": root / "TRAINING_PID",
    }


def _mode_flags(mode: str) -> Dict[str, bool]:
    if mode == "edge":
        return {"edge_mode": True, "fast_mode": True}
    if mode == "fast":
        return {"edge_mode": False, "fast_mode": True}
    if mode == "deep":
        return {"edge_mode": False, "fast_mode": False}
    raise HTTPException(status_code=400, detail="invalid mode")


def _import_brain():
    try:
        return importlib.import_module("finale.brain")
    except Exception:
        return importlib.import_module("brain")


@app.get("/models/{model_id}/status")
async def model_status(model_id: str, kind: Optional[str] = None, tail: int = 200) -> Dict[str, Any]:
    paths = _model_paths(model_id)
    status = paths["status"].read_text().strip() if paths["status"].exists() else "READY"
    logs: Dict[str, Any] = {}
    if kind in ("training", None):
        logs["training"] = _tail_file(paths["train_log"], tail)
    if kind in ("inference", None):
        logs["inference"] = _tail_file(paths["infer_log"], tail)
    return {"model_id": model_id, "status": status, "logs": logs}


@app.get("/models/{model_id}/results.csv")
async def download_results(model_id: str):
    paths = _model_paths(model_id)
    if not paths["results"].exists():
        raise HTTPException(status_code=404, detail="results.csv not found")
    return StreamingResponse(paths["results"].open("rb"), media_type="text/csv")


@app.post("/models/{model_id}/train/start")
async def start_model_training(model_id: str, mode: str = "fast") -> Dict[str, Any]:
    _ensure_free_or_raise()
    flags = _mode_flags(mode)
    paths = _model_paths(model_id)
    paths["root"].mkdir(parents=True, exist_ok=True)

    # mark job (training lock)
    global CURRENT_JOB
    CURRENT_JOB = {"type": "training", "model_id": model_id, "mode": mode, "started_at": time.time()}

    # launch separate process so we can cancel it later
    cmd = [
        os.environ.get("PYTHON", "python"),
        "-m",
        "worker_train",
        "--model_id", model_id,
        "--mode", mode,
    ]
    proc = subprocess.Popen(cmd, cwd=str(Path(__file__).parent))
    paths["pid"].write_text(str(proc.pid))
    CURRENT_JOB["pid"] = proc.pid

    async def _watch():
        while True:
            await asyncio.sleep(1.0)
            ret = proc.poll()
            if ret is not None:
                try:
                    if paths["pid"].exists():
                        paths["pid"].unlink(missing_ok=True)  # type: ignore
                except Exception:
                    pass
                break
        global CURRENT_JOB
        CURRENT_JOB = None

    asyncio.create_task(_watch())
    return {"jobId": _gen_job_id("train"), "model_id": model_id, "mode": mode}


@app.post("/models/{model_id}/infer/start")
async def start_model_inference(model_id: str, mode: str = "fast", file: UploadFile = File(...)) -> Dict[str, Any]:
    # allow inference only when model is READY
    paths = _model_paths(model_id)
    status = paths["status"].read_text().strip() if paths["status"].exists() else "READY"
    if status not in ("READY",):
        raise HTTPException(status_code=409, detail=f"Model status is {status}; try later")

    brain = _import_brain()
    flags = _mode_flags(mode)
    paths["root"].mkdir(parents=True, exist_ok=True)

    # save input
    data = await file.read()
    paths["input"].write_bytes(data)

    def _run():
        try:
            df = pd.read_csv(paths["input"])  # expects ID column etc.
            preds_df = brain.infer(df, saved_model_id=model_id, fast_mode=flags["fast_mode"], edge_mode=flags["edge_mode"])  # writes logs/status
            preds_df.to_csv(paths["results"], index=False)
        except Exception as e:
            paths["status"].write_text(f"READY")
            global CURRENT_JOB
            CURRENT_JOB = None
            raise e

    # Inference can run regardless of CURRENT_JOB
    asyncio.get_event_loop().run_in_executor(None, _run)
    return {"jobId": _gen_job_id("infer"), "model_id": model_id, "mode": mode}


@app.post("/models/{model_id}/infer/single")
async def infer_single_row(model_id: str, mode: str = "fast", payload: Dict[str, Any] = None) -> Dict[str, Any]:
    paths = _model_paths(model_id)
    status = paths["status"].read_text().strip() if paths["status"].exists() else "READY"
    if status not in ("READY",):
        raise HTTPException(status_code=409, detail=f"Model status is {status}; try later")
    if not payload:
        raise HTTPException(status_code=400, detail="Missing payload")

    # Build single-row dataframe from payload and required columns
    if CSV_HEADER is None:
        raise HTTPException(status_code=500, detail="Server missing CSV header")
    row = {col: 0 for col in CSV_HEADER}
    row.update(payload)
    # Ensure ID set
    row["ID"] = 0
    df = pd.DataFrame([row], columns=CSV_HEADER)

    brain = _import_brain()
    flags = _mode_flags(mode)
    paths["root"].mkdir(parents=True, exist_ok=True)

    # Save input as CSV for consistency
    paths["input"].write_text(df.to_csv(index=False))

    def _run():
        try:
            # Use SHAP-enabled single row path
            preds_df, shap_payload = brain.infer_with_shap_single(df, saved_model_id=model_id, fast_mode=flags["fast_mode"], edge_mode=flags["edge_mode"])  # writes logs/status
            preds_df.to_csv(paths["results"], index=False)
            # Persist SHAP for frontend to fetch alongside results if needed
            (paths["root"] / "shap_single.json").write_text(json.dumps(shap_payload))
            # Always compute MLP Gradient x Input (works in all modes)
            gxi = brain.compute_mlp_gxi_single(df, saved_model_id=model_id)
            (paths["root"] / "mlp_gxi_single.json").write_text(json.dumps(gxi))
        except Exception as e:
            paths["status"].write_text(f"READY")
            raise e

    asyncio.get_event_loop().run_in_executor(None, _run)
    return {"jobId": _gen_job_id("infer"), "model_id": model_id, "mode": mode}


@app.get("/models/{model_id}/shap_single.json")
async def get_shap_single(model_id: str):
    paths = _model_paths(model_id)
    p = paths["root"] / "shap_single.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="shap_single.json not found")
    return JSONResponse(json.loads(p.read_text()))


@app.get("/models/{model_id}/mlp_gxi_single.json")
async def get_mlp_gxi_single(model_id: str):
    paths = _model_paths(model_id)
    p = paths["root"] / "mlp_gxi_single.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="mlp_gxi_single.json not found")
    return JSONResponse(json.loads(p.read_text()))


@app.post("/models/{model_id}/train/cancel")
async def cancel_model_training(model_id: str, delete: bool = True) -> Dict[str, Any]:
    global CURRENT_JOB
    paths = _model_paths(model_id)
    pid_text = paths["pid"].read_text().strip() if paths["pid"].exists() else None
    if pid_text is None and not (CURRENT_JOB and CURRENT_JOB.get("type") == "training" and CURRENT_JOB.get("model_id") == model_id):
        raise HTTPException(status_code=404, detail="No active training for this model")

    pid = None
    try:
        pid = int(pid_text) if pid_text else int(CURRENT_JOB.get("pid"))  # type: ignore
    except Exception:
        pid = None

    if pid is not None:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pid = None
        # wait up to 5 seconds
        for _ in range(10):
            await asyncio.sleep(0.5)
            try:
                os.kill(pid, 0)  # type: ignore
                alive = True
            except Exception:
                alive = False
            if not alive:
                break
        if pid is not None:
            try:
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass

    try:
        paths["status"].write_text("CANCELED")
        if paths["pid"].exists():
            paths["pid"].unlink(missing_ok=True)  # type: ignore
    except Exception:
        pass

    if delete:
        try:
            tomb = paths["root"].with_name(paths["root"].name + ".__del__")
            if paths["root"].exists():
                paths["root"].rename(tomb)
                shutil.rmtree(tomb, ignore_errors=True)
        except Exception:
            pass

    if CURRENT_JOB and CURRENT_JOB.get("type") == "training" and CURRENT_JOB.get("model_id") == model_id:
        CURRENT_JOB = None

    return {"ok": True}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=True)



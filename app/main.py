from pathlib import Path
from typing import Any, Dict

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.engine import (
    DataLoader,
    SessionState,
    TrainingEngine,
    SHAPExplainer,
    PermutationExplainer,
)

app = FastAPI(title="Minimal AutoML Dashboard")

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
CONFIG_DIR = BASE_DIR / "data" / "configs"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "app" / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))

loader = DataLoader()
session = SessionState()
trainer = TrainingEngine(outputs_dir=str(BASE_DIR / "outputs"))
shap_explainer = SHAPExplainer()
perm_explainer = PermutationExplainer()


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.post("/api/load")
async def load_data(file: UploadFile = File(...)):
    try:
        save_path = UPLOAD_DIR / file.filename
        content = await file.read()
        save_path.write_bytes(content)

        df = loader.load(save_path)
        session.load_dataframe(df, str(save_path))

        return {
            "status": "ok",
            "dataset": session.dataset_state.as_dict(),
            "columns": session.column_states(),
            "preview": session.preview(20),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/state")
def get_state():
    try:
        session.ensure_data()
        return {
            "dataset": session.dataset_state.as_dict(),
            "columns": session.column_states(),
            "preview": session.preview(20),
            "training_config": {
                "task_type": session.training_config.task_type,
                "eval_metric": session.training_config.eval_metric,
                "selected_models": session.training_config.selected_models,
                "selected_feature_bank": session.training_config.selected_feature_bank,
                "time_limit": session.training_config.time_limit,
            },
            "experiments": [exp.as_dict() for exp in session.experiments.values()],
            "training_job": session.training_job.as_dict(),
        }
    except Exception as e:
        return {
            "status": "empty",
            "message": str(e),
            "training_job": session.training_job.as_dict(),
        }


@app.post("/api/set-target")
async def set_target(payload: Dict[str, Any]):
    try:
        session.set_target(payload["column"])
        return {
            "status": "ok",
            "columns": session.column_states(),
            "preview": session.preview(20),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/toggle-disabled")
async def toggle_disabled(payload: Dict[str, Any]):
    try:
        session.toggle_disabled(payload["column"])
        return {
            "status": "ok",
            "columns": session.column_states(),
            "preview": session.preview(20),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    
@app.post("/api/set-time-column")
async def set_time_column(payload: Dict[str, Any]):
    try:
        session.set_time_column(payload["column"])
        return {
            "status": "ok",
            "columns": session.column_states(),
            "preview": session.preview(20),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/configure")
async def configure(payload: Dict[str, Any]):
    try:
        cfg = session.training_config

        if "task_type" in payload:
            cfg.task_type = payload["task_type"]

        if "eval_metric" in payload:
            cfg.eval_metric = payload["eval_metric"] or None

        if "selected_models" in payload:
            cfg.selected_models = payload["selected_models"]

        if "selected_feature_bank" in payload:
            cfg.selected_feature_bank = payload["selected_feature_bank"]

        if "time_limit" in payload:
            cfg.time_limit = int(payload["time_limit"])

        if "split_mode" in payload:
            cfg.split_mode = payload["split_mode"]

        if "test_ratio" in payload:
            cfg.test_ratio = float(payload["test_ratio"])

        return {"status": "ok"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/compute-features")
async def compute_features(payload: Dict[str, Any]):
    try:
        selected = payload.get("selected_feature_bank", [])
        session.apply_feature_bank_from_raw(selected)

        return {
            "status": "ok",
            "columns": session.column_states(),
            "preview": session.preview(20),
            "dataset": session.dataset_state.as_dict(),
            "training_config": {
                "selected_feature_bank": session.training_config.selected_feature_bank
            },
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/save-data-config")
async def save_data_config(payload: Dict[str, Any]):
    try:
        filename = payload.get("filename", "data_config.json")
        if not filename.endswith(".json"):
            filename += ".json"

        save_path = CONFIG_DIR / filename
        saved_path = session.save_data_config(save_path)

        return {
            "status": "ok",
            "config_path": saved_path,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/load-data-config")
async def load_data_config(file: UploadFile = File(...)):
    try:
        save_path = CONFIG_DIR / file.filename
        content = await file.read()
        save_path.write_bytes(content)

        payload = session.load_data_config(save_path)

        return {
            "status": "ok",
            "loaded_config": payload,
            "dataset": session.dataset_state.as_dict(),
            "columns": session.column_states(),
            "preview": session.preview(20),
            "training_config": {
                "task_type": session.training_config.task_type,
                "eval_metric": session.training_config.eval_metric,
                "selected_models": session.training_config.selected_models,
                "selected_feature_bank": session.training_config.selected_feature_bank,
                "time_limit": session.training_config.time_limit,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/train/start")
async def train_start():
    try:
        job = trainer.run_training_job(session)
        return {"status": "ok", "job": job.as_dict()}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/train/status")
def train_status():
    return {"status": "ok", "job": session.training_job.as_dict()}


@app.get("/api/experiments")
def list_experiments():
    return {
        "experiments": [exp.as_dict() for exp in session.experiments.values()]
    }


@app.get("/api/experiments/{experiment_id}")
def get_experiment(experiment_id: str):
    if experiment_id not in session.experiments:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return {"status": "ok", "experiment": session.experiments[experiment_id].as_dict()}


@app.post("/api/analyze")
async def analyze(payload: Dict[str, Any]):
    try:
        experiment_id = payload["experiment_id"]
        models = payload.get("models", [])
        explainer_type = payload.get("explainer_type", "shap")

        if experiment_id not in session.experiments:
            raise ValueError("Experiment not found.")

        experiment = session.experiments[experiment_id]

        if explainer_type == "shap":
            df = shap_explainer.run(experiment, session, model_names=models)
        elif explainer_type == "permutation":
            df = perm_explainer.run(experiment, session, model_names=models)
        else:
            raise ValueError("Unknown explainer type.")

        df = df.replace({pd.NA: None, float("nan"): None})

        return {
            "status": "ok",
            "rows": df.to_dict(orient="records"),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
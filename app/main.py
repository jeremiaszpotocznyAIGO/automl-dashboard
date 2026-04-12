from pathlib import Path
from typing import Any, Dict

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile, Request, Query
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
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "app" / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))

loader = DataLoader()
session = SessionState()
trainer = TrainingEngine(outputs_dir=str(OUTPUT_DIR))
shap_explainer = SHAPExplainer()
perm_explainer = PermutationExplainer()

# discover saved experiments on startup
session.experiments.update(trainer.discover_experiments())


def _training_config_payload():
    return {
        "task_type": session.training_config.task_type,
        "eval_metric": session.training_config.eval_metric,
        "selected_models": session.training_config.selected_models,
        "selected_feature_bank": session.training_config.selected_feature_bank,
        "time_limit": session.training_config.time_limit,
        "split_mode": session.training_config.split_mode,
        "test_ratio": session.training_config.test_ratio,
    }


def _dataset_summary_payload():
    session.ensure_data()
    rows, cols = session.df.shape

    type_counts = {
        "numerical": 0,
        "categorical": 0,
        "time": 0,
        "disabled": 0,
        "computed": 0,
        "preprocessed": 0,
        "y": 0,
        "x": 0,
    }

    for col in session.column_states():
        props = set(col.get("properties", []))
        if "Numerical" in props:
            type_counts["numerical"] += 1
        if "Categorical" in props:
            type_counts["categorical"] += 1
        if "Time" in props:
            type_counts["time"] += 1
        if "Disabled" in props:
            type_counts["disabled"] += 1
        if "Computed" in props:
            type_counts["computed"] += 1
        if "Preprocessed" in props:
            type_counts["preprocessed"] += 1
        if "Y" in props:
            type_counts["y"] += 1
        if "X" in props:
            type_counts["x"] += 1

    return {
        "shape": {"rows": int(rows), "cols": int(cols)},
        "type_counts": type_counts,
    }


def _restore_session_from_run_config(run_config_path: str | Path):
    run_config_path = Path(run_config_path)
    payload = pd.read_json(run_config_path).to_dict() if False else None  # no-op to keep lint quiet
    import json

    cfg = json.loads(run_config_path.read_text(encoding="utf-8"))
    data_path = Path(cfg["oryginal_data_path"])

    df = loader.load(data_path)
    session.load_dataframe(df, str(data_path))
    session.load_data_config(run_config_path)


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
            "training_config": _training_config_payload(),
            "summary": _dataset_summary_payload(),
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
            "training_config": _training_config_payload(),
            "experiments": [exp.as_dict() for exp in session.experiments.values()],
            "training_job": session.training_job.as_dict(),
            "summary": _dataset_summary_payload(),
        }
    except Exception as e:
        return {
            "status": "empty",
            "message": str(e),
            "training_job": session.training_job.as_dict(),
            "experiments": [exp.as_dict() for exp in session.experiments.values()],
        }


@app.post("/api/set-target")
async def set_target(payload: Dict[str, Any]):
    try:
        session.set_target(payload["column"])
        return {
            "status": "ok",
            "columns": session.column_states(),
            "preview": session.preview(20),
            "dataset": session.dataset_state.as_dict(),
            "summary": _dataset_summary_payload(),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/set-time-column")
async def set_time_column(payload: Dict[str, Any]):
    try:
        session.set_time_column(payload.get("column"))
        return {
            "status": "ok",
            "columns": session.column_states(),
            "preview": session.preview(20),
            "dataset": session.dataset_state.as_dict(),
            "summary": _dataset_summary_payload(),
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
            "dataset": session.dataset_state.as_dict(),
            "summary": _dataset_summary_payload(),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/set-column-type")
async def set_column_type(payload: Dict[str, Any]):
    try:
        session.set_column_type_override(payload["column"], payload["override"])
        return {
            "status": "ok",
            "columns": session.column_states(),
            "preview": session.preview(20),
            "dataset": session.dataset_state.as_dict(),
            "summary": _dataset_summary_payload(),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/clear-column-type")
async def clear_column_type(payload: Dict[str, Any]):
    try:
        session.clear_column_type_override(payload["column"])
        return {
            "status": "ok",
            "columns": session.column_states(),
            "preview": session.preview(20),
            "dataset": session.dataset_state.as_dict(),
            "summary": _dataset_summary_payload(),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/set-ml-parsing")
async def set_ml_parsing(payload: Dict[str, Any]):
    try:
        session.set_ml_parsing_enabled(bool(payload.get("enabled", False)))
        return {
            "status": "ok",
            "columns": session.column_states(),
            "preview": session.preview(20),
            "dataset": session.dataset_state.as_dict(),
            "training_config": _training_config_payload(),
            "summary": _dataset_summary_payload(),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/filter-values")
def get_filter_values(column: str = Query(...)):
    try:
        values = session.get_filter_values(column)
        return {"status": "ok", "column": column, "values": values}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/add-filter")
async def add_filter(payload: Dict[str, Any]):
    try:
        session.add_filter(payload["column"], payload.get("values", []))
        return {
            "status": "ok",
            "columns": session.column_states(),
            "preview": session.preview(20),
            "dataset": session.dataset_state.as_dict(),
            "summary": _dataset_summary_payload(),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/remove-filter")
async def remove_filter(payload: Dict[str, Any]):
    try:
        session.remove_filter(payload["column"])
        return {
            "status": "ok",
            "columns": session.column_states(),
            "preview": session.preview(20),
            "dataset": session.dataset_state.as_dict(),
            "summary": _dataset_summary_payload(),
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
            "training_config": _training_config_payload(),
            "summary": _dataset_summary_payload(),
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

        return {"status": "ok", "config_path": saved_path}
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
            "training_config": _training_config_payload(),
            "summary": _dataset_summary_payload(),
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
    # refresh discovery to include folders created outside current process
    discovered = trainer.discover_experiments()
    session.experiments.update(discovered)
    return {"experiments": [exp.as_dict() for exp in session.experiments.values()]}


@app.get("/api/experiments/{experiment_id}")
def get_experiment(experiment_id: str):
    discovered = trainer.discover_experiments()
    session.experiments.update(discovered)

    if experiment_id not in session.experiments:
        raise HTTPException(status_code=404, detail="Experiment not found.")

    exp = session.experiments[experiment_id]

    restored = False
    restore_message = None
    if exp.run_config_path and Path(exp.run_config_path).exists():
        try:
            _restore_session_from_run_config(exp.run_config_path)
            restored = True
            restore_message = f"Restored data and modeling state from {exp.run_config_path}"
        except Exception as e:
            restore_message = f"Experiment found, but restore failed: {e}"

    response = {
        "status": "ok",
        "experiment": exp.as_dict(),
        "restored": restored,
        "restore_message": restore_message,
    }

    if restored:
        response.update(
            {
                "dataset": session.dataset_state.as_dict(),
                "columns": session.column_states(),
                "preview": session.preview(20),
                "training_config": _training_config_payload(),
                "summary": _dataset_summary_payload(),
            }
        )

    return response


@app.post("/api/analyze")
async def analyze(payload: Dict[str, Any]):
    try:
        experiment_id = payload["experiment_id"]
        models = payload.get("models", [])
        explainer_type = payload.get("explainer_type", "shap")

        discovered = trainer.discover_experiments()
        session.experiments.update(discovered)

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
        return {"status": "ok", "rows": df.to_dict(orient="records")}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
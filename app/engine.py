from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Literal
import json
import threading

import numpy as np
import pandas as pd
import shap

from autogluon.tabular import TabularPredictor


TaskType = Literal["classification", "regression"]
SplitMode = Literal["random", "time"]
ColumnTypeOverride = Literal["categorical", "numerical"]


# --------------------------------------------------
# Data classes
# --------------------------------------------------
@dataclass
class DatasetState:
    source_path: Optional[str] = None
    file_type: Optional[str] = None
    columns: List[str] = field(default_factory=list)
    raw_columns: List[str] = field(default_factory=list)
    target_column: Optional[str] = None
    time_column: Optional[str] = None
    disabled_columns: List[str] = field(default_factory=list)
    computed_feature_columns: List[str] = field(default_factory=list)
    column_type_overrides: Dict[str, str] = field(default_factory=dict)
    filters: List[Dict[str, Any]] = field(default_factory=list)
    ml_parsing_enabled: bool = False
    preprocessed_columns: Dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingConfig:
    task_type: TaskType = "classification"
    eval_metric: Optional[str] = None
    selected_models: List[str] = field(default_factory=lambda: ["GBM", "RF"])
    selected_feature_bank: List[str] = field(default_factory=list)
    time_limit: int = 60
    split_mode: SplitMode = "random"
    test_ratio: float = 0.2

    def build_hyperparameters(self) -> Dict[str, dict]:
        supported = {"CAT", "GBM", "XGB", "RF", "XT", "NN_TORCH", "TABM", "FASTAI"}
        return {m: {} for m in self.selected_models if m in supported}


@dataclass
class ExperimentRecord:
    experiment_id: str
    predictor_path: str
    label: str
    task_type: str
    eval_metric: Optional[str]
    models: List[str]
    selected_feature_bank: List[str]
    disabled_columns: List[str]
    split_mode: str
    test_ratio: float
    time_column: Optional[str]
    leaderboard: List[Dict[str, Any]]
    leaderboard_csv_path: str
    run_config_path: Optional[str] = None
    experiment_meta_path: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingJobState:
    job_id: Optional[str] = None
    status: str = "idle"
    current_model: Optional[str] = None
    selected_models: List[str] = field(default_factory=list)
    completed_models: List[str] = field(default_factory=list)
    leaderboard_rows: List[Dict[str, Any]] = field(default_factory=list)
    message: str = ""
    experiment_id: Optional[str] = None
    leaderboard_csv_path: Optional[str] = None
    error: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


# --------------------------------------------------
# Data loading
# --------------------------------------------------
class DataLoader:
    SUPPORTED_SUFFIXES = {".csv", ".xlsx", ".xls", ".parquet"}

    def load(self, path: str | Path) -> pd.DataFrame:
        path = Path(path)
        suffix = path.suffix.lower()

        if suffix not in self.SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported file type: {suffix}")

        if suffix == ".csv":
            return pd.read_csv(path)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(path)
        if suffix == ".parquet":
            return pd.read_parquet(path)

        raise ValueError(f"Unsupported file type: {suffix}")


# --------------------------------------------------
# Feature bank
# --------------------------------------------------
class RowFeatureBank:
    AVAILABLE = {"mean", "min", "max"}
    OUTPUT_MAP = {
        "mean": "fb_mean",
        "min": "fb_min",
        "max": "fb_max",
    }

    @classmethod
    def validate(cls, selected: List[str]) -> List[str]:
        return [f for f in selected if f in cls.AVAILABLE]

    @classmethod
    def output_columns_for(cls, selected: List[str]) -> List[str]:
        selected = cls.validate(selected)
        return [cls.OUTPUT_MAP[s] for s in selected]

    @classmethod
    def compute_from_base(
        cls,
        base_df: pd.DataFrame,
        selected: List[str],
        exclude_columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        selected = cls.validate(selected)
        exclude_columns = set(exclude_columns or [])

        out = base_df.copy()

        numeric_cols = [
            c for c in out.columns
            if c not in exclude_columns and pd.api.types.is_numeric_dtype(out[c])
        ]

        for col in cls.OUTPUT_MAP.values():
            if col in out.columns:
                out = out.drop(columns=[col], errors="ignore")

        if not selected:
            return out

        if not numeric_cols:
            for f in selected:
                out[cls.OUTPUT_MAP[f]] = np.nan
            return out

        arr = out[numeric_cols].to_numpy(dtype=float)

        if "mean" in selected:
            out["fb_mean"] = np.nanmean(arr, axis=1)
        if "min" in selected:
            out["fb_min"] = np.nanmin(arr, axis=1)
        if "max" in selected:
            out["fb_max"] = np.nanmax(arr, axis=1)

        return out


# --------------------------------------------------
# Session state
# --------------------------------------------------
class SessionState:
    def __init__(self):
        self.dataset_state = DatasetState()
        self.training_config = TrainingConfig()
        self.raw_df: Optional[pd.DataFrame] = None
        self.df: Optional[pd.DataFrame] = None
        self.experiments: Dict[str, ExperimentRecord] = {}
        self.training_job = TrainingJobState()
        self._lock = threading.Lock()

    def ensure_data(self):
        if self.df is None or self.raw_df is None:
            raise ValueError("No dataset loaded.")

    def load_dataframe(self, df: pd.DataFrame, source_path: str):
        source = Path(source_path)
        self.raw_df = df.copy()
        self.df = df.copy()

        self.dataset_state = DatasetState(
            source_path=str(source),
            file_type=source.suffix.lower(),
            columns=list(self.df.columns),
            raw_columns=list(self.raw_df.columns),
            target_column=None,
            time_column=None,
            disabled_columns=[],
            computed_feature_columns=[],
            column_type_overrides={},
            filters=[],
            ml_parsing_enabled=False,
            preprocessed_columns={},
        )

        self.training_config = TrainingConfig()

    def refresh_columns(self):
        self.ensure_data()
        self.dataset_state.columns = list(self.df.columns)

    def _rebuild_working_dataframe(self):
        self.apply_feature_bank_from_raw(self.training_config.selected_feature_bank)

    def set_target(self, column: str):
        self.ensure_data()
        if column not in self.raw_df.columns:
            raise ValueError(f"Column not found: {column}")
        self.dataset_state.target_column = column
        if column in self.dataset_state.disabled_columns:
            self.dataset_state.disabled_columns.remove(column)
        self._rebuild_working_dataframe()

    def set_time_column(self, column: Optional[str]):
        self.ensure_data()

        if column is None or column == "":
            self.dataset_state.time_column = None
            if self.training_config.split_mode == "time":
                self.training_config.split_mode = "random"
            self._rebuild_working_dataframe()
            return

        if column not in self.raw_df.columns:
            raise ValueError(f"Column not found: {column}")
        if self.dataset_state.target_column == column:
            raise ValueError("Time column cannot be the same as target column.")
        if column in self.dataset_state.disabled_columns:
            self.dataset_state.disabled_columns.remove(column)

        self.dataset_state.column_type_overrides.pop(column, None)
        self.dataset_state.time_column = column
        self._rebuild_working_dataframe()

    def toggle_disabled(self, column: str):
        self.ensure_data()
        if column not in self.df.columns and column not in self.raw_df.columns:
            raise ValueError(f"Column not found: {column}")
        if self.dataset_state.target_column == column:
            raise ValueError("Target column cannot be disabled.")
        if self.dataset_state.time_column == column:
            raise ValueError("Time column cannot be disabled.")

        if column in self.dataset_state.disabled_columns:
            self.dataset_state.disabled_columns.remove(column)
        else:
            self.dataset_state.disabled_columns.append(column)

        self._rebuild_working_dataframe()

    def set_column_type_override(self, column: str, override: ColumnTypeOverride):
        self.ensure_data()
        if column not in self.raw_df.columns:
            raise ValueError(f"Column not found: {column}")
        if override not in {"categorical", "numerical"}:
            raise ValueError("override must be 'categorical' or 'numerical'")
        if self.dataset_state.time_column == column:
            raise ValueError("Time column cannot be manually set as categorical or numerical.")

        self.dataset_state.column_type_overrides[column] = override
        self._rebuild_working_dataframe()

    def clear_column_type_override(self, column: str):
        self.ensure_data()
        self.dataset_state.column_type_overrides.pop(column, None)
        self._rebuild_working_dataframe()

    def set_ml_parsing_enabled(self, enabled: bool):
        self.ensure_data()
        self.dataset_state.ml_parsing_enabled = bool(enabled)
        self._rebuild_working_dataframe()

    def add_filter(self, column: str, values: List[str]):
        self.ensure_data()
        if column not in self.raw_df.columns:
            raise ValueError(f"Column not found: {column}")
        if not values:
            raise ValueError("No filter values provided.")

        filt = {
            "column": column,
            "type": "categorical_in",
            "values": [str(v) for v in values],
        }

        replaced = False
        new_filters = []
        for existing in self.dataset_state.filters:
            if existing.get("column") == column:
                new_filters.append(filt)
                replaced = True
            else:
                new_filters.append(existing)

        if not replaced:
            new_filters.append(filt)

        self.dataset_state.filters = new_filters
        self._rebuild_working_dataframe()

    def remove_filter(self, column: str):
        self.ensure_data()
        self.dataset_state.filters = [
            f for f in self.dataset_state.filters
            if f.get("column") != column
        ]
        self._rebuild_working_dataframe()

    def get_filtered_raw_df(self, exclude_filter_column: Optional[str] = None) -> pd.DataFrame:
        self.ensure_data()
        df = self.raw_df.copy()

        for filt in self.dataset_state.filters:
            col = filt.get("column")
            ftype = filt.get("type")
            vals = filt.get("values", [])

            if col == exclude_filter_column:
                continue

            if col not in df.columns:
                continue

            if ftype == "categorical_in":
                allowed = {str(v) for v in vals}
                df = df[df[col].astype(str).isin(allowed)].copy()

        return df

    def get_filter_values(self, column: str) -> List[str]:
        self.ensure_data()
        if column not in self.raw_df.columns:
            raise ValueError(f"Column not found: {column}")

        df = self.get_filtered_raw_df(exclude_filter_column=column)
        values = df[column].dropna().astype(str).unique().tolist()
        return sorted(values)

    @staticmethod
    def _clean_numeric_like_series(series: pd.Series) -> pd.Series:
        s = series.astype(str).str.strip().str.lower()
        s = (
            s.str.replace(",", "", regex=False)
             .str.replace(r"^\s*[<>]=?\s*", "", regex=True)
             .str.replace(r"\s+", "", regex=True)
        )
        return s

    def _ml_parse_numeric_like_columns(self, df: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, str]]:
        out = df.copy()
        affected: Dict[str, str] = {}

        protected = {
            self.dataset_state.target_column,
            self.dataset_state.time_column,
            *self.dataset_state.disabled_columns,
        }
        na_strings = {"", "nan", "na", "null", "none", "n/a", "missing"}

        for col in out.columns:
            if col in protected:
                continue
            if col in self.dataset_state.column_type_overrides:
                continue
            if pd.api.types.is_numeric_dtype(out[col]):
                continue
            if pd.api.types.is_datetime64_any_dtype(out[col]):
                continue

            if not (
                pd.api.types.is_object_dtype(out[col]) or
                pd.api.types.is_string_dtype(out[col]) or
                str(out[col].dtype) == "category"
            ):
                continue

            s = out[col]
            if s.dropna().empty:
                continue

            cleaned = self._clean_numeric_like_series(s)
            is_na_like = cleaned.isin(na_strings)
            parsed = pd.to_numeric(cleaned, errors="coerce")

            valid_mask = ~is_na_like
            valid_total = int(valid_mask.sum())
            if valid_total == 0:
                continue

            valid_parsed = int(parsed[valid_mask].notna().sum())
            parse_ratio = valid_parsed / valid_total

            if parse_ratio >= 0.7:
                out[col] = pd.to_numeric(cleaned, errors="coerce")
                affected[col] = "numerical"

        return out, affected

    def _apply_preprocessing(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        affected: Dict[str, str] = {}

        if self.dataset_state.ml_parsing_enabled:
            out, affected = self._ml_parse_numeric_like_columns(out)

        self.dataset_state.preprocessed_columns = affected
        return out

    def _apply_type_overrides(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        overrides = self.dataset_state.column_type_overrides

        for col, kind in overrides.items():
            if col not in out.columns:
                continue
            if self.dataset_state.time_column == col:
                continue

            if kind == "categorical":
                out[col] = out[col].astype("category")
            elif kind == "numerical":
                cleaned = self._clean_numeric_like_series(out[col])
                out[col] = pd.to_numeric(cleaned, errors="coerce")

        return out

    def apply_feature_bank_from_raw(self, selected_features: List[str]):
        self.ensure_data()

        selected_features = RowFeatureBank.validate(selected_features)
        self.training_config.selected_feature_bank = selected_features

        base_df = self.get_filtered_raw_df()
        base_df = self._apply_preprocessing(base_df)
        base_df = self._apply_type_overrides(base_df)

        label = self.dataset_state.target_column
        time_col = self.dataset_state.time_column
        disabled = set(self.dataset_state.disabled_columns)

        exclude_columns = set(disabled)
        if label:
            exclude_columns.add(label)
        if time_col:
            exclude_columns.add(time_col)

        recomputed = RowFeatureBank.compute_from_base(
            base_df,
            selected=selected_features,
            exclude_columns=list(exclude_columns),
        )

        self.df = recomputed.copy()
        self.dataset_state.computed_feature_columns = RowFeatureBank.output_columns_for(selected_features)

        existing_cols = set(self.df.columns)
        self.dataset_state.disabled_columns = [
            c for c in self.dataset_state.disabled_columns
            if c in existing_cols and c != self.dataset_state.target_column and c != self.dataset_state.time_column
        ]

        self.refresh_columns()

    def build_effective_dataframe(self, label: Optional[str] = None) -> pd.DataFrame:
        self.ensure_data()

        effective = self.df.copy()
        label = label or self.dataset_state.target_column
        time_col = self.dataset_state.time_column

        drop_cols = [
            c for c in self.dataset_state.disabled_columns
            if c in effective.columns and c != label and c != time_col
        ]
        effective = effective.drop(columns=drop_cols, errors="ignore")
        effective = self._apply_type_overrides(effective)
        return effective

    def preview(self, n: int = 20) -> List[Dict[str, Any]]:
        self.ensure_data()
        safe_df = self.df.head(n).copy()
        safe_df = safe_df.replace({np.nan: None})
        return safe_df.to_dict(orient="records")

    def _infer_type_property(self, col: str) -> Optional[str]:
        if col == self.dataset_state.time_column:
            return None

        override = self.dataset_state.column_type_overrides.get(col)
        if override == "categorical":
            return "Categorical"
        if override == "numerical":
            return "Numerical"

        if col in self.dataset_state.preprocessed_columns:
            return "Numerical"

        if col in self.df.columns:
            series = self.df[col]
        elif col in self.raw_df.columns:
            series = self.raw_df[col]
        else:
            return "Unknown"

        if pd.api.types.is_numeric_dtype(series):
            return "Numerical"
        return "Categorical"

    def _infer_origin_property(self, col: str) -> str:
        if col in self.dataset_state.computed_feature_columns:
            return "Computed"
        if col in self.dataset_state.preprocessed_columns:
            return "Preprocessed"
        return "Raw"

    def column_states(self) -> List[Dict[str, Any]]:
        self.ensure_data()

        target = self.dataset_state.target_column
        time_col = self.dataset_state.time_column
        disabled = set(self.dataset_state.disabled_columns)

        out = []
        for c in self.df.columns:
            props: List[str] = []

            if c == target:
                props.append("Y")
            else:
                props.append("X")
            if c in disabled:
                props.append("Disabled")

            if c == time_col:
                props.append("Time")
            else:
                type_prop = self._infer_type_property(c)
                if type_prop:
                    props.append(type_prop)

            props.append(self._infer_origin_property(c))

            out.append(
                {
                    "name": c,
                    "properties": props,
                    "dtype": str(self.df[c].dtype),
                }
            )

        return out

    def export_run_config(self) -> Dict[str, Any]:
        self.ensure_data()
        column_type_overrides = {
            k: v for k, v in self.dataset_state.column_type_overrides.items()
            if k != self.dataset_state.time_column
        }
        return {
            "oryginal_data_path": self.dataset_state.source_path,
            "y_column": self.dataset_state.target_column,
            "time_column": self.dataset_state.time_column,
            "disabled_features": self.dataset_state.disabled_columns,
            "feature_bank": self.training_config.selected_feature_bank,
            "split_mode": self.training_config.split_mode,
            "test_ratio": self.training_config.test_ratio,
            "column_type_overrides": column_type_overrides,
            "filters": self.dataset_state.filters,
            "ml_parsing_enabled": self.dataset_state.ml_parsing_enabled,
            "preprocessed_columns": self.dataset_state.preprocessed_columns,
            "task_type": self.training_config.task_type,
            "eval_metric": self.training_config.eval_metric,
            "selected_models": self.training_config.selected_models,
            "time_limit": self.training_config.time_limit,
        }

    def save_data_config(self, path: str | Path) -> str:
        self.ensure_data()
        payload = self.export_run_config()

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return str(path)

    def load_data_config(self, path: str | Path) -> Dict[str, Any]:
        self.ensure_data()

        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))

        y_column = payload.get("y_column")
        time_column = payload.get("time_column")
        disabled_features = payload.get("disabled_features", [])
        feature_bank = RowFeatureBank.validate(payload.get("feature_bank", []))
        split_mode = payload.get("split_mode", "random")
        test_ratio = float(payload.get("test_ratio", 0.2))
        column_type_overrides = dict(payload.get("column_type_overrides", {}))
        filters = payload.get("filters", [])
        ml_parsing_enabled = bool(payload.get("ml_parsing_enabled", False))

        if time_column in column_type_overrides:
            column_type_overrides.pop(time_column)

        if y_column is not None and y_column not in self.raw_df.columns:
            raise ValueError(f"Configured y_column '{y_column}' is not present in loaded data.")
        if time_column is not None and time_column not in self.raw_df.columns:
            raise ValueError(f"Configured time_column '{time_column}' is not present in loaded data.")

        invalid_disabled = [c for c in disabled_features if c not in self.raw_df.columns]
        if invalid_disabled:
            raise ValueError(f"Configured disabled features not present in loaded data: {invalid_disabled}")

        if y_column and time_column and y_column == time_column:
            raise ValueError("Configured y_column and time_column cannot be the same.")
        if split_mode not in {"random", "time"}:
            raise ValueError("split_mode must be 'random' or 'time'.")
        if not (0.05 <= test_ratio <= 0.95):
            raise ValueError("test_ratio must be between 0.05 and 0.95.")
        if split_mode == "time" and not time_column:
            raise ValueError("Config requests time split but no time_column is set.")

        for col, kind in column_type_overrides.items():
            if col not in self.raw_df.columns:
                raise ValueError(f"Type override column '{col}' not present in loaded data.")
            if kind not in {"categorical", "numerical"}:
                raise ValueError(f"Invalid override '{kind}' for column '{col}'")

        for filt in filters:
            col = filt.get("column")
            if col not in self.raw_df.columns:
                raise ValueError(f"Filter column '{col}' not present in loaded data.")

        self.dataset_state.target_column = y_column
        self.dataset_state.time_column = time_column
        self.dataset_state.disabled_columns = [
            c for c in disabled_features if c != y_column and c != time_column
        ]
        self.dataset_state.column_type_overrides = column_type_overrides
        self.dataset_state.filters = list(filters)
        self.dataset_state.ml_parsing_enabled = ml_parsing_enabled
        self.dataset_state.preprocessed_columns = {}

        self.training_config.selected_feature_bank = feature_bank
        self.training_config.split_mode = split_mode
        self.training_config.test_ratio = test_ratio
        self.training_config.task_type = payload.get("task_type", self.training_config.task_type)
        self.training_config.eval_metric = payload.get("eval_metric", self.training_config.eval_metric)
        self.training_config.selected_models = payload.get("selected_models", self.training_config.selected_models)
        self.training_config.time_limit = int(payload.get("time_limit", self.training_config.time_limit))

        self.apply_feature_bank_from_raw(feature_bank)
        return payload


# --------------------------------------------------
# Training engine
# --------------------------------------------------
class TrainingEngine:
    def __init__(self, outputs_dir: str = "outputs"):
        self.outputs_dir = Path(outputs_dir)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def discover_experiments(self) -> Dict[str, ExperimentRecord]:
        experiments: Dict[str, ExperimentRecord] = {}

        for exp_dir in sorted(self.outputs_dir.glob("exp_*")):
            if not exp_dir.is_dir():
                continue

            exp_id = exp_dir.name
            leaderboard_csv = exp_dir / "leaderboard.csv"
            meta_path = exp_dir / "experiment_meta.json"
            run_config_path = exp_dir / "run_config.json"

            leaderboard_rows: List[Dict[str, Any]] = []
            if leaderboard_csv.exists():
                try:
                    leaderboard_rows = pd.read_csv(leaderboard_csv).replace({np.nan: None}).to_dict(orient="records")
                except Exception:
                    leaderboard_rows = []

            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    experiments[exp_id] = ExperimentRecord(
                        experiment_id=meta.get("experiment_id", exp_id),
                        predictor_path=meta.get("predictor_path", str(exp_dir)),
                        label=meta.get("label", ""),
                        task_type=meta.get("task_type", "classification"),
                        eval_metric=meta.get("eval_metric"),
                        models=meta.get("models", []),
                        selected_feature_bank=meta.get("selected_feature_bank", []),
                        disabled_columns=meta.get("disabled_columns", []),
                        split_mode=meta.get("split_mode", "random"),
                        test_ratio=float(meta.get("test_ratio", 0.2)),
                        time_column=meta.get("time_column"),
                        leaderboard=leaderboard_rows,
                        leaderboard_csv_path=str(leaderboard_csv),
                        run_config_path=str(run_config_path) if run_config_path.exists() else None,
                        experiment_meta_path=str(meta_path),
                    )
                    continue
                except Exception:
                    pass

            experiments[exp_id] = ExperimentRecord(
                experiment_id=exp_id,
                predictor_path=str(exp_dir),
                label="",
                task_type="classification",
                eval_metric=None,
                models=[],
                selected_feature_bank=[],
                disabled_columns=[],
                split_mode="random",
                test_ratio=0.2,
                time_column=None,
                leaderboard=leaderboard_rows,
                leaderboard_csv_path=str(leaderboard_csv) if leaderboard_csv.exists() else "",
                run_config_path=str(run_config_path) if run_config_path.exists() else None,
                experiment_meta_path=str(meta_path) if meta_path.exists() else None,
            )

        return experiments

    def _infer_problem_type(self, df: pd.DataFrame, label: str, task_type: str) -> str:
        if task_type == "regression":
            if not pd.api.types.is_numeric_dtype(df[label]):
                raise ValueError("Regression target must be numeric.")
            return "regression"

        y_unique = pd.Series(df[label]).dropna().unique()
        if len(y_unique) < 2:
            raise ValueError("Target must have at least 2 classes for classification after removing invalid label rows.")
        if len(y_unique) == 2:
            return "binary"
        return "multiclass"

    def _build_training_dataframe(self, session: SessionState) -> pd.DataFrame:
        session.ensure_data()
        label = session.dataset_state.target_column
        if not label:
            raise ValueError("Target column is not set.")

        df = session.build_effective_dataframe(label=label)
        if label not in df.columns:
            raise ValueError(f"Target column '{label}' not found in dataframe.")
        return df

    def _clean_invalid_label_rows(self, df: pd.DataFrame, label: str, task_type: str) -> tuple[pd.DataFrame, int]:
        cleaned = df.copy()
        cleaned[label] = cleaned[label].replace([np.inf, -np.inf], np.nan)

        if task_type == "regression":
            cleaned[label] = pd.to_numeric(cleaned[label], errors="coerce")

        before = len(cleaned)
        cleaned = cleaned.dropna(subset=[label]).copy()
        dropped = before - len(cleaned)

        if len(cleaned) == 0:
            raise ValueError("No rows remain after removing invalid label values.")

        return cleaned, dropped

    def _split_train_test(self, session: SessionState, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        cfg = session.training_config
        time_col = session.dataset_state.time_column

        test_ratio = float(cfg.test_ratio)
        if not (0.05 <= test_ratio <= 0.95):
            raise ValueError("test_ratio must be between 0.05 and 0.95.")

        n = len(df)
        if n < 2:
            raise ValueError("Need at least 2 rows after cleaning to create train/test split.")

        test_size = max(1, int(round(n * test_ratio)))
        train_size = n - test_size
        if train_size < 1:
            raise ValueError("Train split became empty. Reduce test ratio.")

        if cfg.split_mode == "time":
            if not time_col:
                raise ValueError("Time split selected but no time column is set.")
            if time_col not in df.columns:
                raise ValueError(f"Time column '{time_col}' not found in dataframe.")

            ordered = df.copy()
            raw_order = ordered[time_col]

            if raw_order.dtype == "object":
                raw_order = raw_order.astype(str).str.strip()

            parsed_dt = pd.to_datetime(raw_order, errors="coerce")
            dt_parse_ratio = parsed_dt.notna().mean()

            if dt_parse_ratio >= 0.5:
                order_key = parsed_dt
            else:
                parsed_num = pd.to_numeric(raw_order, errors="coerce")
                num_parse_ratio = parsed_num.notna().mean()
                if num_parse_ratio >= 0.5:
                    order_key = parsed_num
                else:
                    order_key = raw_order.astype(str)

            ordered = (
                ordered.assign(_order_key=order_key)
                .sort_values(by="_order_key", ascending=True, kind="stable", na_position="last")
                .drop(columns=["_order_key"])
                .reset_index(drop=True)
            )
            return ordered.iloc[:train_size].copy(), ordered.iloc[train_size:].copy()

        shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        return shuffled.iloc[:train_size].copy(), shuffled.iloc[train_size:].copy()

    def _add_failed_row(self, session: SessionState, model_name: str, error_text: str):
        row = {
            "model": f"{model_name}__FAILED",
            "score_val": None,
            "pred_time_val": None,
            "fit_time": None,
            "fit_order": None,
            "status": "FAILED",
            "error": error_text[:500],
        }
        with session._lock:
            session.training_job.leaderboard_rows.append(row)

    def run_training_job(self, session: SessionState):
        with session._lock:
            if session.training_job.status == "running":
                raise ValueError("Training is already running.")

            cfg = session.training_config
            job_id = f"job_{pd.Timestamp.utcnow().strftime('%Y%m%d_%H%M%S_%f')}"
            session.training_job = TrainingJobState(
                job_id=job_id,
                status="running",
                current_model=None,
                selected_models=cfg.selected_models.copy(),
                completed_models=[],
                leaderboard_rows=[],
                message="Training started.",
                experiment_id=None,
                leaderboard_csv_path=None,
                error=None,
            )

        thread = threading.Thread(target=self._train_in_background, args=(session,), daemon=True)
        thread.start()
        return session.training_job

    def _train_in_background(self, session: SessionState):
        try:
            cfg = session.training_config
            label = session.dataset_state.target_column
            if not label:
                raise ValueError("Target column is not set.")
            if not cfg.selected_models:
                raise ValueError("No models selected.")

            full_df = self._build_training_dataframe(session)
            full_df, dropped_invalid_labels = self._clean_invalid_label_rows(full_df, label, cfg.task_type)
            problem_type = self._infer_problem_type(full_df, label, cfg.task_type)
            train_df, test_df = self._split_train_test(session, full_df)

            experiment_id = f"exp_{pd.Timestamp.utcnow().strftime('%Y%m%d_%H%M%S_%f')}"
            predictor_path = self.outputs_dir / experiment_id
            predictor_path.mkdir(parents=True, exist_ok=True)

            model_time_limit = max(10, int(cfg.time_limit / max(1, len(cfg.selected_models))))

            predictor: Optional[TabularPredictor] = None
            trained_model_names: List[str] = []
            failed_models: List[str] = []

            with session._lock:
                prefix = ""
                if dropped_invalid_labels > 0:
                    prefix += f"Removed {dropped_invalid_labels} invalid-label rows. "
                prefix += f"Split mode: {cfg.split_mode}. Train rows: {len(train_df)}. Test rows: {len(test_df)}."
                session.training_job.message = prefix

            for model_name in cfg.selected_models:
                with session._lock:
                    prefix = ""
                    if dropped_invalid_labels > 0:
                        prefix += f"Removed {dropped_invalid_labels} invalid-label rows. "
                    prefix += f"Split mode: {cfg.split_mode}. Train rows: {len(train_df)}. Test rows: {len(test_df)}. "
                    session.training_job.current_model = model_name
                    session.training_job.message = f"{prefix}Training model: {model_name}"

                model_hparams = {model_name: {}}

                try:
                    if predictor is None:
                        predictor_candidate = TabularPredictor(
                            label=label,
                            problem_type=problem_type,
                            eval_metric=cfg.eval_metric,
                            path=str(predictor_path),
                            verbosity=2,
                        )
                        predictor_candidate.fit(
                            train_data=train_df,
                            hyperparameters=model_hparams,
                            time_limit=model_time_limit,
                            auto_stack=False,
                            fit_weighted_ensemble=False,
                            verbosity=2,
                        )
                        predictor = predictor_candidate
                    else:
                        predictor.fit_extra(
                            hyperparameters=model_hparams,
                            time_limit=model_time_limit,
                            verbosity=2,
                        )

                    current_lb = predictor.leaderboard(test_df, silent=True).copy()
                    matching = current_lb[current_lb["model"].astype(str).str.contains(model_name, na=False)].copy()

                    if matching.empty:
                        unseen = current_lb[~current_lb["model"].isin(trained_model_names)].copy()
                        if unseen.empty:
                            row_dict = {
                                "model": model_name,
                                "score_test": None,
                                "pred_time_test": None,
                                "fit_time": None,
                                "fit_order": None,
                                "status": "UNKNOWN",
                            }
                        else:
                            unseen = unseen.sort_values(by="fit_order", ascending=False)
                            row_dict = unseen.iloc[0].replace({np.nan: None}).to_dict()
                    else:
                        matching = matching.sort_values(by="fit_order", ascending=False)
                        row_dict = matching.iloc[0].replace({np.nan: None}).to_dict()

                    row_dict["status"] = "OK"
                    model_real_name = str(row_dict.get("model", model_name))
                    if model_real_name not in trained_model_names:
                        trained_model_names.append(model_real_name)

                    with session._lock:
                        session.training_job.completed_models = trained_model_names.copy()

                        existing_idx = None
                        for i, r in enumerate(session.training_job.leaderboard_rows):
                            if r.get("model") == row_dict.get("model"):
                                existing_idx = i
                                break

                        if existing_idx is None:
                            session.training_job.leaderboard_rows.append(row_dict)
                        else:
                            session.training_job.leaderboard_rows[existing_idx] = row_dict

                        prefix = ""
                        if dropped_invalid_labels > 0:
                            prefix += f"Removed {dropped_invalid_labels} invalid-label rows. "
                        prefix += f"Split mode: {cfg.split_mode}. Train rows: {len(train_df)}. Test rows: {len(test_df)}. "
                        session.training_job.message = f"{prefix}Finished model: {model_name}"

                except Exception as model_exc:
                    failed_models.append(model_name)
                    self._add_failed_row(session, model_name, str(model_exc))
                    with session._lock:
                        prefix = ""
                        if dropped_invalid_labels > 0:
                            prefix += f"Removed {dropped_invalid_labels} invalid-label rows. "
                        prefix += f"Split mode: {cfg.split_mode}. Train rows: {len(train_df)}. Test rows: {len(test_df)}. "
                        session.training_job.message = f"{prefix}Model failed: {model_name} | {str(model_exc)[:220]}"

            if predictor is None or len(trained_model_names) == 0:
                raise ValueError(
                    "No selected model trained successfully. "
                    "Check failed rows in the leaderboard for the first captured errors."
                )

            final_lb = predictor.leaderboard(test_df, silent=True).copy().replace({np.nan: None})
            if "status" not in final_lb.columns:
                final_lb["status"] = "OK"

            failed_rows_df = pd.DataFrame(
                [r for r in session.training_job.leaderboard_rows if str(r.get("status")) == "FAILED"]
            )
            if not failed_rows_df.empty:
                final_lb = pd.concat([final_lb, failed_rows_df], ignore_index=True, sort=False)

            leaderboard_csv_path = predictor_path / "leaderboard.csv"
            final_lb.to_csv(leaderboard_csv_path, index=False)

            run_config_path = predictor_path / "run_config.json"
            run_config_payload = session.export_run_config()
            run_config_path.write_text(json.dumps(run_config_payload, indent=2), encoding="utf-8")

            meta_path = predictor_path / "experiment_meta.json"
            meta_payload = {
                "experiment_id": experiment_id,
                "predictor_path": str(predictor_path),
                "label": label,
                "task_type": cfg.task_type,
                "eval_metric": cfg.eval_metric,
                "models": predictor.model_names(),
                "selected_feature_bank": cfg.selected_feature_bank.copy(),
                "disabled_columns": session.dataset_state.disabled_columns.copy(),
                "split_mode": cfg.split_mode,
                "test_ratio": cfg.test_ratio,
                "time_column": session.dataset_state.time_column,
                "leaderboard_csv_path": str(leaderboard_csv_path),
                "run_config_path": str(run_config_path),
            }
            meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

            record = ExperimentRecord(
                experiment_id=experiment_id,
                predictor_path=str(predictor_path),
                label=label,
                task_type=cfg.task_type,
                eval_metric=cfg.eval_metric,
                models=predictor.model_names(),
                selected_feature_bank=cfg.selected_feature_bank.copy(),
                disabled_columns=session.dataset_state.disabled_columns.copy(),
                split_mode=cfg.split_mode,
                test_ratio=cfg.test_ratio,
                time_column=session.dataset_state.time_column,
                leaderboard=final_lb.to_dict(orient="records"),
                leaderboard_csv_path=str(leaderboard_csv_path),
                run_config_path=str(run_config_path),
                experiment_meta_path=str(meta_path),
            )

            with session._lock:
                session.experiments[experiment_id] = record
                session.training_job.status = "completed"
                session.training_job.current_model = None
                session.training_job.leaderboard_rows = final_lb.to_dict(orient="records")
                session.training_job.experiment_id = experiment_id
                session.training_job.leaderboard_csv_path = str(leaderboard_csv_path)

                parts = []
                if dropped_invalid_labels > 0:
                    parts.append(f"Removed {dropped_invalid_labels} invalid-label rows.")
                parts.append(f"Split mode: {cfg.split_mode}.")
                parts.append(f"Train rows: {len(train_df)}.")
                parts.append(f"Test rows: {len(test_df)}.")
                if failed_models:
                    parts.append(f"Failed models: {', '.join(failed_models)}.")
                parts.append(f"Leaderboard saved to {leaderboard_csv_path}")
                session.training_job.message = " ".join(parts)

        except Exception as e:
            with session._lock:
                session.training_job.status = "failed"
                session.training_job.current_model = None
                session.training_job.error = str(e)
                session.training_job.message = f"Training failed: {e}"


# --------------------------------------------------
# Analysis
# --------------------------------------------------
class SHAPExplainer:
    def run(
        self,
        experiment: ExperimentRecord,
        session: SessionState,
        model_names: Optional[List[str]] = None,
        max_rows: int = 200,
    ) -> pd.DataFrame:
        predictor = TabularPredictor.load(experiment.predictor_path)
        source_df = session.build_effective_dataframe(label=experiment.label)

        if experiment.label not in source_df.columns:
            raise ValueError(f"Label column '{experiment.label}' not found in current effective dataframe.")

        X = source_df.drop(columns=[experiment.label], errors="ignore")
        if len(X) > max_rows:
            X = X.sample(max_rows, random_state=42)

        rows = []
        chosen_models = model_names or experiment.models

        for model_name in chosen_models:
            try:
                transformed = predictor.transform_features(X, model=model_name).copy()
                ag_model = predictor._trainer.load_model(model_name)
                model = ag_model.model

                for col in transformed.columns:
                    if str(transformed[col].dtype) == "category":
                        transformed[col] = transformed[col].cat.codes

                explainer = shap.TreeExplainer(model)
                explanation = explainer(transformed)
                shap_values = explanation.values if hasattr(explanation, "values") else explanation
                shap_values = np.asarray(shap_values)

                if shap_values.ndim == 3:
                    shap_values = shap_values[:, :, -1]

                mean_abs = np.abs(shap_values).mean(axis=0)

                for feature, value in zip(transformed.columns, mean_abs):
                    rows.append(
                        {
                            "model": model_name,
                            "feature": feature,
                            "importance": float(value),
                            "explainer": "shap",
                        }
                    )
            except Exception as e:
                rows.append(
                    {
                        "model": model_name,
                        "feature": "__ERROR__",
                        "importance": None,
                        "explainer": "shap",
                        "error": str(e),
                    }
                )

        return pd.DataFrame(rows)


class PermutationExplainer:
    def run(
        self,
        experiment: ExperimentRecord,
        session: SessionState,
        model_names: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        predictor = TabularPredictor.load(experiment.predictor_path)
        source_df = session.build_effective_dataframe(label=experiment.label)

        if experiment.label not in source_df.columns:
            raise ValueError(f"Label column '{experiment.label}' not found in current effective dataframe.")

        rows = []
        chosen_models = model_names or experiment.models

        for model_name in chosen_models:
            try:
                fi = predictor.feature_importance(
                    data=source_df,
                    model=model_name,
                    feature_stage="transformed",
                    subsample_size=None,
                    silent=True,
                )

                for feat, row in fi.iterrows():
                    rows.append(
                        {
                            "model": model_name,
                            "feature": feat,
                            "importance": float(row["importance"]) if pd.notna(row["importance"]) else None,
                            "stddev": float(row["stddev"]) if "stddev" in row and pd.notna(row["stddev"]) else None,
                            "explainer": "permutation",
                        }
                    )
            except Exception as e:
                rows.append(
                    {
                        "model": model_name,
                        "feature": "__ERROR__",
                        "importance": None,
                        "explainer": "permutation",
                        "error": str(e),
                    }
                )

        return pd.DataFrame(rows)
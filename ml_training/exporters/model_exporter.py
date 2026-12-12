from datetime import datetime, timezone
import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union

from dotenv import load_dotenv
import numpy as np
import onnx
import onnxmltools
from onnxmltools.convert.common import data_types as onnxmltools_types
import onnxruntime as ort
import pandas as pd
import torch
from skl2onnx import convert_sklearn
from skl2onnx.common import data_types as skl2onnx_types

try:
    import ebm2onnx
except ImportError:
    ebm2onnx = None


class CommonModelExporter:
    """
    Unified exporter for Scikit-Learn, LightGBM, CatBoost, XGBoost, EBM, and PyTorch models to ONNX format.
    """

    @staticmethod
    def _get_ort_providers() -> List[str]:
        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    @staticmethod
    def _build_initial_types(
        model_type: str,
        num_features: int,
        numeric_features: List[str],
        categorical_features: List[str],
        as_single_tensor: bool,
    ) -> List[Tuple[str, object]]:
        """Builds framework-compatible ONNX tensor definitions."""
        type_lib = (
            onnxmltools_types
            if model_type in {"lightgbm", "xgboost"}
            else skl2onnx_types
        )

        if as_single_tensor or (not numeric_features and not categorical_features):
            return [("float_input", type_lib.FloatTensorType([None, num_features]))]

        initial_types = []
        for col in numeric_features:
            initial_types.append((col, type_lib.FloatTensorType([None, 1])))
        for col in categorical_features:
            initial_types.append((col, type_lib.StringTensorType([None, 1])))
        return initial_types

    @staticmethod
    def _normalize_initial_types(
        initial_types: List[Tuple[str, object]],
        model_type: str,
    ) -> List[Tuple[str, object]]:
        """Coerces caller-supplied initial_types to match the target converter library."""
        target_lib = (
            onnxmltools_types
            if model_type in {"lightgbm", "xgboost"}
            else skl2onnx_types
        )
        normalized = []
        for name, tensor_type in initial_types:
            if isinstance(tensor_type, target_lib.DataType):
                normalized.append((name, tensor_type))
            elif "Int64" in type(tensor_type).__name__:
                normalized.append((name, target_lib.Int64TensorType(tensor_type.shape)))
            elif "String" in type(tensor_type).__name__:
                normalized.append((name, target_lib.StringTensorType(tensor_type.shape)))
            else:
                normalized.append((name, target_lib.FloatTensorType(tensor_type.shape)))
        return normalized

    @staticmethod
    def _set_dynamic_output_batch(onnx_model: onnx.ModelProto) -> onnx.ModelProto:
        """Replaces static batch dim (1) on graph outputs with dynamic 'batch_size'."""
        for output in onnx_model.graph.output:
            if output.type.HasField("tensor_type"):
                dims = output.type.tensor_type.shape.dim
                if len(dims) > 0:
                    dims[0].ClearField("dim_value")
                    dims[0].dim_param = "batch_size"
            elif output.type.HasField("sequence_type"):
                elem = output.type.sequence_type.elem_type
                if elem.HasField("tensor_type"):
                    dims = elem.tensor_type.shape.dim
                    if len(dims) > 0:
                        dims[0].ClearField("dim_value")
                        dims[0].dim_param = "batch_size"
        return onnx_model

    @staticmethod
    def _extract_feature_importances(
        estimator,
        feature_names: List[str],
        model_type: str,
    ) -> Dict[str, Any]:
        """Extracts split/gain feature importances from supported estimators."""
        importances: Dict[str, Any] = {}

        try:
            if model_type == "lightgbm":
                booster = getattr(estimator, "booster_", estimator)
                if hasattr(booster, "feature_importance"):
                    gains = booster.feature_importance(importance_type="gain").tolist()
                    splits = booster.feature_importance(importance_type="split").tolist()
                    names = (
                        feature_names
                        if len(feature_names) == len(gains)
                        else [f"f{i}" for i in range(len(gains))]
                    )
                    importances["gain"] = dict(
                        zip(names, [round(float(g), 6) for g in gains])
                    )
                    importances["split"] = dict(
                        zip(names, [int(s) for s in splits])
                    )
                    return importances

            if model_type == "xgboost" and hasattr(estimator, "get_booster"):
                booster = estimator.get_booster()
                raw_gain = booster.get_score(importance_type="gain")
                raw_split = booster.get_score(importance_type="weight")
                gain_dict, split_dict = {}, {}
                for idx, col in enumerate(feature_names):
                    g_val = raw_gain.get(col, raw_gain.get(f"f{idx}", 0.0))
                    s_val = raw_split.get(col, raw_split.get(f"f{idx}", 0))
                    gain_dict[col] = round(float(g_val), 6)
                    split_dict[col] = int(s_val)
                importances["gain"] = gain_dict
                importances["split"] = split_dict
                importances["default"] = gain_dict
                return importances

            if hasattr(estimator, "feature_importances_"):
                vals = np.asarray(estimator.feature_importances_).tolist()
                names = (
                    feature_names
                    if len(feature_names) == len(vals)
                    else [f"f{i}" for i in range(len(vals))]
                )
                importances["default"] = dict(
                    zip(names, [round(float(v), 6) for v in vals])
                )
            elif hasattr(estimator, "coef_"):
                vals = np.abs(np.asarray(estimator.coef_)).ravel().tolist()
                names = (
                    feature_names
                    if len(feature_names) == len(vals)
                    else [f"f{i}" for i in range(len(vals))]
                )
                importances["abs_coef"] = dict(
                    zip(names, [round(float(v), 6) for v in vals])
                )
        except Exception:
            pass

        return importances

    @staticmethod
    def _save_sidecar(name: str, payload: Dict[str, Any]) -> bool:
        """
        Writes the sidecar JSON into SIDECAR_DIR without leaking full filesystem paths.
        """
        sidecar_dir = os.getenv("SIDECAR_DIR")
        if not sidecar_dir:
            print("Error: Could not save sidecar file (SIDECAR_DIR is not configured).")
            return False

        try:
            os.makedirs(sidecar_dir, exist_ok=True)
            sidecar_file = os.path.join(sidecar_dir, f"{name}.json")
            temp_file = f"{sidecar_file}.tmp"

            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

            os.replace(temp_file, sidecar_file)
            print("Sidecar file was saved.")
            return True
        except Exception:
            print("Error: Failed to save sidecar file.")
            return False

    @staticmethod
    def export(
        model,
        num_features: int,
        numeric_features: Optional[List[str]] = None,
        categorical_features: Optional[List[str]] = None,
        name: str = "model",
        model_type: Optional[str] = None,
        as_single_tensor: bool = False,
        initial_types: Optional[List[Tuple[str, object]]] = None,
        target_opset: int = 15,
        extra_metadata: Optional[Dict[str, Any]] = None,
        sample_input: Optional[Union[np.ndarray, pd.DataFrame, Dict[str, np.ndarray]]] = None,
    ) -> str:
        """
        Converts and saves a trained model as an ONNX artifact along with a sidecar JSON.
        """
        load_dotenv()
        output_dir = os.getenv("MODEL_EXPORT_PATH", "./models")
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, f"{name}.onnx")

        numeric_features = numeric_features or []
        categorical_features = categorical_features or []
        all_features = numeric_features + categorical_features

        # 1. Unpack estimator and determine module type
        if hasattr(model, "steps"):
            estimator = model.steps[-1][1]
        else:
            estimator = model

        module_name = type(estimator).__module__.lower()
        class_name = type(estimator).__name__.lower()

        if model_type is None:
            if "catboost" in module_name or "catboost" in class_name:
                model_type = "catboost"
            elif "lightgbm" in module_name or "lgbm" in class_name:
                model_type = "lightgbm"
            elif "xgboost" in module_name or "xgb" in class_name:
                model_type = "xgboost"
            elif (
                "interpret" in module_name
                or "ebm" in class_name
                or "explainableboosting" in class_name
            ):
                model_type = "ebm"
            elif "torch" in module_name:
                model_type = "pytorch"
            else:
                model_type = "sklearn"
        else:
            model_type = model_type.lower()

        # 2. Build or normalize initial_types using the matching converter's tensor classes
        if initial_types is None:
            resolved_initial_types = CommonModelExporter._build_initial_types(
                model_type=model_type,
                num_features=num_features,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                as_single_tensor=as_single_tensor,
            )
        else:
            resolved_initial_types = CommonModelExporter._normalize_initial_types(
                initial_types=initial_types,
                model_type=model_type,
            )

        # 3. Framework-specific conversions
        if model_type == "catboost":
            estimator.save_model(output_file, format="onnx")
            loaded_cb = onnx.load(output_file)
            loaded_cb = CommonModelExporter._set_dynamic_output_batch(loaded_cb)
            onnx.save_model(loaded_cb, output_file)

        elif model_type == "pytorch":
            if torch is None:
                raise ImportError(
                    "PyTorch is required to export torch models. Install via: pip install torch"
                )

            estimator = estimator.cpu().eval()
            dummy_input = torch.randn(
                1, num_features, dtype=torch.float32, device="cpu"
            )
            torch.onnx.export(
                estimator,
                dummy_input,
                output_file,
                input_names=["float_input"],
                output_names=["output"],
                dynamic_axes={
                    "float_input": {0: "batch_size"},
                    "output": {0: "batch_size"},
                },
                opset_version=target_opset,
                dynamo=False,
            )

        elif model_type == "ebm":
            if ebm2onnx is None:
                raise ImportError(
                    "ebm2onnx is required to export EBM models. Install via: pip install ebm2onnx"
                )

            ebm_dtypes = {}
            for col in numeric_features:
                ebm_dtypes[col] = "double"
            for col in categorical_features:
                ebm_dtypes[col] = "str"

            onnx_model = ebm2onnx.to_onnx(estimator, dtype=ebm_dtypes)
            onnx_model = CommonModelExporter._set_dynamic_output_batch(onnx_model)
            onnx.save_model(onnx_model, output_file)

        elif model_type == "lightgbm":
            onnx_model = onnxmltools.convert_lightgbm(
                model,
                initial_types=resolved_initial_types,
                target_opset=target_opset,
                zipmap=False,
            )
            onnx_model = CommonModelExporter._set_dynamic_output_batch(onnx_model)
            with open(output_file, "wb") as f:
                f.write(onnx_model.SerializeToString())

        elif model_type == "xgboost":
            try:
                onnx_model = onnxmltools.convert_xgboost(
                    model,
                    initial_types=resolved_initial_types,
                    target_opset=target_opset,
                    zipmap=False,
                )
            except TypeError:
                onnx_model = onnxmltools.convert_xgboost(
                    model,
                    initial_types=resolved_initial_types,
                    target_opset=target_opset,
                )
            onnx_model = CommonModelExporter._set_dynamic_output_batch(onnx_model)
            with open(output_file, "wb") as f:
                f.write(onnx_model.SerializeToString())

        elif model_type == "sklearn":
            try:
                onnx_model = convert_sklearn(
                    model,
                    initial_types=resolved_initial_types,
                    target_opset=target_opset,
                    options={"zipmap": False},
                )
            except Exception:
                onnx_model = convert_sklearn(
                    model,
                    initial_types=resolved_initial_types,
                    target_opset=target_opset,
                )
            onnx_model = CommonModelExporter._set_dynamic_output_batch(onnx_model)
            with open(output_file, "wb") as f:
                f.write(onnx_model.SerializeToString())

        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        onnx.checker.check_model(onnx.load(output_file))
        print(f"Successfully exported [{model_type}] model.")

        # 4. Save sidecar metadata JSON to SIDECAR_DIR
        sidecar_payload = {
            "model_name": name,
            "model_type": model_type,
            "num_features": num_features,
            "features": all_features,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "as_single_tensor": as_single_tensor,
            "target_opset": target_opset,
            "feature_importances": CommonModelExporter._extract_feature_importances(
                estimator, all_features, model_type
            ),
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "extra_metadata": extra_metadata or {},
        }
        CommonModelExporter._save_sidecar(name, sidecar_payload)

        if sample_input is not None:
            CommonModelExporter.verify_export(output_file, sample_input)

        return output_file

    @staticmethod
    def verify_export(
        onnx_path: str,
        sample_input: Union[np.ndarray, pd.DataFrame, Dict[str, np.ndarray]],
    ):
        """
        Verifies that ONNX Runtime can load the model, run inference, and produce finite values.
        """
        session = ort.InferenceSession(
            onnx_path, providers=CommonModelExporter._get_ort_providers()
        )
        inputs_meta = session.get_inputs()
        input_feed = {}

        if len(inputs_meta) == 1:
            input_name = inputs_meta[0].name
            if isinstance(sample_input, pd.DataFrame):
                arr = sample_input.to_numpy(dtype=np.float32)
            elif isinstance(sample_input, dict):
                arr = sample_input[input_name].astype(np.float32)
            else:
                arr = sample_input.astype(np.float32)

            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            input_feed[input_name] = arr
        else:
            for idx, inp in enumerate(inputs_meta):
                name = inp.name
                if isinstance(sample_input, pd.DataFrame):
                    col_val = sample_input[[name]].to_numpy()
                elif isinstance(sample_input, dict):
                    col_val = sample_input[name]
                else:
                    col_val = sample_input[:, [idx]]

                if "string" in inp.type.lower():
                    input_feed[name] = col_val.astype(object)
                else:
                    input_feed[name] = col_val.astype(np.float32)

        outputs = session.run(None, input_feed)

        output_info = []
        for i, out in enumerate(outputs):
            if isinstance(out, np.ndarray):
                output_info.append(f"Output[{i}] shape={out.shape} dtype={out.dtype}")
                if out.dtype == object:
                    first_elem = out.ravel()[0] if out.size > 0 else None
                    print(
                        f"[WARN] Output[{i}] has object dtype (first elem type={type(first_elem).__name__}); "
                        "ensure downstream extraction handles dict/sequence outputs."
                    )
                elif np.issubdtype(out.dtype, np.number) and not np.all(np.isfinite(out)):
                    print(f"[WARN] Output[{i}] contains NaN or Inf values.")
            elif isinstance(out, list):
                first_elem = out[0] if out else None
                output_info.append(
                    f"Output[{i}] list len={len(out)} elem_type={type(first_elem).__name__}"
                )
            else:
                output_info.append(f"Output[{i}] type={type(out).__name__}")

        print(f"ONNX Verification successful! {', '.join(output_info)}")
        return outputs
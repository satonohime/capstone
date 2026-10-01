import os
import numpy as np
import onnx
import onnxruntime as ort
from dotenv import load_dotenv
# Converters for specific libraries
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnxmltools

class CommonModelExporter:
    """
    Unified exporter for Scikit-Learn, LightGBM, and XGBoost models to ONNX format.
    """
    @staticmethod
    def export(model, num_features: int, name, model_type: str = 'sklearn'):
        """
        Converts and saves a trained model as an ONNX artifact.
        
        :param model: Fitted model instance (LogisticRegression, LightGBM, etc.)
        :param num_features: Total number of input columns in X
        :param output_path: Path where .onnx file will be written
        :param model_type: 'sklearn', 'lightgbm', or 'xgboost'
        """
        load_dotenv()
        output_path = os.getenv("MODEL_EXPORT_PATH")
        # Define tensor input shape: [batch_size (dynamic), num_features]
        initial_types = [('float_input', FloatTensorType([None, num_features]))]
        
        if model_type == 'sklearn':
            onnx_model = convert_sklearn(model, initial_types=initial_types)
            
        elif model_type == 'lightgbm':
            onnx_model = onnxmltools.convert_lightgbm(
                model, initial_types=initial_types, target_opset=12
            )
            
        elif model_type == 'xgboost':
            onnx_model = onnxmltools.convert_xgboost(
                model, initial_types=initial_types, target_opset=12
            )
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        # Save to disk
        with open(f'{output_path}/{name}.onnx', "wb") as f:
            f.write(onnx_model.SerializeToString())
            
        print(f"Successfully exported {model_type} model to: {name}.onnx")

    @staticmethod
    def verify_export(onnx_path: str, sample_input: np.ndarray):
        """
        Verifies that ONNX Runtime can load the model and execute inference.
        """
        session = ort.InferenceSession(onnx_path)
        input_name = session.get_inputs()[0].name
        
        # Ensure float32 precision
        sample_input = sample_input.astype(np.float32)
        
        # Run inference via ONNX Runtime
        outputs = session.run(None, {input_name: sample_input})
        print(f"ONNX Verification successful! Output shape: {outputs[1].shape if len(outputs) > 1 else outputs[0].shape}")
        return outputs
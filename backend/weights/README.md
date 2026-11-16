# Model Weights Repository

This directory stores exported PyTorch checkpoints, weights, and ONNX deployment artifacts for Aeterna's computer vision and metabolic prediction models.

## Expected File Formats & Checkpoints

- **`best_model.pt`**: Top-performing checkpoint based on validation accuracy, containing `model_state_dict`, `class_names`, and training metadata.
- **`latest_model.pt`**: Checkpoint from the most recent training epoch.
- **`food_classifier.onnx`**: Exported ONNX graph for high-throughput, low-latency deployment in the FastAPI inference pipeline.
- **`classes.json`**: Index-to-class-name label mapping generated during training.

## Usage in FastAPI / Inference Pipeline

```python
from backend.training.model import FoodClassifierCNN

model, checkpoint = FoodClassifierCNN.load_from_checkpoint(
    "backend/weights/best_model.pt",
    device="cpu"
)
```

> **Note**: Binary weight files (`*.pt`, `*.pth`, `*.onnx`, `*.safetensors`, etc.) are excluded from Git version control via `.gitignore`. Store production artifacts in an S3/GCS bucket or model registry (e.g., MLflow, Weights & Biases).

# Wedding Album AI — Model Storage

This directory stores the ONNX models used by Wedding Album AI.

## 1. SCRFD Face Detection

Expected model:

    scrfd_500m_kps.onnx

Expected location:

    backend/models/scrfd_500m_kps.onnx

Configuration:

- Architecture: SCRFD 500M KPS
- Format: ONNX
- Input: NCHW image tensor
- Input channels: 3
- Input resolution: 640 x 640
- Execution provider: ONNX Runtime CPU
- Facial landmarks: 5 keypoints

Runtime:

    backend/services/scrfd_runtime.py

## 2. ArcFace Face Recognition

Expected model:

    arcface_r100.onnx

Expected location:

    backend/models/arcface_r100.onnx

Configuration:

- Architecture: ArcFace ResNet100
- Format: ONNX
- Input: NCHW image tensor
- Input channels: 3
- Input resolution: 112 x 112
- Output: 512-dimensional face embedding
- Execution provider: ONNX Runtime CPU

Runtime:

    backend/services/arcface_runtime.py

## Model Licensing

Do not assume publicly available pretrained weights are commercially
licensed merely because their inference code is open source.

InsightFace's publicly distributed pretrained models are restricted
to non-commercial research unless separately licensed.

Obtain and retain the appropriate model-weight license before
using a model for company or commercial purposes.

## Installation

After obtaining appropriately licensed ONNX models, place them here:

    backend/models/scrfd_500m_kps.onnx

    backend/models/arcface_r100.onnx

Model weights are excluded from Git.

Do not commit proprietary or licensed model weights to the repository.

## Runtime Configuration

Both models use ONNX Runtime with:

    CPUExecutionProvider

No CUDA installation is required.

## Important

The runtime validates model metadata and tensor compatibility.

Synthetic ONNX models used in unit tests do not perform real
face detection or face recognition.
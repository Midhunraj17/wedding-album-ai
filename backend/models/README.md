# Wedding Album AI - Model Storage

This directory stores the ONNX models used by Wedding Album AI.

## SCRFD Face Detection

Expected model:

    scrfd_500m_kps.onnx

Expected location:

    backend/models/scrfd_500m_kps.onnx

Configuration:

- Architecture: SCRFD 500M KPS
- Format: ONNX
- Input: NCHW image tensor
- Input channels: 3
- Expected input resolution: 640 x 640
- Execution provider: ONNX Runtime CPU
- Facial landmarks: 5 keypoints

## Model Licensing

Do not assume publicly available pretrained weights are commercially
licensed merely because their inference code is open source.

InsightFace's publicly distributed pretrained models are restricted
to non-commercial research unless separately licensed.

Obtain and retain the appropriate model-weight license before
using a model for company or commercial purposes.

## Installation

After obtaining an appropriately licensed ONNX model, place it here:

    backend/models/scrfd_500m_kps.onnx

The model file is excluded from Git.

Do not commit proprietary or licensed model weights to the repository.

## Runtime

The model is loaded through:

    backend/services/scrfd_runtime.py

The runtime uses:

    CPUExecutionProvider

No CUDA installation is required.
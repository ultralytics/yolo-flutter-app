---
title: Flutter YOLO Plugin
description: Official Ultralytics YOLO plugin for Flutter - metadata-first model loading for single-image and camera inference
path: /integrations/flutter/
---

# Ultralytics YOLO Flutter Plugin

Ultralytics YOLO Flutter is the official plugin for running YOLO models in Flutter apps on iOS and Android.

It gives you two focused entry points:

- `YOLO` for single-image inference
- `YOLOView` for real-time camera inference

The plugin is built around one model-loading flow:

- use an official model ID such as `yolo26n`
- or point to your own exported model
- let the plugin resolve metadata and download/cache official assets when needed

## 🚀 What It Supports

| Task                    | Android | iOS |
| ----------------------- | ------- | --- |
| Object Detection        | ✅      | ✅  |
| Instance Segmentation   | ✅      | ✅  |
| Semantic Segmentation   | ✅      | ✅  |
| Depth Estimation        | ✅      | ✅  |
| Image Classification    | ✅      | ✅  |
| Pose Estimation         | ✅      | ✅  |
| Oriented Bounding Boxes | ✅      | ✅  |

Android inference runs on LiteRT 2.x (the rebrand of TensorFlow Lite) via `CompiledModel`, with an automatic NPU → GPU → CPU accelerator ladder (the NPU only when the app packages LiteRT's NPU runtime). iOS uses Core ML. Official w8a32 YOLO26 LiteRT assets (int8 weights, FP32 activations) are the canonical Android downloads; non-end-to-end exports remain useful for GPU benchmarking (run in FP16 on the GPU delegate) (see the [Performance Guide](performance.md)).

## 🎯 Default Flow

```dart
final yolo = YOLO(modelPath: 'yolo26n');
await yolo.loadModel();
final results = await yolo.predict(imageBytes);
```

If you want live camera inference:

```dart
YOLOView(
  modelPath: 'yolo26n',
  onResult: (results) {},
)
```

For official assets, call `YOLO.officialModels()` to see which IDs are available on the current platform.

## 📚 Documentation

- [📦 Installation](install.md)
- [⚡ Quick Start](quickstart.md)
- [📖 Usage Guide](usage.md)
- [🧠 Model Guide](models.md)
- [🔧 API Reference](api.md)
- [🚀 Performance Guide](performance.md)
- [🛠️ Troubleshooting](troubleshooting.md)

## ✅ Design Principles

- Official models are discoverable and downloadable from the package, not the example app.
- Custom models stay first-class.
- `task` is optional when exported metadata already includes it.
- `YOLO` and `YOLOView` stay separate APIs, but they share the same model resolver.

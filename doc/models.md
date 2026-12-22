---
title: Model Integration
description: How official models, custom exports, metadata inspection, and platform asset loading work in YOLO Flutter
path: /integrations/flutter/models/
---

# Model Integration Guide

This plugin supports two model paths:

- official Ultralytics release assets resolved by model ID
- your own exported models loaded from assets, local files, or remote URLs

The plugin treats model metadata as the source of truth whenever it is available.

## 📦 Official Models

Use the default official model or a specific official model ID such as `yolo26n`:

```dart
final yolo = YOLO(modelPath: YOLO.defaultOfficialModel() ?? 'yolo26n');
```

The plugin will:

1. resolve the current platform's artifact
2. download it if needed
3. cache it in app storage
4. read metadata to determine the task when possible

To see which official IDs exist on the current platform:

```dart
final models = YOLO.officialModels();
print(models);
```

`YOLO.officialModels()` only returns real downloadable artifacts for the running platform. Official assets are downloaded on first use and cached in app storage, so model URLs stay stable across package releases and the Flutter package does not carry large model files.

Official assets are maintained as GitHub release assets:

| Platform    | Runtime asset                 | Release                                                                                          |
| ----------- | ----------------------------- | ------------------------------------------------------------------------------------------------ |
| Android     | LiteRT int8 `.tflite`         | [yolo-flutter-app `v0.7.0`](https://github.com/ultralytics/yolo-flutter-app/releases/tag/v0.7.0) |
| Android NPU | QNN `.onnx`                   | [yolo-flutter-app `v0.7.0`](https://github.com/ultralytics/yolo-flutter-app/releases/tag/v0.7.0) |
| iOS         | Core ML int8 `.mlpackage.zip` | [yolo-ios-app `v8.3.0`](https://github.com/ultralytics/yolo-ios-app/releases/tag/v8.3.0)         |

URL patterns:

- Android LiteRT: `https://github.com/ultralytics/yolo-flutter-app/releases/download/v0.7.0/<model>_int8.tflite`
- Android QNN (opt-in NPU): `https://github.com/ultralytics/yolo-flutter-app/releases/download/v0.7.0/<model>_v73_qnn.onnx` (Snapdragon 8 Gen 2+; `_v81` for 8 Elite Gen 5)
- iOS Core ML: `https://github.com/ultralytics/yolo-ios-app/releases/download/v8.3.0/<model>.mlpackage.zip`

The Flutter resolver uses the LiteRT release for Android and the Core ML release for Apple platforms. QNN models are
not auto-resolved by model ID — pass their URL or file path explicitly; any path ending in `_qnn.onnx` runs on the
Hexagon NPU via the ONNX Runtime QNN Execution Provider (see the README's NPU section for the required Gradle opt-in).
QNN assets cover every size (`n` to `x`) and use channel-last inputs with in-graph ArgMax class maps for semantic segmentation. The
native iOS app uses the same Core ML release through `RemoteModels.swift`. These release tags are intentionally pinned
in code for reproducible first-use downloads; when official assets move to a new release, update the resolver
constants, docs, and URL tests in the same PR.

Official export properties:

| Property           | TFLite                                      | Core ML                                 |
| ------------------ | ------------------------------------------- | --------------------------------------- |
| Model IDs          | `yolo26{n,s,m,l,x}`                         | `yolo26{n,s,m,l,x}`                     |
| Tasks              | detect, seg, sem, depth, cls, pose, obb     | detect, seg, sem, depth, cls, pose, obb |
| Format             | `.tflite`                                   | `.mlpackage.zip`                        |
| Quantization       | static int8 LiteRT (FP32 head outputs)      | int8 Core ML                            |
| `imgsz`            | `224` cls; `640` others                     | `224` cls; `640` others                 |
| `nms`              | `None`                                      | `False`                                 |
| `end2end` metadata | `False`                                     | `False` cls/sem/depth; `True` others    |
| Calibration        | Task datasets (128 COCO / task calibration) | exporter default                        |
| Postprocessing     | Android native                              | Swift/Core ML                           |

Export scripts require `ultralytics>=8.4.251`. LiteRT uses `nms=None` for raw one-to-many outputs with Android-side
NMS. Core ML uses `nms=False` for NMS-free detect, segment, pose, and OBB outputs; classification, semantic, and depth
retain their native outputs. `nms=True` embeds NMS where supported. The `end2end` metadata field describes the
exported graph; use `nms` to configure exports. Android static `int8` keeps compact int8 weights while compiling fully
on Snapdragon and Dimensity 9500 NPUs as well as LiteRT GPU and XNNPACK CPU backends.

If you want the simplest “start from the default Ultralytics model” entry point, prefer `YOLO.defaultOfficialModel()`.

## 📁 Custom Models

You can also point the plugin at your own fine-tuned exported model:

```dart
final yolo = YOLO(modelPath: 'assets/models/my-finetuned-model.tflite');
```

Supported sources:

- official model ID, for example `yolo26n`
- Flutter asset path
- local file path
- `http` or `https` URL

If the exported model metadata includes `task`, the plugin resolves it automatically. If metadata is missing or ambiguous, pass `task` explicitly:

```dart
final yolo = YOLO(
  modelPath: 'assets/models/my-finetuned-model.tflite',
  task: YOLOTask.detect,
);
```

### Platform imports and offline selection

The example app accepts short-lived Platform import links through the QR button in the bottom toolbar or verified Android App Links. It resolves the descriptor on Platform, confirms the task and device format, and downloads directly from storage. A full export ID supplies the filename to `YOLOModelResolver.resolve(modelPath: ..., task: ..., filename: ..., expectedSize: ...)`, preventing collisions between signed URLs or matching model basenames. The resolver streams to a temporary file and validates the byte count before installation. The resolver checks embedded task metadata before the model is saved and removes a named installation when validation fails, so a retry downloads a fresh artifact.

`YOLOModelManager.installedModels`, `saveInstalledModel`, and `removeInstalledModel` own the local catalog of artifacts installed directly in the application documents directory; registration rejects paths outside that directory. `YOLOShowcase(model: installedModel, onImportModel: ...)` lets the host select an installed model and handle a decoded QR value. QR mode reads the existing camera frames; tap **Cancel** or the QR button again to return to live inference, or scan a code to open the host’s download confirmation. Apple camera owners share the SDK’s QR decoder; Android reads its existing analyzer bitmap. Tap the active model's name to open the **Models** picker, which lists **Custom** imports first, followed by compact **Official** task rows with size choices. The **Custom** section provides a **Scan QR** row and a help button for the [Platform export guide](https://docs.ultralytics.com/platform/train/models#export-model). The header shows the task above the model name and adds **Custom** for imports; successful selection persists and restores offline. The app-link handler is confined to the example; other plugin consumers configure their own domain associations. Platform associates the production iOS URL with the native iOS app, while the Flutter iOS example scans Core ML export codes in-app.

## 🍳 Custom Model Cookbook

### 1. Bundled Flutter asset on Android

```dart
final yolo = YOLO(modelPath: 'assets/models/custom.tflite');
```

### 2. Bundled Flutter asset on iOS

```dart
final yolo = YOLO(modelPath: 'assets/models/custom.mlpackage.zip');
```

### 3. Model added directly to the iOS app bundle

```dart
final yolo = YOLO(modelPath: 'MyModel.mlpackage');
```

### 4. Local file already downloaded by your app

```dart
final yolo = YOLO(modelPath: file.path);
```

### 5. Remote URL resolved by the plugin

```dart
final yolo = YOLO(
  modelPath: 'https://example.com/models/custom.tflite',
  task: YOLOTask.detect,
);
```

Use explicit `task` only when the export does not include it or when you already know the metadata is missing.

## 🧠 Metadata Resolution

Exported metadata commonly includes:

- `task`
- `names`
- image size and stride
- author/version/export details

The plugin uses that metadata to keep the Dart API simpler:

- `task` can usually be omitted
- class names can come directly from the export
- model switching uses the same metadata-based resolution path

If you want to inspect a model without loading it for inference:

```dart
final info = await YOLO.inspectModel('assets/models/custom.tflite');
print(info['task']);
print(info['labels']);
```

## 🏗️ Platform Asset Placement

### Android

You can use either:

- native assets in `android/app/src/main/assets/`
- Flutter assets such as `assets/models/custom.tflite`

Flutter asset models are copied into app storage automatically before loading.

### iOS

You can use either:

- `.mlpackage` or `.mlmodel` files added to `ios/Runner.xcworkspace`
- zipped Core ML packages in Flutter assets, for example `assets/models/custom.mlpackage.zip`

For Flutter assets on iOS, use `.mlpackage.zip` so the package can unpack the model into app storage before loading it.

## 🍏 Core AI (Opt-In)

Core ML (`.mlpackage`) remains the default, and official model IDs always resolve to Core ML on iOS. Core AI (`.aimodel`)
is an opt-in for iOS 27 and later devices: pass an `.aimodel` path, an `.aimodel.zip` Flutter asset, or an `.aimodel.zip`
URL. It is not available on earlier iOS versions or in the iOS Simulator, where loading an `.aimodel` fails with a load
error. The file extension is the only switch. The Ultralytics iOS app exposes the same opt-in as a Settings toggle (off
by default).

```dart
// Official opt-in asset, downloaded and cached on first use
final yolo = YOLO(modelPath: 'https://github.com/ultralytics/yolo-ios-app/releases/download/v8.3.0/yolo26n.aimodel.zip');
// Your own export, bundled as a Flutter asset
final custom = YOLO(modelPath: 'assets/models/custom.aimodel.zip');
```

The official opt-in assets are the `<model>.aimodel.zip` files on the [yolo-ios-app `v8.3.0`](https://github.com/ultralytics/yolo-ios-app/releases/tag/v8.3.0) release, for the same
35 model IDs as Core ML. They are INT8 (`quantize=8`, weights and activations) and use the raw one-to-many head for
detect, segment, pose, and OBB, decoded by the `UltralyticsYOLO` SDK's Swift NMS. To export your own, use
`ultralytics>=8.4.252` on macOS 26 or later with Apple silicon, then zip the `.aimodel` directory, keeping it as the
top-level entry:

```python
from ultralytics import YOLO

# Use 224 for classification and 640 for every other mobile task. Do not pass nms=False for Core AI.
# Choose one export. All three write yolo26n.aimodel.
# INT8 weights and activations calibrated on a dataset, as the official assets
YOLO("yolo26n.pt").export(format="coreai", quantize=8, data="coco128.yaml", imgsz=640)
YOLO("yolo26n.pt").export(format="coreai", quantize="w8a16", imgsz=640)  # INT8 weights, no calibration data
YOLO("yolo26n.pt").export(format="coreai", quantize=16, imgsz=640)  # FP16
```

With hardware acceleration in the native `UltralyticsYOLO` 8.9.26 SDK on an iPhone 17 Pro with iOS 27.3, the official
INT8 Core AI assets were faster end to end than the official Core ML assets for all seven YOLO26n tasks, and 1.3x to
1.5x faster for YOLO26s to x detection. INT8 took 2.35 against 3.06 ms for YOLO26n detection and 3.95 against 4.69 ms
for depth. It was the fastest Core AI precision except for classification, where W8A16 won, and FP16 YOLO26m, l, and x
were slower than Core ML. The INT8 assets are about the download size of the Core ML assets, half of FP16. On the CPU
alone, Core AI INT8 was about 3x slower than Core ML, so keep Core ML there. Read the
[yolo-ios-app performance record](https://github.com/ultralytics/yolo-ios-app/blob/main/docs/performance.md) for the
trade-offs before opting in.

## 🐍 Official Asset Maintenance

Official release assets are generated from YOLO26 checkpoints with task/size loops so the app, package, and release assets use the same naming scheme.

| Runtime      | Existing export path                                                    | Release                                                                                          |
| ------------ | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| LiteRT int8  | [`scripts/export-tflite-models.py`](../scripts/export-tflite-models.py) | [yolo-flutter-app `v0.7.0`](https://github.com/ultralytics/yolo-flutter-app/releases/tag/v0.7.0) |
| QNN          | Ultralytics QNN export (`224` cls; `640` others)                        | [yolo-flutter-app `v0.7.0`](https://github.com/ultralytics/yolo-flutter-app/releases/tag/v0.7.0) |
| Core ML int8 | `../yolo-ios-app/scripts/export-models.py`                              | [yolo-ios-app `v8.3.0`](https://github.com/ultralytics/yolo-ios-app/releases/tag/v8.3.0)         |

`scripts/export-tflite-models.py` is the source of truth for Android export settings, verification, output names, and optional release upload. The Core ML counterpart in `../yolo-ios-app` owns the Apple asset export settings and packaging.

### Export Android LiteRT Assets

Use Linux x86 or macOS with Python ≥3.10 for LiteRT export.

```bash
uv venv --python 3.12 .venv
uv pip install --torch-backend cpu "ultralytics-opencv-headless[export-litert]>=8.4.251"
uv run python scripts/export-tflite-models.py --verify
```

Use `--upload --repo ultralytics/yolo-flutter-app --tag v0.7.0` to upload or refresh the `.tflite` assets. The
script exports YOLO26 `n/s/m/l/x` models for every task in its `TASKS` registry, including depth. Output files are
written under `exports/yolo26-tflite/release-assets/` and are ignored by Git. Static `int8` quantization keeps compact
int8 weights with calibrated int8 activations and FP32 head outputs so every task runs on Snapdragon and Dimensity 9500 NPUs
as well as GPU and CPU. Use Ultralytics QNN export on a supported QNN export host with `ultralytics>=8.4.188` and
`nms=None` to export the matching QNN assets for HTP v73 and v81. QNN uses raw one-to-many outputs with Android-side
NMS; it does not support the NMS-free head or embedded NMS.

Android inference runs on LiteRT 2.x with an automatic NPU → GPU → CPU accelerator ladder (the NPU only when the app
packages LiteRT's NPU runtime). Static `int8` assets are the official download artifacts; the NPU compiles all seven
tasks on Snapdragon and Dimensity 9500, and other devices run on the GPU or XNNPACK CPU:

```python
# Requires ultralytics>=8.4.251
from ultralytics import YOLO

YOLO("yolo26n.pt").export(format="litert", quantize=8, nms=None, imgsz=640)
# Classification models use imgsz=224.
```

## 🔄 Switching Models

`YOLO`, `YOLOView`, and `YOLOViewController.switchModel()` all use the same resolver.

That means switching models supports:

- official model IDs
- asset paths
- local file paths
- remote URLs
- metadata-inferred tasks

Example:

```dart
final controller = YOLOViewController();

await controller.switchModel('yolo26n');
await controller.switchModel('assets/models/custom.tflite', YOLOTask.detect);
```

## ✅ Recommendations

- Start with `YOLO.officialModels()` when you want the simplest path.
- Use official IDs for the default app flow.
- Use custom models when you need a specific export or fine-tuned model.
- Prefer metadata-driven loading over hardcoded task/model tables.
- Pass `task` only when the export does not carry it.

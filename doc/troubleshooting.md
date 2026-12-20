---
title: Troubleshooting
description: Common installation, model-loading, and runtime issues in YOLO Flutter
path: /integrations/flutter/troubleshooting/
---

# Troubleshooting Guide

This guide focuses on the current plugin flow: metadata-first model resolution, official model IDs, and shared switching behavior across `YOLO`, `YOLOView`, and `YOLOViewController`.

## 🚨 Installation Problems

### MissingPluginException

```bash
flutter clean
flutter pub get
flutter run
```

### iOS build errors

Make sure:

- the app's deployment target is `15.0` or higher with Xcode 27 (older toolchains support `13.0`)
- Swift Package Manager is enabled (Flutter's default; `flutter config --enable-swift-package-manager` turns it back on, and your app's `pubspec.yaml` must not set `enable-swift-package-manager: false` under `flutter: config:`). CocoaPods is not supported since 0.9.0; 0.8.3 is the last version with CocoaPods support
- the app was fully restarted after adding the plugin

### Android SDK / API errors

Make sure your app uses:

- `minSdkVersion 24`
- `compileSdkVersion 36`
- `targetSdkVersion 36`
- Kotlin Gradle plugin 2.3+ (`org.jetbrains.kotlin.android` in `android/settings.gradle`); LiteRT's Kotlin API is built with Kotlin 2.4, so older plugins fail with `Module was compiled with an incompatible version of Kotlin`

## 📦 Model Loading Problems

### Model file not found

Check what the plugin can see:

```dart
final info = await YOLO.checkModelExists('yolo26n');
print(info); // {'exists': ..., 'path': ..., 'location': ...}

final paths = await YOLO.getStoragePaths();
print(paths);
```

If you use a custom model:

- Android Flutter assets should point at `.tflite`
- iOS Flutter assets should point at `.mlpackage.zip`
- iOS bundled models should be added to `ios/Runner.xcworkspace`

### Model loads only on one platform

Do not assume the same official artifact exists everywhere. Use:

```dart
final models = YOLO.officialModels();
print(models);
```

That list reflects the current platform only.

### Task mismatch errors

If you pass `task`, it must match the model metadata when metadata exists.

If you are unsure, inspect the model first:

```dart
final info = await YOLO.inspectModel('assets/models/custom.tflite');
print(info);
```

Then either:

- omit `task` and trust metadata
- or pass the correct matching `task`

## 🔄 switchModel Problems

`YOLOViewController.switchModel()` now uses the same resolver as normal model loading.

That means these are all valid:

```dart
await controller.switchModel('yolo26n');
await controller.switchModel('assets/models/custom.tflite', YOLOTask.detect);
await controller.switchModel('https://example.com/model.tflite', YOLOTask.detect);
```

If switching fails:

1. verify the path or URL is real
2. check whether the custom export carries `task`
3. inspect the model metadata
4. read the thrown error instead of retrying with path hacks

## 📷 Camera Starts But No Inference Runs

If the camera appears but you get no detections:

- the model may have failed to load
- the path may be wrong
- the task may not match metadata
- the thresholds may be too aggressive

Start with a known-good path:

```dart
YOLOView(
  modelPath: 'yolo26n',
  onResult: (results) {
    print(results.length);
  },
)
```

Then switch to your custom model only after the baseline works.

## ⚡ Slow Performance

Start with the basic fixes first:

- use `yolo26n`
- increase `confidenceThreshold`
- reduce `numItemsThreshold`
- lower `maxFPS` in `YOLOStreamingConfig`
- disable masks or original frame delivery if you do not need them

Example:

```dart
await controller.setThresholds(
  confidenceThreshold: 0.6,
  iouThreshold: 0.3,
  numItemsThreshold: 10,
);
```

### Android detections run slow / not on GPU

Android inference runs on LiteRT 2.x with an automatic NPU → GPU → CPU accelerator ladder (the NPU only when the app packages LiteRT's NPU runtime). Official static INT8 YOLO26 LiteRT assets (`*_int8.tflite`) compile fully on Snapdragon and MediaTek NPUs (when packaged) and on the LiteRT GPU on supported devices, falling back to CPU when the GPU cannot compile a graph. To export a static INT8 LiteRT model:

```python
# Requires ultralytics>=8.4.250
from ultralytics import YOLO

YOLO("yolo26n.pt").export(format="litert", quantize=8, data="coco128.yaml", nms=None, imgsz=640)
# Classification models use imgsz=224.
```

On a Samsung Galaxy S26, the official `yolo26n_int8.tflite` asset compiles fully on the LiteRT OpenCL GPU delegate and takes 14.7 ms per image (12.5 ms inference); on a Xiaomi 17 (Snapdragon 8 Elite Gen 5), it compiles fully on the Hexagon NPU in 3.8 ms per image (2.0 ms inference). See the [performance guide](performance.md) for every task and device. Leave `useGpu: true` (the default), inspect LiteRT logs for `DispatchDelegate`, `LITERT_CL`, or CPU fallback, and benchmark the exact model you plan to ship.

## 🧠 Memory Issues

If memory use grows too high:

- dispose unused `YOLO` instances
- avoid unnecessary multi-instance setups
- prefer smaller models
- keep one active camera screen at a time

```dart
await yolo.dispose();
```

## 🖥️ GPU Issues

If model loading or inference is unstable on specific devices, disable GPU:

```dart
final yolo = YOLO(
  modelPath: 'yolo26n',
  useGpu: false,
);
```

The same applies to `YOLOView`.

## 🧱 Release Build Crashes / No Detections (Android)

If everything works in debug but a release build crashes on model load or returns no detections, R8 may have stripped the LiteRT 2.x classes that the native code reaches via JNI/reflection.

The plugin ships consumer R8 rules that keep these classes automatically, so most apps need no extra setup. If you use a custom R8/ProGuard configuration that overrides them, add to `android/app/proguard-rules.pro`:

```pro
-keep class com.google.ai.edge.litert.** { *; }
-keep interface com.google.ai.edge.litert.** { *; }
-dontwarn com.google.ai.edge.litert.**
-keep class org.tensorflow.** { *; }
-dontwarn org.tensorflow.**
```

## ✅ Fast Debug Checklist

1. Verify the model path or official ID.
2. Check `YOLO.officialModels()` on the running platform.
3. Inspect metadata with `YOLO.inspectModel()`.
4. Omit `task` unless the export lacks metadata.
5. Test first with `yolo26n`.

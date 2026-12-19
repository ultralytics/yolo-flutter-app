---
title: Installation
description: How to add Ultralytics YOLO to your Flutter project - complete setup guide for iOS and Android
path: /integrations/flutter/install/
---

# Installation Guide

Get the Ultralytics YOLO Flutter plugin up and running in your project with this comprehensive installation guide.

## 📦 Add to pubspec.yaml

Add the plugin to your Flutter project's `pubspec.yaml`:

Package: https://pub.dev/packages/ultralytics_yolo

```yaml
dependencies:
  flutter:
    sdk: flutter
  material_ui: ^1.11.1
  ultralytics_yolo: ^0.8.3
```

Run the installation command:

```bash
flutter pub get
```

## 📱 Platform-Specific Setup

### iOS Configuration

The plugin ships for **both Swift Package Manager and CocoaPods**, so it works whichever build system your app uses — no plugin-specific setup is required either way. CocoaPods is Flutter's default; opt into Swift Package Manager with `flutter config --enable-swift-package-manager`, which we recommend: CocoaPods trunk stopped accepting releases in December 2026, so CocoaPods builds stay on UltralyticsYOLO 8.9.24, while Swift Package Manager builds get current releases such as 8.9.25, with faster Core AI decoding. On iOS the YOLO inference core is the shared [`UltralyticsYOLO` Swift package](https://github.com/ultralytics/yolo-ios-app), resolved automatically by whichever build system is active.

#### 1. Update iOS Deployment Target

[Xcode 27 requires iOS 15.0 or later](https://developer.apple.com/xcode/system-requirements). Set your app's deployment target to 15.0; the plugin still supports iOS 13.0 with older toolchains. For CocoaPods apps, edit `ios/Podfile`:

```ruby
# ios/Podfile
platform :ios, '15.0'
```

In your existing `post_install` block, raise any pod target's `IPHONEOS_DEPLOYMENT_TARGET` below `15.0` to `15.0`, as shown in the [example Podfile](https://github.com/ultralytics/yolo-flutter-app/blob/main/example/ios/Podfile).

For Swift Package Manager apps, set the **iOS Deployment Target** to 15.0 on the Runner target in Xcode.

#### 2. Camera Permission (Optional)

If using camera features, add permissions to `ios/Info.plist`:

```xml
<!-- ios/Info.plist -->
<key>NSCameraUsageDescription</key>
<string>This app needs camera access for real-time object detection</string>
```

#### 3. Clean and Rebuild

```bash
flutter clean
flutter pub get
cd ios && pod install --repo-update # CocoaPods apps only; Swift Package Manager resolves on build
cd .. && flutter run
```

### Android Configuration

#### 1. Update Minimum SDK Version

Edit `android/app/build.gradle`:

```gradle
// android/app/build.gradle
android {
    compileSdkVersion 36

    defaultConfig {
        minSdkVersion 24  // Minimum API level 24 required
        targetSdkVersion 36
    }
}
```

#### 2. Camera Permission (Optional)

Add permissions to `android/app/src/main/AndroidManifest.xml`:

```xml
<!-- android/app/src/main/AndroidManifest.xml -->
<uses-permission android:name="android.permission.CAMERA" />
```

#### 3. Qualcomm NPU (Optional)

TFLite is the default Android engine and needs no configuration. To run `*_qnn.onnx` models on the Hexagon NPU
(Snapdragon 8 Gen 2 or newer), add the ONNX Runtime QNN runtime to your app — see the
[NPU section of the README](../README.md#4-qualcomm-npu-models-android-opt-in) for the three required
`build.gradle` additions.

#### 4. ProGuard / R8 Configuration (Release Builds)

The plugin ships consumer R8 rules that keep the LiteRT 2.x classes (`com.google.ai.edge.litert.**`) and metadata classes its native code reaches via JNI/reflection, so a standard release build needs no extra configuration.

If you use a custom R8 setup that strips these rules, the app can crash on model load (or report no detections) in release builds. In that case add to `android/app/proguard-rules.pro`:

```pro
# android/app/proguard-rules.pro
-keep class com.google.ai.edge.litert.** { *; }
-keep interface com.google.ai.edge.litert.** { *; }
-dontwarn com.google.ai.edge.litert.**
-keep class org.tensorflow.** { *; }
-keep class com.ultralytics.** { *; }
-dontwarn org.tensorflow.**
```

## 🎯 Model Setup

The simplest setup is to use an official model ID:

```dart
final yolo = YOLO(modelPath: 'yolo26n');
```

Use `YOLO.officialModels()` to see which IDs are available on the current platform.

For custom models:

- Android Flutter assets: `.tflite`
- iOS Flutter assets: `.mlpackage.zip`, or opt-in Core AI `.aimodel.zip` on iOS 27+ devices (see the [model guide](models.md))
- iOS bundled models: `.mlpackage` or `.mlmodel`

See [Quick Start](quickstart.md#-step-3-add-a-model) for the full flow.

## ✅ Verify Installation

Create a simple test to verify everything works:

```dart
// lib/test_yolo.dart
import 'package:material_ui/material_ui.dart';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';

class TestYOLO extends StatelessWidget {
  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: Text('YOLO Test')),
      body: Center(
        child: ElevatedButton(
          child: Text('Test YOLO'),
          onPressed: () async {
            try {
              final yolo = YOLO(
                modelPath: 'yolo26n',
              );

              await yolo.loadModel();
              debugPrint('YOLO loaded successfully');

              ScaffoldMessenger.of(context).showSnackBar(
                const SnackBar(content: Text('YOLO plugin working!')),
              );
            } catch (e) {
              debugPrint('Error: $e');
              ScaffoldMessenger.of(context).showSnackBar(
                SnackBar(content: Text('Error: $e')),
              );
            }
          },
        ),
      ),
    );
  }
}
```

## 🚀 Performance Optimization

### iOS Optimization

iOS inference runs on Core ML, which automatically uses the Neural Engine and GPU when available, so no extra configuration is required. Ship a Core ML model (`.mlpackage`/`.mlmodel`, or `.mlpackage.zip` in Flutter assets) and run on a real device for accurate performance.

### Android Optimization

Android inference runs on LiteRT 2.x via `CompiledModel`, which automatically tries a GPU → CPU accelerator ladder. Official w8a32 YOLO26 LiteRT assets (int8 weights, FP32 activations) compile on the LiteRT GPU path on supported devices, but GPU coverage depends on the device driver and graph; graphs the GPU cannot compile fall back to CPU. Confirm actual delegate placement from device logs. non-end-to-end exports are still useful for GPU benchmarking (the GPU delegate runs them in FP16):

```python
# Requires ultralytics>=8.4.142
from ultralytics import YOLO

YOLO("yolo26n.pt").export(format="litert", nms=None, imgsz=640)
# Classification models use imgsz=224.
```

Keep `useGpu: true` for the automatic LiteRT GPU -> CPU ladder. See the [Performance Guide](performance.md) for the current device results.

You can also restrict native ABIs:

```gradle
// android/app/build.gradle
android {
    defaultConfig {
        ndk {
            abiFilters 'arm64-v8a', 'armeabi-v7a'
        }
    }
}
```

## 🛠️ Development vs Production

### Development Setup

- Use smaller models (`yolo26n`) for faster iteration
- Enable debug logging
- Test on real devices for accurate performance

### Production Setup

- Optimize model size vs accuracy trade-offs
- Enable ProGuard/R8 code shrinking (the plugin's consumer rules keep LiteRT classes automatically)
- Test memory usage under load
- On Android, keep `useGpu: true` for the LiteRT GPU -> CPU ladder and verify delegate placement on target devices

## 📋 Requirements Summary

| Platform    | Minimum Version | Recommended   |
| ----------- | --------------- | ------------- |
| **iOS**     | 13.0+           | 15.0+         |
| **Android** | API 24+         | API 28+       |
| **Kotlin**  | 2.3+ (Android)  | Latest stable |
| **Flutter** | 3.47.0+         | Latest stable |
| **Dart**    | 3.13.0+         | Latest stable |

## 🔍 Troubleshooting Installation

### Common Issues

**Issue**: `MissingPluginException`

```bash
# Solution: Clean and rebuild
flutter clean
flutter pub get
flutter run
```

**Issue**: iOS build fails with "No such module"

```bash
# CocoaPods apps: refresh pods
cd ios && pod install --repo-update
# Swift Package Manager apps: re-resolve packages
flutter clean && flutter pub get
```

**Issue**: Android build fails with "API level" error

```bash
# Solution: Update compileSdkVersion and targetSdkVersion in android/app/build.gradle to 36
```

**Issue**: Model file not found

```bash
# Solution: Verify assets are correctly configured in pubspec.yaml
flutter packages get
```

## ✨ Next Steps

Once installation is complete:

1. **[⚡ Quick Start](quickstart.md)** - Get your first YOLO detection running
2. **[📖 Usage Guide](usage.md)** - Explore advanced features
3. **[🚀 Performance](performance.md)** - Optimize for your use case

---

**Need help?** Check our [troubleshooting guide](troubleshooting.md) or reach out to the [community](https://discord.com/invite/ultralytics).

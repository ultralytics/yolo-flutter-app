# `useGpu` Feature

## Overview

`useGpu` lets you choose whether inference should prefer GPU-backed execution when the platform supports it.

The default is still:

```dart
useGpu: true
```

That is usually the best choice for performance: on Android it engages the LiteRT 2.x NPU when the app packages LiteRT's NPU runtime and the whole model compiles for it, otherwise the GPU when the model is GPU-compatible, and otherwise falls back to CPU. Disabling GPU is useful when a device-specific GPU path is unstable.

## Basic Usage

```dart
final yolo = YOLO(
  modelPath: 'yolo26n',
  useGpu: false,
);
```

For `YOLOView`:

```dart
YOLOView(
  modelPath: 'yolo26n',
  useGpu: false,
  onResult: (results) {},
)
```

## When To Disable GPU

Disable GPU when:

- model initialization crashes on specific devices
- you are debugging load failures
- reliability matters more than peak throughput

## Platform Behavior

### Android

Android inference runs on LiteRT 2.x (Google's rebrand of TensorFlow Lite) via the `CompiledModel` API, with an automatic **NPU → GPU → CPU accelerator ladder**:

- `useGpu: true` requests hardware acceleration. When the app packages LiteRT's runtime for the device's NPU (`litert-npu-runtime-*`) and every op of the model compiles for it, the model runs on the NPU. Otherwise the plugin compiles the whole model for the GPU when it can; models the GPU cannot compile fall back to XNNPACK CPU. On Tensor G5 (Pixel 10), models with `int8` in the file name, which include all official Android models, go straight to the CPU because it runs them faster than the GPU does.
- `useGpu: false` runs on XNNPACK CPU.

The plugin adds no NPU runtime itself, and uses the NPU only on Android 12 (API 31) or later, which reports the SoC vendor, and on MediaTek only on the Dimensity 9500 (LiteRT 2.5.0 crashes on Android 13 MediaTek drivers, and other tested chips cannot compile the official models or take over 20 seconds to load them). To enable the NPU, add LiteRT's runtime for each vendor you target and have Android extract native libraries, since LiteRT loads the vendor's dispatch library from the app's native library directory. Google Tensor is left out because its on-device compiler serves only allowlisted apps, and Samsung Exynos has no published LiteRT Maven runtime or on-device compiler (both run on the GPU; see the [Performance Guide](performance.md)).

Because `qnn-runtime` adds ~72 MB compressed (~220 MB uncompressed) of Qualcomm compiler and Hexagon libraries while `litert-npu-runtime-mediatek` is only ~0.6 MB, the example app keeps MediaTek in `:app` and delivers Qualcomm via install-time Play Feature Delivery modules (`example/android/qualcomm_npu/`: one shared, plus one per Hexagon version) targeted to supported Snapdragon SoCs in `example/android/app/device_targeting_configuration.xml` (~80 MB downloads on Snapdragon, ~34 MB on Pixel, Galaxy Exynos, and MediaTek). For a single-module app (without Play Feature Delivery), add both runtimes directly to `android/app/build.gradle`:

```groovy
android {
    packaging {
        jniLibs {
            useLegacyPackaging = true
            // LiteRT uses Hexagon HTP v68-v81 only; excluding unused DSP, QNN GPU, and unreleased v85 libs trims arm64 size.
            excludes += ["**/libQnnDsp*.so", "**/libQnnGpu.so", "**/libQnnHtpV85*.so"]
        }
    }
}

dependencies {
    implementation("com.google.ai.edge.litert:litert-npu-runtime-qualcomm:2.5.0")
    implementation("com.qualcomm.qti:qnn-runtime:2.53.0") // the QAIRT LiteRT 2.5.0 is built against
    implementation("com.google.ai.edge.litert:litert-npu-runtime-mediatek:2.5.0")
}
```

NNAPI is no longer used (it is deprecated and slower).

Official static INT8 YOLO26 LiteRT assets (`*_int8.tflite`) keep the compact int8 weight footprint while compiling
fully on Qualcomm Hexagon and MediaTek Dimensity 9500 NPUs, as well as LiteRT GPU and XNNPACK CPU backends. To export your own
static INT8 model:

```python
# Requires ultralytics>=8.4.251
from ultralytics import YOLO

YOLO("yolo26n.pt").export(format="litert", quantize=8, nms=None, imgsz=640)
# Classification models use imgsz=224.
```

`nms=None` selects the raw one-to-many head and leaves NMS to the plugin. Keep `useGpu: true` and verify the actual
accelerator from LiteRT logs. See the [performance guide](performance.md) for measured NPU, GPU, and CPU timings across
every task and device.

### iOS

- `useGpu: true` enables hardware-accelerated Core ML inference: `.cpuAndNeuralEngine` on iOS 16+ (the GPU is deliberately excluded to avoid contention with preview/overlay compositing), `.all` on older iOS
- `useGpu: false` pins inference to `.cpuOnly` (no Neural Engine or GPU)
- Opt-in Core AI models (`.aimodel`, iOS 27+) keep the same meaning: with `useGpu: true`, hardware acceleration lets Core AI place the model across the Neural Engine, GPU and CPU; `useGpu: false` pins to CPU. Single-image results report the `accelerator` as `ALL` or `CPU` for Core AI models

## Recommendation

Start with the default GPU setting.

Only force CPU mode when a real device shows instability:

```dart
final yolo = YOLO(
  modelPath: 'assets/models/custom.tflite',
  task: YOLOTask.detect,
  useGpu: false,
);
```

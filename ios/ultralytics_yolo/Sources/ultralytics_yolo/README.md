<a href="https://www.ultralytics.com"><img src="https://raw.githubusercontent.com/ultralytics/assets/main/logo/Ultralytics_Logotype_Original.svg" width="320" alt="Ultralytics logo"></a>

# iOS Native Layer

This directory contains the **Flutter-specific** iOS layer of the plugin. The shared YOLO inference core (Core ML model loading, metadata parsing, and the task-specific predictors) lives in the [`UltralyticsYOLO` Swift package](https://github.com/ultralytics/yolo-ios-app) and is consumed here via `import UltralyticsYOLO`, so the plugin and the native iOS app share a single source of truth.

These sources are compiled by **both** build systems from this same tree: the Swift Package manifest at `ios/ultralytics_yolo/Package.swift` (Swift Package Manager) and `ios/ultralytics_yolo.podspec` (CocoaPods). Bump the `UltralyticsYOLO` floor in `Package.swift`; the podspec stays at `>= 8.9.24`, the last UltralyticsYOLO pod, because CocoaPods trunk is read-only since December 2026.

## What Lives Here

- the platform view + method-channel bridge to the Dart API (`YOLOPlugin`, `YOLOInstanceManager`, `SwiftYOLOPlatformView`)
- the real-time camera/view layer (`YOLOView`, `VideoCapture`, `YOLOCamera`) and stream configuration (`YOLOStreamConfig`)

Core ML loading, metadata inspection, the per-task predictors, and annotation drawing (`BoundingBoxView`, class colors, pose keypoints, label style) come from the `UltralyticsYOLO` package — not this directory.

## Current Model Flow

The Flutter package resolves model source and task first, then the native iOS layer loads the resolved Core ML model.

That means the iOS native code is responsible for:

- reading Core ML metadata
- creating the correct predictor for the resolved task
- running inference and returning normalized results

It is not responsible for maintaining a separate example-only model catalog.

## Supported Inputs

The Flutter side can hand the iOS layer:

- an official model ID resolved into a cached Core ML package
- a bundled `.mlpackage` or `.mlmodel`
- an extracted `.mlpackage` originating from a Flutter asset `.mlpackage.zip`
- an opt-in Core AI `.aimodel` path, or one extracted from an `.aimodel.zip` Flutter asset or URL

Core ML (`.mlpackage`) remains the default. Core AI (`.aimodel`) is an opt-in for iOS 27 and later devices, selected only by
the file extension; it is not available on earlier iOS versions or in the iOS Simulator. It requires
`UltralyticsYOLO >= 8.9.15`, which owns Core AI loading; this layer only accepts the `.aimodel` suffix and reads the
Ultralytics metadata from `metadata.json` inside the asset. See the [model guide](../../../../doc/models.md) for the
export recipe and the [yolo-ios-app performance record](https://github.com/ultralytics/yolo-ios-app/blob/main/docs/performance.md) for the trade-offs.

## Export Reminder

With `ultralytics[export-coreml]>=8.4.142`, this detect export uses `nms=False` to select the NMS-free head, matching
the shipped Core ML assets and the Swift object detector:

```python
from ultralytics import YOLO

# Use 224 for classification and 640 for every other mobile task.
# Square [640, 640] works best when one model must run in both portrait and landscape.
# Ultralytics imgsz order is [height, width]; use [640, 384] for portrait-only or [384, 640] for landscape-only.
YOLO("yolo26n.pt").export(format="coreml", nms=False, imgsz=[640, 640])
```

Other tasks use the same square-orientation guidance and `nms=False`. Classification, semantic, and depth retain
their native outputs. Use `nms=None` for raw one-to-many outputs with Swift-side NMS, or `nms=True` for embedded NMS
on supported tasks. The `end2end` metadata field continues to describe the actual exported graph.

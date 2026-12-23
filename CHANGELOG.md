## 0.9.9

- **Fix**: Example app: keep the status and navigation bar icons light, so they stay readable on phones in light mode,
  and set up edge-to-edge display through Flutter instead of the AndroidX call that Google Play reports as deprecated.

## 0.9.8

- **Performance**: Run INT8 models on the CPU instead of the GPU on Tensor G5 (Pixel 10), where the CPU is faster:
  YOLO26n detect drops from 50 to 30 ms per image and classify from 19 to 3 ms. Float models still use the GPU.
- **Performance**: Example app: cut the Snapdragon Play Store download from 105 to 80 MB by delivering only the NPU files
  each phone needs.

## 0.9.7

- **Fix**: `YOLOShowcase` reopens the model you last selected. Before, the camera could keep running the default YOLO26n
  while the screen showed your custom model's name.
- **Fix**: `YOLOView` loads its first model through the same ordered queue as later switches, so a model changed while
  the camera view starts is no longer lost. `onModelLoad` now fires once the model is running, and a first model that
  fails to load natively calls `onModelError`.
- **Fix**: `YOLOView(useGpu: false)` still applies after switching models.
- **Fix**: Replacing the `controller` of a running `YOLOView` connects the new controller to the camera.

## 0.9.6

- **Fix**: Stop the app from crashing on launch on Android 13 MediaTek phones. On MediaTek, the NPU is now used only on
  the Dimensity 9500; other chips use the GPU or CPU, which also loads models faster on them.

## 0.9.5

- **Performance**: The official opt-in Core AI assets on the yolo-ios-app `v8.3.0` release are INT8 instead of FP16:
  half the download, and on an iPhone 17 Pro with iOS 27.3 and UltralyticsYOLO 8.9.26 faster end to end than the Core
  ML assets for all seven YOLO26n tasks and 1.3x to 1.5x faster for YOLO26s to x detection. Devices that cached an FP16
  asset download the INT8 one on the next load (cache `mobile-standard-v2`). The plugin requires UltralyticsYOLO
  `>= 8.9.26`, which prepares camera frames for Core AI faster and stops reconfiguring the camera on every frame.

## 0.9.4

- **Performance**: Deliver the Snapdragon NPU runtime via an install-time Play Feature Delivery module
  (`:qualcomm_npu`), cutting non-Snapdragon Play Store downloads from 111 MB to 33.7 MB while keeping full 7-task NPU
  acceleration on Snapdragon and MediaTek phones.
- **Fix**: Require `ultralytics>=8.4.251` in `scripts/export-tflite-models.py` and remove local NPU export
  monkey-patches now upstream.

## 0.9.3

- **Performance**: Official Android YOLO26 assets switch to static INT8 (`*_int8.tflite` on `v0.7.0`, cache
  `mobile-standard-v3`), accelerating all seven tasks on Snapdragon/MediaTek NPUs and 6-thread XNNPACK CPU.
- **Performance**: Android 12+ `useGpu: true` tries LiteRT 2.5 NPU before GPU when packaged and keeps it only on full
  NPU compilation.
- **Performance**: Example app bundles Snapdragon and MediaTek NPU runtimes by default.
- **Fix**: Fetch nano `.tflite` models before Flutter asset compilation on clean builds.

## 0.9.2

- **Performance**: Android uses LiteRT 2.5.0 (from 2.3.0) and CameraX 1.7.0, with the other Android libraries at their
  latest releases. CameraX 1.7 needs Android Gradle Plugin 8.9.1 or later and compileSdk 36, Flutter's defaults.
  LiteRT no longer pulls in Play asset delivery and WorkManager, so the plugin's WorkManager R8 rules are gone.
- **Fix**: The plugin builds with Flutter's built-in Kotlin, so Flutter no longer warns that it applies the Kotlin
  Gradle Plugin.

## 0.9.1

- **Fix**: Android release builds made with Android Gradle Plugin 9 no longer crash at startup with
  `Failed to create an instance of class androidx.work.impl.WorkDatabase`. R8 removed constructors that WorkManager,
  which LiteRT pulls in through Play asset delivery, calls by reflection; the plugin's consumer R8 rules now keep them.

## 0.9.0

- **Breaking**: iOS builds use Swift Package Manager only, Flutter's default; CocoaPods is no longer supported because
  its trunk stopped accepting releases in December 2026. If you turned Swift Package Manager off, run
  `flutter config --enable-swift-package-manager` and remove `enable-swift-package-manager: false` from your
  `pubspec.yaml`. Apps that must stay on CocoaPods can pin `ultralytics_yolo: 0.8.3`.

## 0.8.3

- **Performance**: On iOS with Swift Package Manager, the plugin requires UltralyticsYOLO `>= 8.9.25`, which decodes
  Core AI segment, semantic, pose and OBB outputs faster and matches Ultralytics Python's rotated NMS for OBB. On an
  iPhone 17 Pro with iOS 27.3, every tested YOLO26n Core AI precision (FP16, W8A16, INT8) is faster end to end than
  the Core ML assets for all seven tasks. CocoaPods builds stay on UltralyticsYOLO 8.9.24, the last pod, because
  CocoaPods trunk became read-only in December 2026.

## 0.8.2

- **Fix**: On Android, pose models exported with `nms=False` and more than 300 detections, such as `max_det=1000`,
  load instead of failing with `Unexpected pose output feature size`.

## 0.8.1

- **Fix**: On iOS, Core ML models exported with `nms=True` report the box score as confidence (nearly every box showed
  1.0), and segment and pose models whose outputs Core ML pads on device, such as `imgsz=320` exports, decode
  correctly. Requires UltralyticsYOLO `>= 8.9.24`.

## 0.8.0

- **Feature**: The plugin's widgets use Flutter's `material_ui` and `cupertino_ui` packages and require Flutter 3.47.0
  or newer. Apps still on `package:flutter/material.dart` migrate with
  `dart fix --apply --code=migrate_design_widgets`; `YOLOShowcase(theme:)` now takes `material_ui`'s `ThemeData`.

## 0.7.2

- **Feature**: Draw annotations in a model's Ultralytics Platform class colors (`colors` metadata) on Android and iOS.
  Requires UltralyticsYOLO `>= 8.9.19`.
- **Performance**: The Android live overlay draws detect, segment and pose without per-box allocations, and depth
  colorization is ~40% faster.
- **Fix**: Default NMS IoU to 0.5 on Android, iOS and Dart, matching Ultralytics predict.
- **Fix**: The iOS Swift package declares its FlutterFramework dependency; requires Flutter 3.41.0 or newer.

## 0.7.1

- **Feature**: Import Ultralytics Platform models by QR code and choose official or custom models in one list. Requires
  UltralyticsYOLO `>= 8.9.17` on iOS.
- **Feature**: Official Android models now download from the `v0.7.0` release, re-exported with Ultralytics 8.4.188
  (LiteRT 2.3 w8a32; QNN QAIRT 2.51, which needs `qnn-runtime` >= 2.51.0). Android caches refresh once.
- **Performance**: QNN depth inference on Snapdragon 8 Elite Gen 5 drops from 26.1 ms to 7.4 ms.
- **Fix**: Keep custom model caches distinct per export.

## 0.7.0

- **Breaking**: Android now requires `minSdkVersion 24` and Kotlin Gradle plugin 2.3 or newer, because LiteRT 2.3
  declares API 24 and ships Kotlin 2.4 metadata.
- **Feature**: Upgrade Android inference to LiteRT 2.3.0. For QNN, use `onnxruntime-android-qnn` 1.29.0 with
  `qnn-runtime` 2.51.0, which runs current Ultralytics QNN exports.

## 0.6.16

- **Fix**: Stretch depth inputs to match validation and calibration on Android and iOS, retaining the full model-resolution
  depth map. Requires UltralyticsYOLO `>= 8.9.16` on iOS through CocoaPods and Swift Package Manager.

## 0.6.15

- **Feature**: Add opt-in Apple Core AI support on iOS 27 and later devices: pass an `.aimodel` path, an `.aimodel.zip`
  Flutter asset, or an `.aimodel.zip` URL. Core ML remains the default, and official model IDs still resolve to Core ML.
  Requires UltralyticsYOLO `>= 8.9.15`.

## 0.6.14

- **Fix**: Reuse the UltralyticsYOLO label parser on iOS so `names` metadata in list form, with double-quoted keys, or
  with a negative key no longer yields wrong labels or traps. Requires UltralyticsYOLO `>= 8.9.14`.

## 0.6.13

- **Performance**: Use up to four processors available to the Android runtime for faster LiteRT CPU inference while
  preserving the reported limit on lower-core devices.

## 0.6.11

- **Fix**: Require UltralyticsYOLO `>= 8.9.13` on iOS for safe float16 object detection decoding.

## 0.6.10

- **Feature**: Add monocular depth estimation on Android and iOS, including official model-ID downloads, typed
  metric-depth results, and live color overlays. iOS requires UltralyticsYOLO `>= 8.9.12`.

## 0.6.9

- **Fix**: Android pose inference now derives the keypoint count from the model output feature width, allowing custom
  pose models such as 21-keypoint hand landmarks to return all keypoints instead of requiring COCO's 17-keypoint shape
  (#555).

## 0.6.8

- **Performance**: Speed up Android single-image preprocessing for NCHW LiteRT/QNN models by writing planar CHW input
  directly during RGB packing and clearing only real letterbox padding. Refresh the LiteRT/TFLite benchmark tables with
  the current Xiaomi 17 measurements, while documenting that live camera preprocessing still includes per-frame
  CameraX rotation and letterbox work.
- **Enhancement**: Require UltralyticsYOLO `>= 8.9.11` on iOS through both CocoaPods and Swift Package Manager.

## 0.6.7

- **Fix**: iOS share/capture composites overlays by lifting the live preview sublayers above the frozen frame instead of reconstructing them, so segmentation masks and pose keypoints now appear in shared images, oriented (OBB) boxes keep their rotation, and overlays stay below the on-screen controls. Simplifies `renderShareImage` to mirror the upstream YOLO iOS implementation.

## 0.6.6

- **Change**: Android release assets are now exported with the Ultralytics `format=litert` path (litert-torch + ai-edge-quantizer, requires `ultralytics>=8.4.83`), replacing the legacy onnx2tf TFLite export. The official assets switch to `w8a32` quantization (int8 weights, FP32 activations; `_w8a32.tflite`) on a new `v0.6.6` release — the smallest format that compiles on the LiteRT GPU delegate, requiring no calibration data. The previous `v0.3.5` int8 assets are left untouched so already-installed apps keep working.
- **Enhancement**: Android inference auto-detects the `.tflite` input layout — NCHW `[1,3,H,W]` (litert-torch, input `args_0`) vs NHWC `[1,H,W,3]` (legacy onnx2tf, input `images`) — and the segmentation mask-proto layout (NCHW vs NHWC), so both new `format=litert` exports and existing `.tflite` models run correctly.
- **Fix**: Segment, semantic, and pose models exported with `format=litert` now run correctly on Android. Their output tensors are named `output_N` rather than the legacy onnx2tf `Identity_N`, which the runtime now resolves so the predictors read the correct output shapes instead of failing.

## 0.6.5

- **Feature**: The iOS plugin now supports Swift Package Manager alongside CocoaPods. Sources moved to the SwiftPM
  layout (`ios/ultralytics_yolo/Sources/ultralytics_yolo/`) with a new `Package.swift` that pulls the shared
  `UltralyticsYOLO` inference core from yolo-ios-app over SPM; the podspec compiles the same tree, so existing
  CocoaPods consumers are unaffected. The example app now builds via SPM by default. Opt in from your own app with
  `flutter config --enable-swift-package-manager` (#541).

## 0.6.4

- **Feature**: Opt-in camera analysis resolution on Android — `YOLOStreamingConfig.analysisResolution` requests a
  higher CameraX analysis size (with closest-size fallback) so models with large inputs keep small-object detail;
  the default ~640x480 behavior is unchanged (#529).
- **Feature**: iOS results now carry the same `preMs`/`inferenceMs`/`postMs` per-stage timing as Android, in both
  single-image predictions and camera streams (requires the UltralyticsYOLO 8.9.5 pod).
- **Bug Fix**: iOS single-image `speed` is now reported in milliseconds — it was seconds, a 1000x discrepancy
  against Android.
- **Enhancement**: Replace deprecated window system-bar color setters with `SystemBarStyle`, resolving the Play
  Console Android 15 edge-to-edge warning.

## 0.6.3

- **Feature**: Qualcomm NPU support on Android — official `*_qnn.onnx` context-binary models (now published per HTP
  arch as `_v73`/`_v81` release assets) run on the Hexagon NPU through the ONNX Runtime QNN Execution Provider, with
  the runtime dependency kept out of pub.dev consumers' builds (`compileOnly`; opt in from the app).
- **Feature**: Per-stage timing in results and the showcase HUD: `preMs`, `inferenceMs` and `postMs` accompany
  `speed` on both platforms, shown as a breakdown line under the FPS readout.
- **Performance**: Detect/pose/OBB postprocessing decodes the flat model output directly (no reshape copies or JNI
  nested-array marshaling) and semantic segmentation consumes in-graph-ArgMax class maps — single-image semantic on
  the NPU drops from erratic 123-1065 ms to a stable ~44 ms.
- **Performance**: LiteRT GPU programs are cached on disk (`GpuOptions.serializationDir`), removing OpenCL
  recompilation from model re-opens.
- **Bug Fix**: LiteRT and ONNX Runtime outputs are read by their declared element type; probing integer tensors with
  float reads could crash the process.
- **Enhancement**: The model size row no longer stretches edge to edge in landscape; it fills width up to a
  portrait-phone cap and stays centered.

## 0.6.2

- **Bug Fix**: Compile the Android example app's Kotlin `MainActivity` into release bundles so Play Store installs can
  launch successfully.
- **Enhancement**: Add release AAB entrypoint verification to CI and the Play asset builder so missing launcher
  activity regressions fail before Play Console submission.
- **Enhancement**: Hide the torch control while the showcase is using the front camera.

## 0.6.1

- **Bug Fix**: Fix Android builds on AGP 9 by letting built-in Kotlin inherit the Java 17 target from
  `compileOptions` and registering Kotlin sources through the Kotlin source set (#520).

## 0.6.0

- **Breaking**: Remove the unused `getPlatformVersion` API from the platform interface and method channel — a plugin
  template leftover with no inference purpose.
- **Breaking**: Retire YOLO11 from the official auto-download registry; the official set is now the YOLO26 task×size
  matrix. YOLO11 (and any other) models still load via custom paths or URLs.
- **Bug Fix**: `YOLOViewController.setShowOverlays` called before the platform view attached was silently dropped;
  the controller now remembers the requested visibility and applies it on initialization (#506).
- **Feature**: Streamed OBB detections now always carry top-level `polygon` (pixel) and `polygonNormalized` (0-1)
  corner points plus `angle` (radians) on both platforms — previously normalized corners required `includeOBB` on
  Android and iOS live streams carried no parseable polygon at all. `YOLOResult` exposes the normalized corners via
  the new `obbPointsNormalized` field (#506).
- **Feature**: Per-frame streaming data now includes `imageWidth`/`imageHeight`, the dimensions of the upright frame
  that normalized detection coordinates refer to, enabling accurate custom overlay transforms (#506).
- **Enhancement**: Require UltralyticsYOLO pod `>= 8.9.4`, which adds the matching `YOLOView.showOverlays` toggle
  and a camera torch chip upstream.
- **Enhancement**: Migrate Android builds to Flutter's built-in Kotlin support, readying the plugin for AGP 9.
- **Enhancement**: Stamp the app version on the example screens, and align GPU fallback wording with whole-model
  compilation semantics across the docs.

## 0.5.1

- **Feature**: Expose camera torch control on `YOLOViewController` with `toggleTorch()` and an `isTorchEnabled`
  getter, and surface a torch toggle next to the zoom controls in `YOLOShowcase`.
- **Enhancement**: Default the `YOLOShowcase` model size to nano on launch and when switching tasks, matching the
  native iOS app's behavior.

## 0.5.0

- **Enhancement**: Build the iOS plugin on the shared Ultralytics `YOLO` Swift package so the Flutter plugin and the
  native iOS app share a single inference core (predictors, results, NMS, and plotting), removing the duplicated iOS
  Swift fork.

## 0.4.3

- **Bug Fix**: Unify Android preprocessing and postprocessing geometry so OBB, detect, segment, pose, and semantic
  overlays stay aligned across portrait and landscape rotation.
- **Bug Fix**: Crop segment masks to detection boxes on Android and iOS, matching Ultralytics mask postprocessing.
- **Bug Fix**: Make realtime profiling use one shared timing path so FPS and milliseconds are comparable across tasks.
- **Bug Fix**: Keep the Android showcase bottom bar full-width in landscape mode.

## 0.4.2

- **Bug Fix**: Improve Android physical camera selection so telephoto lenses remain selectable on logical multi-camera
  devices.
- **Enhancement**: Add the expanded YOLOShowcase info screen with Ultralytics resources, licensing, and package details.
- **Enhancement**: Make YOLOShowcase model downloads cancellable and restore the running model cleanly after cancellation
  or orientation changes.
- **Enhancement**: Refine YOLOShowcase landscape spacing and slider-label alignment while preserving portrait layout.
- **Documentation**: Normalize Ultralytics docs, license, and project links.

## 0.4.1

- **Enhancement**: Enable Android edge-to-edge handling in the example app for Android 15+ Play Store compatibility.
- **Enhancement**: Bump the Play Store example build to `0.4.1+2`.
- **Bug Fix**: Refresh camera lens chips after switching front/back cameras and include logical multi-camera physical
  lenses on Android so hidden telephoto cameras appear when the device exposes them.

## 0.4.0

- **Feature**: Add `YOLOShowcase` — a Material 3 one-import camera screen that mirrors the layout of the native Ultralytics YOLO iOS app (top model name + FPS, task and model-size segmented controls, threshold sliders, multi-lens picker, zoom indicator, share/flip/play-pause toolbar, plugin-bundled logo, animated tap-to-focus reticle).
- **Feature**: Ship 9 individual Material 3 widgets that `YOLOShowcase` composes, all exported from `package:ultralytics_yolo/ultralytics_yolo.dart`: `TaskSegmentedControl`, `ModelSizeSegmentedControl`, `ThresholdSliderRow`, `LensPicker`, `ZoomIndicator`, `CameraToolbar`, `FocusReticle`, `LogoOverlay`, `PerformanceLabel`. Build your own layout by composing them directly.
- **Feature**: New `YOLOViewController` methods on iOS + Android: `getAvailableLenses()` returns the device's ultra-wide / wide / telephoto lens info, `setLens(zoomFactor)` switches to the nearest lens, `tapToFocus(x, y)` focuses at view-relative coordinates, `capturePhoto({withOverlays})` returns a composited JPEG. New broadcast streams `zoomEvents`, `lensEvents`, `focusEvents` reflect native state changes.
- **Feature**: `YOLOModelManager.downloadProgress` exposes a `Stream<DownloadProgress>` of model-download fractions; `ModelSizeSegmentedControl` renders a `LinearProgressIndicator` overlay on the actively-downloading chip.
- **Enhancement**: Native iOS camera-flip plays a `UIVisualEffectView` blur transition matching the iOS showcase app. Pinch-driven zoom on both platforms auto-snaps to the nearest physical lens and emits the new `lens` event for the Dart layer.
- **Enhancement**: Plugin now bundles `assets/ultralytics_yolo_logotype.png` and `assets/focus_reticle.png` so consumers no longer need to copy them.
- **Enhancement**: Replace the third-party ZIP package used for iOS `.mlpackage.zip` extraction with a hardened internal extractor that validates central-directory metadata, CRC-32 checksums, unsafe paths, unsupported ZIP features, and implausible decompression sizes.
- **Feature**: Migrate Android inference to LiteRT 2.x (`com.google.ai.edge.litert:litert:2.1.5`, Google's rebrand of TensorFlow Lite) via the `CompiledModel` API, with an automatic GPU → CPU accelerator ladder: compatible graphs compile for the GPU, while unsupported graphs or ops may fall back to XNNPACK on CPU. NNAPI is no longer used (Google deprecated it and it was slower on modern devices). iOS continues to use Core ML.
- **Feature**: Add a non-end-to-end LiteRT path for Android GPU benchmarking — export with `nms=False, end2end=False` to get a raw detection head the GPU accelerator can compile, which the GPU delegate runs in FP16 (the plugin runs NMS on CPU in well under a millisecond). Official int8 assets remain the canonical downloads; int8 GPU coverage is device and graph dependent, so verify delegate placement on the target device.
- **Breaking**: Android now requires `minSdkVersion 23` because LiteRT 2.x declares API 23 as its minimum supported Android level.
- **Feature**: Auto-detect `task` and class labels for custom models from embedded model metadata — Ultralytics' appended-ZIP, with a standard TFLite (FlatBuffers) metadata fallback — so drag-and-drop custom models resolve their task and labels without explicit configuration.
- **Enhancement**: Ship consumer ProGuard/R8 keep rules so release builds don't strip LiteRT classes; consumers get this automatically.
- **Enhancement**: Convert camera frames to RGBA per frame instead of round-tripping through JPEG, removing a per-frame encode/decode cost on Android.
- **Enhancement**: Keep startup on the platform's automatic native launch screen and let `YOLOShowcase` own only the in-app loading state.
- **Enhancement**: Add an adaptive Android launcher icon.
- **Bug Fix**: Clip off-screen detection boxes to the view bounds on Android instead of shifting them back on-screen.
- **Breaking**: Removed `YOLOOverlay`, `YOLOOverlayTheme`, and `YOLOControls`. Bounding-box rendering is now native-only — drop any Dart-side `YOLOOverlay()` widgets you held.
- **Breaking**: Removed `YOLOView.showOverlays`, `YOLOView.overlayTheme`, and `YOLOView.showNativeUI` constructor parameters. Use `YOLOShowcase` for the full UI, or compose individual widgets over a bare `YOLOView`.
- **Breaking**: Removed `YOLOViewController.setShowUIControls` and `setShowOverlays`. They were companions to the removed `YOLOView` parameters above.

## 0.3.5

- **Feature**: Add YOLO26 semantic segmentation support on Android and iOS with official `yolo26*-sem` model IDs.
- **Bug Fix**: Return single-image pose keypoints in pixel coordinates to match `YOLOView` streaming and Python `Results.keypoints.xy`.
- **Enhancement**: Pin official model downloads to canonical release assets: Android TFLite from Flutter `v0.2.0` and iOS Core ML from YOLO iOS `v8.3.0`.
- **Documentation**: Update task lists, model guidance, and examples for the official Detect, Segment, Semantic, Classify, Pose, OBB order.

## 0.3.4

- **Bug Fix**: Preserve YOLO input aspect ratio on Android and iOS with letterbox preprocessing for detection-style tasks, center-crop classification preprocessing, and rotation-aware result remapping.
- **Documentation**: Clarify square export shapes for mixed portrait/landscape inference and refresh the README feature tables and app preview.

## 0.3.3

- **Bug Fix**: Improve Android overlay alignment and bitmap cleanup, harden iOS image inference crash paths, and remove unused platform code (#484).

## 0.3.2

- **Bug Fix**: Fix Android NDK C++ runtime linkage for release builds that failed with unresolved `std::__throw_length_error` symbols (#480, #481).

## 0.3.1

- **Feature**: Add `LensFacing.backWide` on Android to prefer the shortest-focal-length rear camera and fall back to the default back camera when unavailable (#478).
- **Bug Fix**: Fix iOS Core ML `useGpu: false` handling in the camera model-loading path (#475).
- **Bug Fix**: Fix iOS camera FPS reporting so live view metrics no longer stay at `0.0` (#477).
- **Bug Fix**: Fix Android preview padding with 3-button navigation mode across orientations (#476).
- **Bug Fix**: Fix Swift compilation for the iOS `loadModel` call (#474).

## 0.3.0

- **Feature**: Add package-level model resolution for official IDs, remote URLs, local files, and Flutter assets.
- **Enhancement**: Resolve `task` from exported metadata when available across `YOLO`, `YOLOView`, and `YOLOViewController.switchModel()`.
- **Enhancement**: Replace hardcoded release URL assumptions with an official model catalog and latest-release resolution.
- **Enhancement**: Add `YOLO.defaultOfficialModel()` to make the default official model path explicit for new users.
- **Bug Fix**: Enforce official Ultralytics defaults everywhere with `confidenceThreshold = 0.25` and `iouThreshold = 0.7`.
- **Compatibility**: Preserve deprecated API shims and widget wrapper exports to avoid regressions for existing integrations.
- **Cleanup**: Remove example-only model management duplication and update docs around the metadata-first flow.

## 0.2.0

- **Feature**: YOLO26 model release — `yolo26*` CoreML (`.mlpackage`) and TFLite (`.tflite`) artifacts published alongside YOLOv11 (#431, #432).
- **Enhancement**: YOLO property and method surface updates (#428).
- Documentation update for model downloads:
  - Official models are hosted as GitHub release assets rather than bundled in the package.
  - Added YOLO26 references alongside YOLOv11 for both CoreML (`.mlpackage`) and TFLite (`.tflite`) artifacts.
  - Clarified that models are pulled from release assets rather than packaged in the app.

## 0.1.46

- **Critical Bug Fix**: Fix SIGSEGV crash when YOLOView is disposed while TensorFlow Lite inference is running
  - **Root Cause**: Race condition where `onFrame` callback continued executing after `stop()` cleared resources and closed the TensorFlow Lite interpreter
  - **Fix**: Added `@Volatile` `isStopped` flag that is checked at multiple points in `onFrame` to prevent accessing closed resources

## 0.1.45

- **Critical Bug Fix**: Fix fatal crash when camera permission is denied or not granted on iOS
  - **iOS Fix**:
    - Added camera authorization status check (`AVCaptureDevice.authorizationStatus`) before attempting to access camera
    - Replaced `try!` with proper `do-catch` error handling for `AVCaptureDeviceInput` initialization

## 0.1.43

- **Enhancement**: Unify classification output format across all platforms to use official Results.summary() format
  - **Android**: Changed classification output to follow official Ultralytics Results.summary() format with `name`, `class`, `confidence` fields
  - **iOS**: Unified classification output to use `name`, `class`, `confidence` instead of `topClass`, `topConfidence`
  - **Format**: Classification results now follow the official format: `{name: String, class: Int, confidence: Double, top5: List}`
- **Bug Fix**: Fix Android CLASSIFY FloatArray compatibility issue by adding `.toList()` conversion for `top5Confs` to ensure Iterable compatibility when handling FloatArray and fix array bounds issues in Android classification top5 list iteration

## 0.1.42

- **Feature**: Add `lensFacing` parameter to `YOLOView` for default camera selection
  - Added `LensFacing` enum with `back` (default) and `front` values
  - Added `lensFacing` parameter to `YOLOView` widget (defaults to `LensFacing.back`)
  - **Android**: Added `setLensFacing()` method to `YOLOView` class
  - **Android**: Reads `lensFacing` from creation params and sets camera facing before initialization
  - **iOS**: Modified `YOLOView` init to accept `cameraPosition` parameter
  - **iOS**: Reads `lensFacing` from creation params and passes correct camera position to init
  - **Usage**: `YOLOView(lensFacing: LensFacing.front)` now starts with front camera by default
  - **Backward Compatible**: Defaults to back camera if not specified, maintaining existing behavior
  - **Example**: Updated example app controller to support `lensFacing` parameter

## 0.1.41

- **Bug Fix**: Fix `MissingPluginException` for default YOLO instances
  - Fixed critical issue where creating YOLO instances without `useMultiInstance: true` resulted in `MissingPluginException: No implementation found for method predictSingleImage on channel yolo_single_image_channel_default`
  - Modified `ChannelConfig.createChannel()` to treat `'default'` instance ID as null for backward compatibility
  - The native side registers the default channel as `yolo_single_image_channel` without any suffix
  - Now properly handles default instances by not appending `_default` suffix to channel name
  - **Upgrade Note**: If you experienced `MissingPluginException` errors with v0.1.38+, this version resolves the issue

## 0.1.40

- **Bug Fix**: Fix double overlay rendering when using `onResult` callback with native overlays enabled
  - **Root Cause**: When `showOverlays: true` and `onResult` callback was set, both native and Flutter overlays were rendering simultaneously, causing duplicate bounding boxes
  - **Flutter**: Added safeguard to clear existing `_currentDetections` when double-overlay scenario is detected
  - **Behavior**: Preserves original `showOverlays` contract (controls Flutter overlay) while preventing double rendering when native overlays are also enabled
  - **Impact**: Eliminates duplicate bounding boxes, improves performance by reducing unnecessary setState calls, and maintains full callback functionality without breaking existing API contract

## 0.1.39

- **Bug Fix**: Fix `showOverlays` parameter not hiding native platform bounding boxes
  - **Flutter**: Added `showOverlays` parameter to creation parameters passed to native code
  - **Flutter**: Added `setShowOverlays()` method to `YOLOViewController` for dynamic overlay control
  - **iOS**: Added `showOverlays` property to `YOLOView` class with getter/setter
  - **iOS**: Modified bounding box rendering logic to respect `showOverlays` parameter
  - **iOS**: Added `setShowOverlays` method channel handler in `SwiftYOLOPlatformView`
  - **Android**: Added `showOverlays` property and `setShowOverlays()` method to `YOLOView` class
  - **Android**: Modified `onDraw()` method to check `showOverlays` before drawing overlays
  - **Android**: Added `setShowOverlays` method channel handler in `YOLOPlatformView`
  - **Usage**: `YOLOView(showOverlays: false)` now properly hides both Flutter and native overlays
  - **Dynamic Control**: Use `yoloController.setShowOverlays(false)` to toggle overlays at runtime

## 0.1.38

- **Bug Fix**: iOS performance metrics not updating in `YOLOView`
  - Moved EventChannel subscription from `initState` to `_onPlatformViewCreated` to ensure native channel readiness on iOS
  - Aligned streaming config key with iOS by renaming `throttleInterval` to `throttleIntervalMs` when sending params
  - iOS now sources performance metrics from the latest inference result: `processingTimeMs = result.speed * 1000`, `fps = result.fps`
  - Added fallback to `YOLOStreamConfig.DEFAULT` when stream config is nil on iOS
  - Minor cleanup in `SwiftYOLOPlatformView.swift` for streamlined event dispatch

- **Example App**
  - Camera Inference Screen fixes for Detection and FPS

## 0.1.37

- **Critical Update**: Add Android 16KB page size support for Android 15+ compatibility
  - Upgraded to NDK r28 for automatic 16KB page size alignment
  - Updated Google AI Edge LiteRT (TensorFlow Lite) from 1.2.0 to 1.4.2
  - Ensured compatibility with Google Play's November 2025 requirement
  - Native libraries now support both 4KB (current) and 16KB (future) page sizes
  - Updated Android Gradle Plugin to 8.11.1 and Gradle to 8.14

## 0.1.36

- **New Feature**: implement UI controls on Android platform

## 0.1.35

- **Bug Fix**: Fix iOS numItemsThreshold inconsistency with Android

## 0.1.34

- **Bug Fix**: Fix originalImage being null in onStreamingData callback
  - Fixed issue where `originalImage` was consistently null despite `includeOriginalImage: true` being set
  - Capture original image data in BasePredictor before clearing currentBuffer

## 0.1.33

- **Bug Fix**: Fix setState callback issue in YOLOView
  - Fixed issue where `onResult` and `onStreamingData` callbacks would stop working after `setState` calls
  - Improved `didUpdateWidget` logic to prevent unnecessary subscription recreation when callbacks are functionally equivalent
  - Added subscription existence check to avoid recreating working subscriptions
  - Fixed Android compilation errors related to YOLOStreamConfig and method access

## 0.1.32

- **Bug Fix**: Fix Android crash in YOLOInstanceManager
  - Added compatibility methods for better API consistency

## 0.1.31

- **New Feature**: Add `useGpu` parameter for GPU acceleration control
  - Added `useGpu` parameter to `YOLO` constructor and `YOLOView` widget
  - Allows disabling GPU acceleration on problematic devices to prevent crashes
  - Supports fallback to CPU/NNAPI on Android and CPU-only mode on iOS
  - Cross-platform consistency: parameter works on both Android and iOS
  - Default value is `true` for backward compatibility
  - Added comprehensive example demonstrating GPU control and error handling
  - Updated documentation with usage examples and troubleshooting guide

**API Changes:**

- `YOLO` constructor now accepts optional `useGpu: bool = true` parameter
- `YOLOView` widget now accepts optional `useGpu: bool = true` parameter
- `YOLO.withClassifierOptions` constructor now accepts optional `useGpu: bool = true` parameter

## 0.1.30

- Remove pubspec models

## 0.1.29

- **Bug Fix**: Clarified model placement requirements for Android
  - For Android, models **must** be placed in `android/app/src/main/assets/` due to TensorFlow Lite's asset loading limitations.
  - For iOS, add models to the Xcode project as before.
  - The code changes to YOLOFileUtils.kt for path prefix stripping are not used in the current loading flow.

## 0.1.28

- **Enhancement**: Smart label positioning for detection results
  - Labels for detected objects are now always visible and never cut off at the edges of the screen
  - Implemented boundary checks in all directions (top, bottom, left, right)
  - By default, labels are placed above the box; if off-screen, they are placed inside the box
  - Implemented as a reusable, high-performance function
  - Consistent behavior on both iOS and Android platforms
- **Bug Fix**: Accurate coordinate handling for all model sizes
  - Fixed bounding box and keypoint placement for all YOLO tasks (detect, segment, pose, OBB) when using models with input sizes other than 640x640

**Targeted tasks:**

- ✅ Object Detection (DETECT)
- ✅ Instance Segmentation (SEGMENT)
- ✅ Pose Estimation (POSE)
- ✅ Oriented Bounding Box (OBB)
- ⚠️ Classification (CLASSIFY) - Not applicable for label placement

**Upgrade note:**

- Labels for all detection results are now always visible and neatly placed
- Coordinate handling is robust for all model sizes and tasks
- Example app is more flexible and user-friendly

## 0.1.27

- **Breaking**: None - fully backward compatible
- **Bug Fix**: Fix iOS segmentation mask alignment issue
  - Masks now correctly align with detected objects in both portrait and landscape modes
  - Removed explicit `contentsGravity` settings that caused mask stretching
  - Simplified mask positioning to match yolo-ios-app reference implementation
- **Enhancement**: Add mask layer frame update during orientation changes
- **Internal**: Remove unnecessary margin calculations for mask positioning

## 0.1.26

- **Breaking**: None - fully backward compatible
- **New Feature**: Add frame capture functionality with detection overlays
  - Capture camera frames with bounding boxes, masks, poses, and other overlays
  - Save captured images to device gallery or share with other apps
  - Support for all YOLO tasks (detect, segment, pose, classify, OBB)
  - New `captureFrame()` method in YOLOViewController returns JPEG image data
- **Enhancement**: iOS capture includes all overlay types (masks, poses, OBB)
- **Enhancement**: Android capture with multiple fallback methods for reliability
- **Documentation**: Added comprehensive frame capture API documentation

## 0.1.25

- **Breaking**: None - fully backward compatible
- **New Feature**: Enable camera preview without valid model path
  - YOLOView now starts with camera-only mode when model is unavailable
  - Graceful error handling instead of crashes on both iOS and Android
- **New Feature**: Add dynamic model switching via `switchModel()` method
  - Switch between different models without restarting camera
  - Enables progressive model loading and A/B testing scenarios
- **Enhancement**: Improved error messages and logging for model loading failures
- **Documentation**: Added comprehensive examples for new features

## 0.1.24

- Fix Android landscape orientation coordinate mapping issue
- Add device orientation detection for proper image rotation
- Implement separate image processors for portrait/landscape modes
- Correct aspect ratio calculations for all YOLO tasks in landscape mode

## 0.1.23

- Add Support for Landscape Mode

## 0.1.22

- Fixed critical memory leaks in iOS YOLOView disposal and model switching
- Added proper dispose implementation for YOLOView on both iOS and Android platforms
- Fixed native rendering issues for detection visualization
- Fixed Android model label loading issues
- Enhanced single image inference result updates
- Improved resource cleanup when switching between models or tasks

## 0.1.21

- Merge example READMEs
- Rename `example/example.dart` to `example/main.dart`

## 0.1.20

- Added `example/example.dart` for usage demonstration.

## 0.1.19

- Added Dart publish dry run to CI
- Renamed incorrect docs/ directory to /doc

## 0.1.18

- Added customizable result streaming with `YOLOStreamingConfig`
  - Enable detailed control based on streaming mode
  - Enable throttling and frame dropping for performance optimization
  - Added optional support for mask and pose data in results
- Added multi-instance YOLO model support
  - Run multiple YOLO models simultaneously
  - Independent configuration for each instance
  - Efficient resource management across instances
- Enhanced Swift backward compatibility
  - Improved support for older iOS versions
  - Better compatibility with legacy Swift code
- Updated documentation
  - Added comprehensive model integration guide
  - Improved API documentation
  - Enhanced troubleshooting section

## 0.1.17

- Improved publish workflow robustness.

## 0.1.16

- Fixed publishing workflows for non-sequential version numbers.

## 0.1.15

- Added `example/main.dart` for usage demonstration.

## 0.1.13

- Updated publishing workflows.

## 0.1.12

- Added `example/main.dart` for usage demonstration.
- Created `shared_main.dart` to eliminate duplication between `example.dart` and `main.dart`.
- Resolved pub.dev warning: “No example found.”
- Improved `pubspec.yaml` to explicitly point to the example file.

## 0.1.9

- Simplified package publishing workflow
- Removed Python-based version check in favor of direct pubspec.yaml version reading
- Improved GitHub Actions workflow reliability
- Fixed tag management and release process

## 0.1.8

- Add optional confidence and IoU thresholds for single image inference
  - Thresholds can be passed to `predict()` method for temporary use
  - Does not affect subsequent predictions or camera inference
  - Useful for fine-tuning detection sensitivity per image

## 0.1.7

- Updated package topics to comply with pub.dev requirements
- Improved package validation and documentation

## 0.1.6

- Fixed CI/CD pipeline issues for pub.dev publishing

## 0.1.5

- Updated package validation and documentation
- Improved error handling and logging
- Added support for multiple model types:
  - Object Detection (YOLOv11)
  - Pose Estimation
  - Image Segmentation
  - Oriented Bounding Box (OBB) Detection
  - Image Classification
- Enhanced camera functionality:
  - Camera flipping between front and back cameras
  - Camera zooming with pinch gestures
  - Improved camera preview quality
- Updated package validation and documentation
- Improved error handling and logging
- Added comprehensive example app showcasing all features
- Enhanced documentation with detailed usage examples

## 0.1.4

- Fixed front camera orientation issue on Android where detection results were displayed upside down.
- Fixed vertical flipping for bounding boxes, segmentation masks, pose keypoints, and OBB (oriented bounding boxes) when using front camera.
- Added proper canvas transformations for segmentation mask rendering with front camera.
- Improved overall detection accuracy and visual alignment for front-facing camera usage.

## 0.1.3

- Added camera switching functionality to toggle between front and back cameras.
- Added `switchCamera()` method to YoloViewController for programmatic camera switching.
- Added `switchCamera()` method to YoloViewState for GlobalKey-based camera switching.
- Updated sample app with camera switching button in the app bar.
- Updated README documentation with examples of camera switching functionality.
- Improved code coverage with additional unit tests.
- Updated codecov badge to show coverage percentage.

## 0.1.2

- Android: Fixed pose estimation keypoints not displaying correctly by properly implementing object pooling in PoseEstimator.kt.
- Android: Improved segmentation to work with all model classes, not just early ones like "person" and "car".
- Android: Enhanced model metadata loading to extract labels from model files with fallback to COCO dataset classes.
- Android: Fixed lifecycle management in YoloView.kt with proper onLifecycleOwnerAvailable implementation.
- Android: Made Box class fields mutable (var instead of val) to properly support object pooling.
- Performance: Various optimizations for faster inference and more reliable detection.

## 0.1.0

- iOS: Implemented direct FPS (Frames Per Second) reporting to Flutter, similar to Android. Native-calculated FPS is now included in the data sent to Dart during real-time inference.
- Android: Fixed an issue where the camera preview would remain black by improving native lifecycle management and camera initialization timing. (Previously part of 0.0.9 prep)
- Android: Added detailed debug logs to `YoloPlatformView` initialization. (Previously part of 0.0.9 prep)
- `lib/yolo_view.dart`: Added debug logs for communication channel creation and improved null checks. (Previously part of 0.0.9 prep)
- `.pubignore`: Updated to optimize the content of the published package. (Previously part of 0.0.9 prep)
- General: Incorporated various improvements from previous development versions (including enhanced model path resolution and logging). (Previously part of 0.0.9 prep)

## 0.0.9

- Android: Fixed an issue where the camera preview would remain black by improving native lifecycle management and camera initialization timing.
- Android: Added detailed debug logs to `YoloPlatformView` initialization for easier troubleshooting.
- `lib/yolo_view.dart`: Added debug logs for communication channel creation and improved null checks.
- `.pubignore`: Updated to optimize the content of the published package.
- General: Incorporated various improvements from previous development versions (including enhanced model path resolution and logging).

## 0.0.7

- Fix Android implementation for inference results not displaying or updating
- Fix "Unresolved reference: setIoUThreshold" error by fixing method name casing
- Add support for both "setIoUThreshold" and "setIouThreshold" method names for robustness
- Enhance error handling and logging for event channel communication
- Improve StreamHandler implementation for more reliable event dispatching
- Add fallback mechanisms for when direct method calls fail
- Fix reflection-based sink access for CustomStreamHandler
- Add test message mechanism to verify event channel connection
- Significantly increase logging for easier troubleshooting
- Update documentation with clear guidance on model placement and path resolution
- Recommend using model name only (without extension) for best cross-platform compatibility

## 0.0.8

- Fix iOS implementation for loading .mlmodel files from Flutter assets
- Significantly improve model path resolution for different path formats
- Add extensive logging to help debug model loading issues
- Fix Flutter asset bundle path issues with nested directories

## 0.0.7

- Fix iOS implementation to properly load models from Flutter assets
- Improve asset path resolution for paths like 'assets/models/yolo11n.mlmodel'
- Fix syntax errors in YoloPlugin.swift

## 0.0.6

- Add iOS implementation for checkModelExists method
- Add iOS implementation for getStoragePaths method
- Fix cross-platform consistency for model path resolution

## 0.0.5

- Update README to match current implementation of YOLO class constructor
- Fix documentation for threshold management in the API reference
- Add optional controller-based approach for managing YoloView settings
- Make onResult callback truly optional
- Improve threshold controls with IoU threshold support
- Update code documentation with detailed examples
- Add support for direct YoloView state access via GlobalKey
- Enhance error handling and debug logging
- Translate Japanese comments to English

## 0.0.4

- Initial release
- Object detection with YOLOv8 models
- Segmentation support
- Image classification support
- Pose estimation support
- Oriented Bounding Box (OBB) detection support
- Android/iOS platform support
- Real-time detection with camera feed
- Customizable confidence threshold
- YoloView Flutter widget implementation

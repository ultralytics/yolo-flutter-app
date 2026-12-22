// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import 'dart:async';

import 'package:flutter/foundation.dart' show defaultTargetPlatform;
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:ultralytics_yolo/core/yolo_model_resolver.dart';
import 'package:ultralytics_yolo/utils/logger.dart';
import 'package:ultralytics_yolo/models/yolo_result.dart';
import 'package:ultralytics_yolo/models/yolo_task.dart';
import 'package:ultralytics_yolo/yolo_streaming_config.dart';
import 'package:ultralytics_yolo/yolo_performance_metrics.dart';
import 'package:ultralytics_yolo/utils/map_converter.dart';
import 'package:ultralytics_yolo/config/channel_config.dart';
import 'package:ultralytics_yolo/widgets/yolo_controller.dart';

/// Enum for camera lens selection.
enum LensFacing {
  back,
  front,

  /// Prefer the shortest-focal-length rear camera on Android, falling back to [back].
  backWide,
}

/// A Flutter widget that displays a real-time camera preview with YOLO object detection.
class YOLOView extends StatefulWidget {
  final String modelPath;
  final YOLOTask? task;
  final YOLOViewController? controller;
  final String cameraResolution;
  final Function(List<YOLOResult>)? onResult;
  final Function(YOLOPerformanceMetrics)? onPerformanceMetrics;

  /// Raw per-frame streaming data. Top-level keys include `detections`, `fps`, `processingTimeMs`,
  /// `timestamp`, `frameNumber`, and `imageWidth`/`imageHeight` — the dimensions of the upright frame
  /// that normalized detection coordinates refer to, for custom overlay transforms.
  final Function(Map<String, dynamic>)? onStreamingData;
  final Function(double zoomLevel)? onZoomChanged;

  /// Called when a model load or in-place switch fails. After a failed switch the previously loaded model keeps running.
  /// Carries the `modelPath`/`task` of the request that failed so the host can ignore stale failures and only react to
  /// the request that matches its current selection.
  final void Function(Object error, String modelPath, YOLOTask? task)?
  onModelError;

  /// Called after a model is successfully loaded (initial load) or switched in place (native `setModel` succeeded).
  /// Carries the loaded `modelPath`/`task` so the host can record exactly which model is running rather than reading
  /// its (possibly already-changed) optimistic selection.
  final void Function(String modelPath, YOLOTask? task)? onModelLoad;
  final YOLOStreamingConfig? streamingConfig;
  final double confidenceThreshold;
  final double iouThreshold;
  final bool useGpu;
  final LensFacing lensFacing;

  const YOLOView({
    super.key,
    required this.modelPath,
    this.task,
    this.controller,
    this.cameraResolution = '720p',
    this.onResult,
    this.onPerformanceMetrics,
    this.onStreamingData,
    this.onZoomChanged,
    this.onModelError,
    this.onModelLoad,
    this.streamingConfig,
    this.confidenceThreshold = 0.25,
    this.iouThreshold = defaultIouThreshold,
    this.useGpu = true,
    this.lensFacing = LensFacing.back,
  });

  @override
  State<YOLOView> createState() => _YOLOViewState();
}

class _YOLOViewState extends State<YOLOView> {
  late YOLOViewController _effectiveController;
  bool _ownsController = false;
  late MethodChannel _methodChannel;
  late EventChannel _resultEventChannel;
  StreamSubscription<dynamic>? _resultSubscription;
  bool _cameraReady = false;
  Object? _resolutionError;
  int _resolutionRequestId = 0;

  // Serializes every native model load, the first included, starting once the platform view exists. Each setModel
  // completes asynchronously on the native side, so two overlapping calls could finish out of order and leave native
  // state behind the latest selection. Chaining them — and skipping any request superseded before its turn — keeps the
  // most recently requested model as the last one actually applied.
  final Completer<void> _platformViewCreated = Completer<void>();
  late Future<void> _nativeSwitchChain = _platformViewCreated.future;

  // The model the native side was last asked to load (or settled on after a failed switch reverted it). Used to decide
  // whether a native switch is actually needed and to dedupe redundant reloads.
  YOLOResolvedModel? _nativeSwitchTarget;

  final String _viewId = UniqueKey().toString();
  int? _platformViewId;

  @override
  void initState() {
    super.initState();
    _setupController();
    _setupChannels();
    _resolveModel();
  }

  void _setupController() {
    if (widget.controller != null) {
      _effectiveController = widget.controller!;
      _ownsController = false;
    } else {
      _effectiveController = YOLOViewController();
      _ownsController = true;
    }
  }

  void _setupChannels() {
    _methodChannel = ChannelConfig.createControlChannel(_viewId);
    _resultEventChannel = ChannelConfig.createDetectionResultsChannel(_viewId);
  }

  void _subscribeToResults() {
    // Subscribe unconditionally — the controller's zoom/lens/focus streams ride the same event channel as detection
    // results, so consumers that only listen via the controller still need an active subscription.
    _resultSubscription = _resultEventChannel.receiveBroadcastStream().listen(
      _handleEvent,
      onError: (error, stackTrace) {
        logInfo('YOLOView: Stream error: $error');
        _resubscribeAfterDelay();
      },
      onDone: () {
        logInfo('YOLOView: Stream closed');
        _resultSubscription = null;
      },
    );
  }

  void _resubscribeAfterDelay() {
    Timer(const Duration(seconds: 2), () {
      if (mounted && _resultSubscription == null) {
        _subscribeToResults();
      }
    });
  }

  void _handleEvent(dynamic event) {
    if (event is! Map) return;

    // Typed native events (`zoom`, `lens`, `focus`) coexist with detection payloads on the same channel; dispatch them
    // to the controller's streams before falling through to detection/performance handling.
    if (event['type'] is String) {
      _effectiveController.onNativeEvent(event);
      return;
    }

    if (widget.onStreamingData != null) {
      try {
        final streamData = MapConverter.convertToTypedMap(event);
        widget.onStreamingData!(streamData);
      } catch (e) {
        logInfo('YOLOView: Error processing streaming data: $e');
      }
    } else {
      _handleDetectionResults(event);
      _handlePerformanceMetrics(event);
    }
  }

  void _handleDetectionResults(Map<dynamic, dynamic> event) {
    if (widget.onResult == null || !event.containsKey('detections')) return;

    try {
      widget.onResult!(_parseDetectionResults(event));
    } catch (e) {
      logInfo('YOLOView: Error parsing detection results: $e');
    }
  }

  void _handlePerformanceMetrics(Map<dynamic, dynamic> event) {
    if (widget.onPerformanceMetrics == null) return;

    try {
      final metrics = YOLOPerformanceMetrics.fromMap(
        MapConverter.convertToTypedMap(event),
      );
      widget.onPerformanceMetrics!(metrics);
    } catch (e) {
      logInfo('YOLOView: Error parsing performance metrics: $e');
    }
  }

  List<YOLOResult> _parseDetectionResults(Map<dynamic, dynamic> event) {
    final detectionsData = event['detections'] as List<dynamic>? ?? const [];
    final results = <YOLOResult>[];
    for (final detection in detectionsData) {
      if (detection is! Map) continue;
      if (detection['classIndex'] == null ||
          detection['className'] == null ||
          detection['confidence'] == null ||
          detection['boundingBox'] == null ||
          detection['normalizedBox'] == null) {
        continue;
      }
      try {
        results.add(YOLOResult.fromMap(detection));
      } catch (e) {
        logInfo('YOLOView: Error parsing detection: $e');
      }
    }
    return results;
  }

  Future<void> _resolveModel() async {
    final requestId = ++_resolutionRequestId;
    final modelPath = widget.modelPath;
    final task = widget.task;
    if (mounted) {
      setState(() {
        _resolutionError = null;
      });
    }

    try {
      final resolvedModel = await YOLOModelResolver.resolve(
        modelPath: modelPath,
        task: task,
      );
      if (!mounted || requestId != _resolutionRequestId) return;

      if (!_cameraReady) setState(() => _cameraReady = true);

      // The decision to hit the native side compares against `_nativeSwitchTarget` (what native was last asked /
      // settled on) inside the serialized chain, so overlapping requests apply strictly in order (e.g. switch to `s`
      // in flight, user taps back to `n`). A request superseded before its turn skips the native call so the latest
      // selection always wins.
      final pending = _nativeSwitchChain.then((_) async {
        if (!mounted || requestId != _resolutionRequestId) return;
        final alreadyTargeting =
            _nativeSwitchTarget?.modelPath == resolvedModel.modelPath &&
            _nativeSwitchTarget?.task == resolvedModel.task;
        if (!alreadyTargeting) {
          // On failure the native side keeps the previously loaded model (verified on both platforms), so restore the
          // intent and rethrow — the catch keeps the live camera.
          final previousTarget = _nativeSwitchTarget;
          _nativeSwitchTarget = resolvedModel;
          try {
            await _effectiveController.switchModel(
              resolvedModel.modelPath,
              resolvedModel.task,
            );
          } catch (_) {
            _nativeSwitchTarget = previousTarget;
            rethrow;
          }
        }
        if (!mounted || requestId != _resolutionRequestId) return;
        widget.onModelLoad?.call(modelPath, task);
      });
      // Keep the chain alive past a failed/superseded switch so later requests still run after this one.
      _nativeSwitchChain = pending.catchError((_) {});
      await pending; // surface this request's own native failure to the catch below
    } catch (error) {
      if (!mounted || requestId != _resolutionRequestId) return;
      if (_platformViewId != null) {
        // A native load or in-place switch failed (e.g. the requested model isn't published at the release tag yet, or
        // the device went offline mid-download) but any previously loaded model is still running natively. Keep the
        // live camera and report the failure out-of-band instead of tearing the view down into a full-screen error.
        FlutterError.reportError(
          FlutterErrorDetails(
            exception: error,
            library: 'ultralytics_yolo',
            context: ErrorDescription('loading model $modelPath'),
          ),
        );
        widget.onModelError?.call(error, modelPath, task);
      } else {
        logInfo('YOLOView: Failed to load model $modelPath: $error');
        setState(() {
          _resolutionError = error;
          _cameraReady = false;
        });
        widget.onModelError?.call(error, modelPath, task);
      }
    }
  }

  @override
  void didUpdateWidget(YOLOView oldWidget) {
    super.didUpdateWidget(oldWidget);

    // Handle controller changes
    if (oldWidget.controller != widget.controller) {
      final previousController = _effectiveController;
      final previouslyOwned = _ownsController;
      _setupController();
      if (previouslyOwned && previousController != _effectiveController) {
        previousController.dispose();
      }
      if (_platformViewId != null) {
        _effectiveController.init(_methodChannel, _platformViewId!);
      }
    }

    // Handle callback changes
    final callbacksChanged =
        (oldWidget.onResult == null) != (widget.onResult == null) ||
        (oldWidget.onPerformanceMetrics == null) !=
            (widget.onPerformanceMetrics == null) ||
        (oldWidget.onStreamingData == null) != (widget.onStreamingData == null);

    if (callbacksChanged) {
      _resultSubscription?.cancel();
      _resultSubscription = null;
      _subscribeToResults();
    }

    // Handle model or task changes
    if (oldWidget.modelPath != widget.modelPath ||
        oldWidget.task != widget.task) {
      _resolveModel();
    }
  }

  @override
  void dispose() {
    _effectiveController.stop();
    _resultSubscription?.cancel();
    _methodChannel.setMethodCallHandler(null);
    if (_ownsController) {
      _effectiveController.dispose();
    }

    if (_platformViewId != null) {
      ChannelConfig.createSingleImageChannel()
          .invokeMethod('disposeInstance', {'instanceId': _viewId})
          .catchError((e) => logInfo('YOLOView: Error disposing model: $e'));
    }

    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (defaultTargetPlatform != TargetPlatform.android &&
        defaultTargetPlatform != TargetPlatform.iOS) {
      return const Center(child: Text('Platform not supported for YOLOView'));
    }
    if (_resolutionError != null) {
      // Show a neutral message on the same dark veil as the loading state — never surface the raw exception to users.
      return const ColoredBox(
        color: Colors.black,
        child: Center(
          child: Padding(
            padding: EdgeInsets.all(24),
            child: Text(
              'Unable to load the model. Please try again.',
              textAlign: TextAlign.center,
              style: TextStyle(color: Colors.white70),
            ),
          ),
        ),
      );
    }
    if (!_cameraReady) {
      // Match the in-app model-loading veil so the first load and subsequent switches look consistent.
      return const ColoredBox(
        color: Colors.black,
        child: Center(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              SizedBox(
                width: 36,
                height: 36,
                child: CircularProgressIndicator(
                  strokeWidth: 2.5,
                  valueColor: AlwaysStoppedAnimation<Color>(Colors.white),
                ),
              ),
              SizedBox(height: 14),
              Text(
                'Loading model…',
                style: TextStyle(
                  color: Colors.white,
                  fontSize: 15,
                  fontWeight: FontWeight.w500,
                ),
              ),
            ],
          ),
        ),
      );
    }

    return _buildCameraView();
  }

  Widget _buildCameraView() {
    const viewType = 'com.ultralytics.yolo/YOLOPlatformView';
    final creationParams = _buildCreationParams();

    if (defaultTargetPlatform == TargetPlatform.android) {
      return AndroidView(
        viewType: viewType,
        layoutDirection: TextDirection.ltr,
        creationParams: creationParams,
        creationParamsCodec: const StandardMessageCodec(),
        onPlatformViewCreated: _onPlatformViewCreated,
      );
    } else if (defaultTargetPlatform == TargetPlatform.iOS) {
      return UiKitView(
        viewType: viewType,
        layoutDirection: TextDirection.ltr,
        creationParams: creationParams,
        creationParamsCodec: const StandardMessageCodec(),
        onPlatformViewCreated: _onPlatformViewCreated,
      );
    } else {
      return const Center(child: Text('Platform not supported for YOLOView'));
    }
  }

  Map<String, dynamic> _buildCreationParams() {
    final creationParams = <String, dynamic>{
      'confidenceThreshold': widget.confidenceThreshold,
      'iouThreshold': widget.iouThreshold,
      'numItemsThreshold': _effectiveController.numItemsThreshold,
      'viewId': _viewId,
      'useGpu': widget.useGpu,
      'lensFacing': widget.lensFacing.name,
    };

    if (widget.streamingConfig != null) {
      final streamConfig = <String, dynamic>{
        'includeDetections': widget.streamingConfig!.includeDetections,
        'includeClassifications':
            widget.streamingConfig!.includeClassifications,
        'includeProcessingTimeMs':
            widget.streamingConfig!.includeProcessingTimeMs,
        'includeFps': widget.streamingConfig!.includeFps,
        'includeMasks': widget.streamingConfig!.includeMasks,
        'includePoses': widget.streamingConfig!.includePoses,
        'includeOBB': widget.streamingConfig!.includeOBB,
        'includeOriginalImage': widget.streamingConfig!.includeOriginalImage,
      };

      if (widget.streamingConfig!.maxFPS != null) {
        streamConfig['maxFPS'] = widget.streamingConfig!.maxFPS;
      }
      if (widget.streamingConfig!.throttleInterval != null) {
        streamConfig['throttleIntervalMs'] =
            widget.streamingConfig!.throttleInterval!.inMilliseconds;
      }
      if (widget.streamingConfig!.inferenceFrequency != null) {
        streamConfig['inferenceFrequency'] =
            widget.streamingConfig!.inferenceFrequency;
      }
      if (widget.streamingConfig!.skipFrames != null) {
        streamConfig['skipFrames'] = widget.streamingConfig!.skipFrames;
      }
      final analysisResolution = widget.streamingConfig!.analysisResolution;
      if (analysisResolution != null) {
        streamConfig['analysisWidth'] = analysisResolution.width.round();
        streamConfig['analysisHeight'] = analysisResolution.height.round();
      }

      creationParams['streamingConfig'] = streamConfig;
    }

    return creationParams;
  }

  void _onPlatformViewCreated(int id) {
    _platformViewId = id;
    _effectiveController.init(_methodChannel, id);
    _methodChannel.setMethodCallHandler(_handleMethodCall);

    if (widget.streamingConfig != null) {
      _effectiveController.setStreamingConfig(widget.streamingConfig!);
    }

    _subscribeToResults();
    _platformViewCreated.complete();
  }

  Future<dynamic> _handleMethodCall(MethodCall call) async {
    switch (call.method) {
      case 'recreateEventChannel':
        _resultSubscription?.cancel();
        _resultSubscription = null;
        Timer(const Duration(milliseconds: 100), () {
          if (mounted) _subscribeToResults();
        });
        return null;
      case 'onZoomChanged':
        final zoomLevel = call.arguments as double?;
        if (zoomLevel != null && widget.onZoomChanged != null) {
          widget.onZoomChanged!(zoomLevel);
        }
        return null;
      default:
        return null;
    }
  }
}

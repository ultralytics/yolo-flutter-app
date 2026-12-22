// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:ultralytics_yolo/yolo_view.dart';
import 'package:ultralytics_yolo/widgets/yolo_controller.dart';
import 'package:ultralytics_yolo/models/yolo_task.dart';
import 'package:ultralytics_yolo/models/yolo_result.dart';
import 'package:ultralytics_yolo/yolo_performance_metrics.dart';
import 'package:ultralytics_yolo/yolo_streaming_config.dart';
import 'package:flutter/foundation.dart';

import 'utils/test_helpers.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('YOLOViewController', () {
    late YOLOViewController controller;
    late MethodChannel mockChannel;
    late List<MethodCall> log;

    setUp(() {
      controller = YOLOViewController();
      final setup = YOLOTestHelpers.createYOLOTestSetup();
      mockChannel = setup.$1;
      log = setup.$2;
    });

    tearDown(() {
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(mockChannel, null);
      log.clear();
    });

    test('default values and threshold clamping', () {
      expect(controller.confidenceThreshold, 0.25);
      expect(controller.iouThreshold, 0.5);
      expect(controller.numItemsThreshold, 30);

      // Test clamping
      controller.setConfidenceThreshold(1.5);
      expect(controller.confidenceThreshold, 1.0);
      controller.setConfidenceThreshold(-0.2);
      expect(controller.confidenceThreshold, 0.0);

      controller.setIoUThreshold(2.0);
      expect(controller.iouThreshold, 1.0);
      controller.setIoUThreshold(-1.0);
      expect(controller.iouThreshold, 0.0);

      controller.setNumItemsThreshold(150);
      expect(controller.numItemsThreshold, 100);
      controller.setNumItemsThreshold(0);
      expect(controller.numItemsThreshold, 1);
    });

    test('setThresholds updates values correctly', () async {
      await controller.setThresholds(
        confidenceThreshold: 0.9,
        iouThreshold: 0.6,
        numItemsThreshold: 25,
      );

      expect(controller.confidenceThreshold, 0.9);
      expect(controller.iouThreshold, 0.6);
      expect(controller.numItemsThreshold, 25);

      // Test partial updates
      await controller.setThresholds(confidenceThreshold: 0.7);
      expect(controller.confidenceThreshold, 0.7);
      expect(controller.iouThreshold, 0.6); // unchanged
      expect(controller.numItemsThreshold, 25); // unchanged
    });

    test('platform methods work with initialized channel', () async {
      controller.init(mockChannel, 1);

      // Test threshold methods
      YOLOTestHelpers.validateThresholdBehavior(controller, log, mockChannel);

      // Test camera controls
      await controller.switchCamera();
      YOLOTestHelpers.assertMethodCalled(log, 'switchCamera');

      await controller.zoomIn();
      YOLOTestHelpers.assertMethodCalled(log, 'zoomIn');

      await controller.zoomOut();
      YOLOTestHelpers.assertMethodCalled(log, 'zoomOut');

      await controller.setZoomLevel(2.0);
      YOLOTestHelpers.assertMethodCalled(
        log,
        'setZoomLevel',
        arguments: {'zoomLevel': 2.0},
      );

      // Test capture frame
      final result = await controller.captureFrame();
      expect(result, isA<Uint8List>());
      YOLOTestHelpers.assertMethodCalled(log, 'captureFrame');
    });

    test('methods handle uninitialized channel gracefully', () async {
      final uninitializedController = YOLOViewController();
      expect(
        () => uninitializedController.setConfidenceThreshold(0.8),
        returnsNormally,
      );
      expect(() => uninitializedController.switchCamera(), returnsNormally);
    });
  });

  group('YOLOView Widget', () {
    testWidgets('creates with various configurations', (
      WidgetTester tester,
    ) async {
      // Test minimal parameters
      await tester.pumpWidget(
        const MaterialApp(
          home: YOLOView(modelPath: 'test_model.tflite', task: YOLOTask.detect),
        ),
      );
      expect(find.byType(YOLOView), findsOneWidget);

      // Test with custom controller
      final controller = YOLOViewController();
      await tester.pumpWidget(
        MaterialApp(
          home: YOLOView(
            modelPath: 'test_model.tflite',
            task: YOLOTask.detect,
            controller: controller,
          ),
        ),
      );
      expect(find.byType(YOLOView), findsOneWidget);

      // Test with all optional parameters
      await tester.pumpWidget(
        MaterialApp(
          home: YOLOView(
            modelPath: 'custom_model.tflite',
            task: YOLOTask.segment,
            cameraResolution: '1080p',
            onResult: (results) {},
            onPerformanceMetrics: (metrics) {},
          ),
        ),
      );
      expect(find.byType(YOLOView), findsOneWidget);
    });

    test('supports different task types and model paths', () {
      expect(YOLOTask.values.length, greaterThan(0));
      expect(YOLOTask.values.contains(YOLOTask.detect), true);
      expect(YOLOTask.values.contains(YOLOTask.segment), true);

      const widget1 = YOLOView(
        modelPath: 'test_model.tflite',
        task: YOLOTask.detect,
      );
      const widget2 = YOLOView(
        modelPath: 'test_model.tflite',
        task: YOLOTask.segment,
      );

      expect(widget1.task, YOLOTask.detect);
      expect(widget2.task, YOLOTask.segment);
      expect(widget1.modelPath, isA<String>());
      expect(widget1.modelPath.isNotEmpty, true);
    });

    testWidgets('handles callbacks correctly', (WidgetTester tester) async {
      final mockChannel = YOLOTestHelpers.setupMockChannel();
      final List<YOLOResult> capturedResults = [];
      YOLOPerformanceMetrics? capturedMetrics;

      await tester.pumpWidget(
        MaterialApp(
          home: YOLOView(
            modelPath: 'assets/yolo.tflite',
            task: YOLOTask.detect,
            controller: YOLOViewController()..init(mockChannel, 1),
            onResult: (results) {
              capturedResults.addAll(results);
            },
            onPerformanceMetrics: (metrics) {
              capturedMetrics = metrics;
            },
          ),
        ),
      );

      // Test that callbacks can be set without errors
      expect(find.byType(YOLOView), findsOneWidget);
      expect(capturedResults, isEmpty);
      expect(capturedMetrics, isNull);
    });

    testWidgets('handles widget updates correctly', (
      WidgetTester tester,
    ) async {
      final mockChannel = YOLOTestHelpers.setupMockChannel(
        customResponses: {'setModel': (_) => Future.value(null)},
      );
      final controller = YOLOViewController()..init(mockChannel, 1);

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: YOLOView(
              modelPath: 'assets/yolo_old.tflite',
              task: YOLOTask.detect,
              controller: controller,
            ),
          ),
        ),
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: YOLOView(
              modelPath: 'assets/yolo_new.tflite',
              task: YOLOTask.detect,
              controller: controller,
            ),
          ),
        ),
      );

      expect(find.byType(YOLOView), findsOneWidget);
    });

    testWidgets('handles disposal correctly', (WidgetTester tester) async {
      final mockChannel = YOLOTestHelpers.setupMockChannel(
        customResponses: {
          'stop': (_) => Future.value(null),
          'disposeInstance': (_) => Future.value(null),
        },
      );
      final controller = YOLOViewController()..init(mockChannel, 1);

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: YOLOView(
              modelPath: 'assets/yolo.tflite',
              task: YOLOTask.detect,
              controller: controller,
            ),
          ),
        ),
      );

      await tester.pumpAndSettle();
      await tester.pumpWidget(Container()); // Dispose the widget

      expect(find.byType(YOLOView), findsNothing);
    });

    testWidgets('fallback UI shown on unsupported platform', (
      WidgetTester tester,
    ) async {
      debugDefaultTargetPlatformOverride = TargetPlatform.fuchsia;

      await tester.pumpWidget(
        const MaterialApp(
          home: YOLOView(modelPath: 'model.tflite', task: YOLOTask.detect),
        ),
      );

      expect(find.text('Platform not supported for YOLOView'), findsOneWidget);

      debugDefaultTargetPlatformOverride = null;
    });

    testWidgets('handles streaming data correctly', (
      WidgetTester tester,
    ) async {
      final mockChannel = YOLOTestHelpers.setupMockChannel();
      final List<Map<String, dynamic>> capturedStreamData = [];

      await tester.pumpWidget(
        MaterialApp(
          home: YOLOView(
            modelPath: 'assets/yolo.tflite',
            task: YOLOTask.detect,
            controller: YOLOViewController()..init(mockChannel, 1),
            onStreamingData: (data) {
              capturedStreamData.add(data);
            },
          ),
        ),
      );

      expect(find.byType(YOLOView), findsOneWidget);
      expect(capturedStreamData, isEmpty);
    });

    testWidgets(
      'drives platform view, event stream, and controller callbacks',
      (WidgetTester tester) async {
        debugDefaultTargetPlatformOverride = TargetPlatform.android;
        addTearDown(() => debugDefaultTargetPlatformOverride = null);

        final singleImageChannel = YOLOTestHelpers.setupMockChannel();
        addTearDown(() {
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
              .setMockMethodCallHandler(singleImageChannel, null);
        });

        final results = <YOLOResult>[];
        final metrics = <YOLOPerformanceMetrics>[];
        final streamingData = <Map<String, dynamic>>[];
        final zoomLevels = <double>[];
        final loadedModels = <String>[];
        final controlCalls = <MethodCall>[];
        MockStreamHandlerEventSink? events;

        await tester.pumpWidget(
          MaterialApp(
            home: YOLOView(
              modelPath: 'camera_model.tflite',
              task: YOLOTask.detect,
              confidenceThreshold: 0.4,
              iouThreshold: 0.6,
              useGpu: false,
              lensFacing: LensFacing.front,
              streamingConfig: const YOLOStreamingConfig(
                includeDetections: true,
                includeClassifications: true,
                includeProcessingTimeMs: true,
                includeFps: true,
                includeMasks: true,
                includePoses: true,
                includeOBB: true,
                includeOriginalImage: true,
                maxFPS: 15,
                throttleInterval: Duration(milliseconds: 120),
                inferenceFrequency: 3,
                skipFrames: 2,
                analysisResolution: Size(1280, 960),
              ),
              onResult: results.addAll,
              onPerformanceMetrics: metrics.add,
              onZoomChanged: zoomLevels.add,
              onModelLoad: (modelPath, _) => loadedModels.add(modelPath),
            ),
          ),
        );
        await tester.pump();

        final androidView = tester.widget<AndroidView>(
          find.byType(AndroidView),
        );
        final creationParams =
            androidView.creationParams! as Map<dynamic, dynamic>;
        expect(creationParams['confidenceThreshold'], 0.4);
        expect(creationParams['iouThreshold'], 0.6);
        expect(creationParams['useGpu'], isFalse);
        expect(creationParams['lensFacing'], 'front');
        expect(creationParams['streamingConfig'], {
          'includeDetections': true,
          'includeClassifications': true,
          'includeProcessingTimeMs': true,
          'includeFps': true,
          'includeMasks': true,
          'includePoses': true,
          'includeOBB': true,
          'includeOriginalImage': true,
          'maxFPS': 15,
          'throttleIntervalMs': 120,
          'inferenceFrequency': 3,
          'skipFrames': 2,
          'analysisWidth': 1280,
          'analysisHeight': 960,
        });
        expect(loadedModels, isEmpty);

        final viewId = creationParams['viewId'] as String;
        final controlChannel = MethodChannel(
          'com.ultralytics.yolo/controlChannel_$viewId',
        );
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(controlChannel, (call) async {
              controlCalls.add(call);
              return true;
            });
        addTearDown(() {
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
              .setMockMethodCallHandler(controlChannel, null);
        });

        final eventChannel = EventChannel(
          'com.ultralytics.yolo/detectionResults_$viewId',
        );
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockStreamHandler(
              eventChannel,
              MockStreamHandler.inline(
                onListen: (_, eventSink) {
                  events = eventSink;
                },
              ),
            );
        addTearDown(() {
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
              .setMockStreamHandler(eventChannel, null);
        });

        androidView.onPlatformViewCreated?.call(7);
        await tester.pump();

        expect(
          controlCalls.map((call) => call.method),
          contains('setStreamingConfig'),
        );
        expect(
          controlCalls
              .singleWhere((call) => call.method == 'setModel')
              .arguments,
          {'modelPath': 'camera_model.tflite', 'task': 'detect'},
        );
        expect(loadedModels, ['camera_model.tflite']);

        events!.success({'type': 'zoom', 'value': 1.8});
        await tester.pump();
        expect(zoomLevels, isEmpty);

        await tester.binding.defaultBinaryMessenger.handlePlatformMessage(
          controlChannel.name,
          const StandardMethodCodec().encodeMethodCall(
            const MethodCall('onZoomChanged', 2.5),
          ),
          (_) {},
        );
        expect(zoomLevels, [2.5]);

        events!.success({
          'detections': [
            {
              'classIndex': 0,
              'className': 'person',
              'confidence': 0.9,
              'boundingBox': {
                'left': 10.0,
                'top': 20.0,
                'right': 30.0,
                'bottom': 40.0,
              },
              'normalizedBox': {
                'left': 0.1,
                'top': 0.2,
                'right': 0.3,
                'bottom': 0.4,
              },
            },
          ],
          'fps': 30.0,
          'processingTimeMs': 12.0,
          'preMs': 3.0,
          'inferenceMs': 7.0,
          'postMs': 2.0,
        });
        await tester.pump();

        expect(results.single.className, 'person');
        expect(metrics.single.fps, 30.0);
        expect(metrics.single.inferenceMs, 7.0);
        expect(streamingData, isEmpty);

        await tester.pumpWidget(
          MaterialApp(
            home: YOLOView(
              key: UniqueKey(),
              modelPath: 'camera_model.tflite',
              task: YOLOTask.detect,
              onStreamingData: streamingData.add,
            ),
          ),
        );
        await tester.pump();

        final streamingView = tester.widget<AndroidView>(
          find.byType(AndroidView),
        );
        final streamingParams =
            streamingView.creationParams! as Map<dynamic, dynamic>;
        final streamingViewId = streamingParams['viewId'] as String;
        MockStreamHandlerEventSink? streamingEvents;
        final streamingEventChannel = EventChannel(
          'com.ultralytics.yolo/detectionResults_$streamingViewId',
        );
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockStreamHandler(
              streamingEventChannel,
              MockStreamHandler.inline(
                onListen: (_, eventSink) {
                  streamingEvents = eventSink;
                },
              ),
            );
        addTearDown(() {
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
              .setMockStreamHandler(streamingEventChannel, null);
        });
        streamingView.onPlatformViewCreated?.call(8);
        await tester.pump();

        streamingEvents!.success({'fps': 60.0, 'frameId': 42});
        await tester.pump();
        expect(streamingData.single, {'fps': 60.0, 'frameId': 42});
        debugDefaultTargetPlatformOverride = null;
      },
    );

    testWidgets(
      'switches models in place, skips malformed events, and resubscribes',
      (WidgetTester tester) async {
        debugDefaultTargetPlatformOverride = TargetPlatform.android;
        addTearDown(() => debugDefaultTargetPlatformOverride = null);
        final messenger =
            TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
        final singleImageChannel = YOLOTestHelpers.setupMockChannel();
        addTearDown(
          () => messenger.setMockMethodCallHandler(singleImageChannel, null),
        );

        final results = <YOLOResult>[];
        final metrics = <YOLOPerformanceMetrics>[];
        final loaded = <String>[];
        final failed = <String>[];
        Widget view(String modelPath) => MaterialApp(
          home: YOLOView(
            modelPath: modelPath,
            task: YOLOTask.detect,
            onResult: results.addAll,
            onPerformanceMetrics: metrics.add,
            onModelLoad: (path, _) => loaded.add(path),
            onModelError: (_, path, _) => failed.add(path),
          ),
        );

        // A model replaced before the platform view exists never reaches native; only the latest selection loads.
        await tester.pumpWidget(view('stale.tflite'));
        await tester.pump();
        await tester.pumpWidget(view('first.tflite'));
        await tester.pump();
        final androidView = tester.widget<AndroidView>(
          find.byType(AndroidView),
        );
        final viewId =
            (androidView.creationParams! as Map<dynamic, dynamic>)['viewId']
                as String;
        final controlChannel = MethodChannel(
          'com.ultralytics.yolo/controlChannel_$viewId',
        );
        final switched = <String>[];
        messenger.setMockMethodCallHandler(controlChannel, (call) async {
          if (call.method == 'setModel') {
            final path = call.arguments['modelPath'] as String;
            switched.add(path);
            if (path == 'broken.tflite') {
              throw PlatformException(code: 'MODEL_LOAD_FAILED');
            }
          }
          return true;
        });
        addTearDown(
          () => messenger.setMockMethodCallHandler(controlChannel, null),
        );
        final eventChannel = EventChannel(
          'com.ultralytics.yolo/detectionResults_$viewId',
        );
        final sinks = <MockStreamHandlerEventSink>[];
        messenger.setMockStreamHandler(
          eventChannel,
          MockStreamHandler.inline(onListen: (_, sink) => sinks.add(sink)),
        );
        addTearDown(() => messenger.setMockStreamHandler(eventChannel, null));
        androidView.onPlatformViewCreated?.call(9);
        await tester.pump();
        expect(sinks, hasLength(1));
        expect(switched, ['first.tflite']);
        expect(loaded, ['first.tflite']);

        // Malformed payloads are dropped; valid detections in the same frame still arrive.
        const box = {'left': 1.0, 'top': 2.0, 'right': 3.0, 'bottom': 4.0};
        sinks.last.success({'detections': 'not a list', 'fps': 'fast'});
        sinks.last.success({
          'detections': [
            'not a map',
            {'classIndex': 0},
            {
              'classIndex': 0,
              'className': 'cat',
              'confidence': 0.5,
              'boundingBox': 'not a box',
              'normalizedBox': box,
            },
            {
              'classIndex': 1,
              'className': 'dog',
              'confidence': 0.8,
              'boundingBox': box,
              'normalizedBox': box,
            },
          ],
        });
        await tester.pump();
        expect(results.map((r) => r.className), ['dog']);
        expect(metrics, hasLength(1));

        // Native asks for a fresh event channel, and a stream error doesn't stop later results.
        await messenger.handlePlatformMessage(
          controlChannel.name,
          const StandardMethodCodec().encodeMethodCall(
            const MethodCall('recreateEventChannel'),
          ),
          (_) {},
        );
        await tester.pump(const Duration(milliseconds: 100));
        expect(sinks, hasLength(2));
        sinks.last.error(code: 'STREAM_ERROR');
        await tester.pump(const Duration(seconds: 2));
        sinks.last.success({
          'detections': [
            {
              'classIndex': 2,
              'className': 'bird',
              'confidence': 0.7,
              'boundingBox': box,
              'normalizedBox': box,
            },
          ],
        });
        await tester.pump();
        expect(sinks, hasLength(2));
        expect(results.last.className, 'bird');

        // In-place switches: success, a native failure that keeps the camera, then back to the running model.
        await tester.pumpWidget(view('second.tflite'));
        await tester.pump();
        expect(switched, ['first.tflite', 'second.tflite']);
        expect(loaded.last, 'second.tflite');

        await tester.pumpWidget(view('broken.tflite'));
        await tester.pump();
        expect(tester.takeException(), isA<PlatformException>());
        expect(failed, ['broken.tflite']);
        expect(find.byType(AndroidView), findsOneWidget);

        await tester.pumpWidget(view('second.tflite'));
        await tester.pump();
        expect(switched, ['first.tflite', 'second.tflite', 'broken.tflite']);
        expect(loaded.last, 'second.tflite');
        debugDefaultTargetPlatformOverride = null;
      },
    );

    testWidgets('handles different camera resolutions', (
      WidgetTester tester,
    ) async {
      const resolutions = ['720p', '1080p', '4K'];

      for (final resolution in resolutions) {
        await tester.pumpWidget(
          MaterialApp(
            home: YOLOView(
              modelPath: 'test_model.tflite',
              task: YOLOTask.detect,
              cameraResolution: resolution,
            ),
          ),
        );

        expect(find.byType(YOLOView), findsOneWidget);
      }
    });

    group('lensFacing parameter', () {
      test('YOLOView defaults to LensFacing.back', () {
        const widget = YOLOView(
          modelPath: 'test_model.tflite',
          task: YOLOTask.detect,
        );
        expect(widget.lensFacing, LensFacing.back);
      });

      test('YOLOView accepts LensFacing.back explicitly', () {
        const widget = YOLOView(
          modelPath: 'test_model.tflite',
          task: YOLOTask.detect,
          lensFacing: LensFacing.back,
        );
        expect(widget.lensFacing, LensFacing.back);
      });

      test('YOLOView accepts LensFacing.front', () {
        const widget = YOLOView(
          modelPath: 'test_model.tflite',
          task: YOLOTask.detect,
          lensFacing: LensFacing.front,
        );
        expect(widget.lensFacing, LensFacing.front);
      });

      test('YOLOView accepts LensFacing.backWide', () {
        const widget = YOLOView(
          modelPath: 'test_model.tflite',
          task: YOLOTask.detect,
          lensFacing: LensFacing.backWide,
        );
        expect(widget.lensFacing, LensFacing.backWide);
      });

      testWidgets('creates widget with front camera', (
        WidgetTester tester,
      ) async {
        await tester.pumpWidget(
          const MaterialApp(
            home: YOLOView(
              modelPath: 'test_model.tflite',
              task: YOLOTask.detect,
              lensFacing: LensFacing.front,
            ),
          ),
        );

        expect(find.byType(YOLOView), findsOneWidget);
        final yoloView = tester.widget<YOLOView>(find.byType(YOLOView));
        expect(yoloView.lensFacing, LensFacing.front);
      });

      testWidgets('creates widget with back camera', (
        WidgetTester tester,
      ) async {
        await tester.pumpWidget(
          const MaterialApp(
            home: YOLOView(
              modelPath: 'test_model.tflite',
              task: YOLOTask.detect,
              lensFacing: LensFacing.back,
            ),
          ),
        );

        expect(find.byType(YOLOView), findsOneWidget);
        final yoloView = tester.widget<YOLOView>(find.byType(YOLOView));
        expect(yoloView.lensFacing, LensFacing.back);
      });

      testWidgets('creates widget with wide back camera preference', (
        WidgetTester tester,
      ) async {
        await tester.pumpWidget(
          const MaterialApp(
            home: YOLOView(
              modelPath: 'test_model.tflite',
              task: YOLOTask.detect,
              lensFacing: LensFacing.backWide,
            ),
          ),
        );

        expect(find.byType(YOLOView), findsOneWidget);
        final yoloView = tester.widget<YOLOView>(find.byType(YOLOView));
        expect(yoloView.lensFacing, LensFacing.backWide);
      });

      testWidgets('lensFacing parameter does not force widget recreation', (
        WidgetTester tester,
      ) async {
        await tester.pumpWidget(
          const MaterialApp(
            home: YOLOView(
              modelPath: 'test_model.tflite',
              task: YOLOTask.detect,
              lensFacing: LensFacing.back,
            ),
          ),
        );

        final widget1 = tester.widget<YOLOView>(find.byType(YOLOView));
        expect(widget1.lensFacing, LensFacing.back);

        await tester.pumpWidget(
          const MaterialApp(
            home: YOLOView(
              modelPath: 'test_model.tflite',
              task: YOLOTask.detect,
              lensFacing: LensFacing.front,
            ),
          ),
        );

        final widget2 = tester.widget<YOLOView>(find.byType(YOLOView));
        expect(widget2.lensFacing, LensFacing.front);
      });

      testWidgets('handles lensFacing with other parameters', (
        WidgetTester tester,
      ) async {
        final controller = YOLOViewController();
        await tester.pumpWidget(
          MaterialApp(
            home: YOLOView(
              modelPath: 'test_model.tflite',
              task: YOLOTask.segment,
              controller: controller,
              lensFacing: LensFacing.front,
              confidenceThreshold: 0.7,
              iouThreshold: 0.5,
            ),
          ),
        );

        expect(find.byType(YOLOView), findsOneWidget);
        final yoloView = tester.widget<YOLOView>(find.byType(YOLOView));
        expect(yoloView.lensFacing, LensFacing.front);
        expect(yoloView.confidenceThreshold, 0.7);
        expect(yoloView.iouThreshold, 0.5);
      });
    });
  });
}

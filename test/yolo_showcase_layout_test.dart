// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import 'dart:async';
import 'dart:io';

import 'package:cupertino_ui/cupertino_ui.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:ultralytics_yolo/widgets/camera_toolbar.dart';
import 'package:ultralytics_yolo/widgets/focus_reticle.dart';
import 'package:ultralytics_yolo/widgets/lens_picker.dart';
import 'package:ultralytics_yolo/widgets/yolo_controller.dart';
import 'package:ultralytics_yolo/widgets/yolo_showcase.dart';
import 'package:ultralytics_yolo/yolo.dart';
import 'package:ultralytics_yolo/yolo_view.dart';

import 'utils/test_helpers.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('landscape toolbar ignores side safe-area insets', (
    tester,
  ) async {
    SharedPreferences.setMockInitialValues({});
    await tester.binding.setSurfaceSize(const Size(900, 430));
    addTearDown(() => tester.binding.setSurfaceSize(null));

    await tester.pumpWidget(
      const MaterialApp(
        home: MediaQuery(
          data: MediaQueryData(
            size: Size(900, 430),
            padding: EdgeInsets.only(right: 80, bottom: 24),
          ),
          child: YOLOShowcase(),
        ),
      ),
    );

    final toolbarRect = tester.getRect(find.byType(CameraToolbar));

    expect(toolbarRect.left, 0);
    expect(toolbarRect.width, 900);
  });

  testWidgets('showcase controls drive the camera controller', (tester) async {
    YOLOTestHelpers.setupMockChannel();
    SharedPreferences.setMockInitialValues({
      'ultralytics_yolo.showcase.model': 'saved-custom',
    });
    await tester.binding.setSurfaceSize(const Size(390, 780));
    addTearDown(() => tester.binding.setSurfaceSize(null));

    final calls = <MethodCall>[];
    const channel = MethodChannel('showcase_controls_test');
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, (call) async {
          calls.add(call);
          return switch (call.method) {
            'capturePhoto' => Uint8List.fromList([1, 2, 3]),
            'inspectModel' => {
              'path': call.arguments['modelPath'],
              'task': 'detect',
              'labels': ['person'],
            },
            'getAvailableLenses' => [
              {'zoomFactor': 0.5, 'label': 'Ultra wide'},
              {'zoomFactor': 1, 'label': 'Wide'},
            ],
            _ => true,
          };
        });
    addTearDown(() {
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, null);
    });

    await HttpOverrides.runZoned(() async {
      final captured = <Uint8List>[];
      final controller = YOLOViewController()..init(channel, 1);
      await tester.pumpWidget(
        MaterialApp(
          home: YOLOShowcase(
            controller: controller,
            showSemanticTask: false,
            versionLabel: 'v1.2.3',
            onCapture: captured.add,
          ),
        ),
      );
      await tester.pump();

      expect(
        find.byType(CupertinoSlidingSegmentedControl<YOLOTask>),
        findsNothing,
      );

      tester
          .widget<YOLOView>(find.byType(YOLOView))
          .onModelLoad
          ?.call('yolo26n', YOLOTask.detect);
      await tester.pump();

      expect(
        (await SharedPreferences.getInstance()).getString(
          'ultralytics_yolo.showcase.model',
        ),
        'saved-custom',
      );

      await tester.tap(find.bySemanticsLabel('Pause'));
      await tester.pump();
      await tester.tap(find.bySemanticsLabel('Resume'));
      await tester.pump();
      await tester.tap(find.bySemanticsLabel('Turn torch on'));
      await tester.pump();
      await tester.tap(find.bySemanticsLabel('Switch camera'));
      await tester.pump(const Duration(milliseconds: 300));
      expect(find.bySemanticsLabel('Turn torch on'), findsNothing);

      controller.onNativeEvent({'type': 'zoom', 'value': 1.5});
      controller.onNativeEvent({'type': 'lens', 'label': 'Wide'});
      await tester.pump();

      expect(find.text('1.50x'), findsOneWidget);
      expect(find.text('Wide'), findsOneWidget);

      await tester.tap(find.text('0.5'));
      final sliders = tester
          .widgetList<CupertinoSlider>(find.byType(CupertinoSlider))
          .toList();
      sliders[0].onChanged?.call(0.55);
      sliders[1].onChanged?.call(0.45);
      await tester.pump();

      await tester.tap(find.bySemanticsLabel('Share'));
      await tester.tap(find.byIcon(CupertinoIcons.info));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));

      expect(find.byIcon(Icons.menu_book_outlined), findsOneWidget);

      Navigator.of(tester.element(find.byIcon(Icons.menu_book_outlined))).pop();
      await tester.pump(const Duration(seconds: 1));
      await tester.tap(find.byTooltip('Models'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 350));
      expect(find.text('Semantic'), findsNothing);
      await tester.tap(find.bySemanticsLabel(RegExp(r'^YOLO26s Detect')));
      await tester.pump();
      await tester.pump();

      expect(find.textContaining('Downloading YOLO26s Detect'), findsOneWidget);
      expect(find.widgetWithText(TextButton, 'Cancel'), findsOneWidget);

      await tester.tap(find.widgetWithText(TextButton, 'Cancel'));
      await tester.pump();
      await tester.tap(find.byTooltip('Models'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 350));
      await tester.tap(find.bySemanticsLabel(RegExp(r'^YOLO26n Segment')));
      await tester.pump();

      final selectedView = tester.widget<YOLOView>(find.byType(YOLOView));
      expect(selectedView.task, YOLOTask.segment);
      expect(selectedView.modelPath, 'yolo26n-seg');

      expect(captured.single, orderedEquals([1, 2, 3]));
      expect(
        calls.map((call) => call.method),
        containsAll([
          'setShowOverlays',
          'pause',
          'resume',
          'switchCamera',
          'setTorchMode',
          'setLens',
          'setConfidenceThreshold',
          'setIoUThreshold',
          'capturePhoto',
        ]),
      );
    }, createHttpClient: (_) => _ConnectingHttpClient());
  });

  testWidgets('custom models, QR import, gestures, and model errors', (
    tester,
  ) async {
    YOLOTestHelpers.setupMockChannel();
    final documents = Directory.systemTemp.createTempSync('yolo_showcase');
    addTearDown(() => documents.deleteSync(recursive: true));
    File('${documents.path}/custom.tflite').writeAsBytesSync([0]);
    const pathProvider = MethodChannel('plugins.flutter.io/path_provider');
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(pathProvider, (_) async => documents.path);
    addTearDown(() {
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(pathProvider, null);
    });
    SharedPreferences.setMockInitialValues({
      'ultralytics_yolo.installed_models': '[{"id":"custom-1","name":"My Model","task":"detect","filename":"custom.tflite"}]',
    });
    await tester.binding.setSurfaceSize(const Size(390, 780));
    addTearDown(() => tester.binding.setSurfaceSize(null));

    final calls = <MethodCall>[];
    var scan = Completer<String?>();
    const channel = MethodChannel('showcase_custom_test');
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, (call) async {
          calls.add(call);
          switch (call.method) {
            case 'scanQRCode':
              return scan.future;
            case 'cancelQRCodeScan':
              if (!scan.isCompleted) scan.complete(null);
            case 'inspectModel':
              return {
                'path': call.arguments['modelPath'],
                'task': 'detect',
                'labels': ['person'],
              };
            case 'getAvailableLenses':
              return [
                {'zoomFactor': 1, 'label': 'Wide'},
              ];
          }
          return true;
        });
    addTearDown(() {
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, null);
    });

    final imported = <String>[];
    final controller = YOLOViewController()..init(channel, 1);
    await tester.pumpWidget(
      MaterialApp(
        home: YOLOShowcase(
          controller: controller,
          onImportModel: (code) async => imported.add(code),
        ),
      ),
    );
    await tester.pump();
    YOLOView view() => tester.widget<YOLOView>(find.byType(YOLOView));
    Future<void> settle() async {
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));
    }

    view().onModelLoad?.call('yolo26n', YOLOTask.detect);
    await tester.pump();

    // Native focus events and taps place the focus reticle; pinches zoom.
    Offset? reticle() =>
        tester.widget<FocusReticle>(find.byType(FocusReticle)).position;
    controller.onNativeEvent({'type': 'focus', 'x': 0.5, 'y': 0.25});
    await tester.pump();
    await tester.pump();
    expect(reticle(), const Offset(195, 195));
    await tester.tapAt(const Offset(100, 300));
    await tester.pump();
    expect(reticle(), const Offset(100, 300));
    final first = await tester.startGesture(const Offset(150, 300));
    final second = await tester.startGesture(const Offset(240, 300));
    await first.moveTo(const Offset(100, 300));
    await second.moveTo(const Offset(290, 300));
    await first.up();
    await second.up();
    await tester.pump();

    // The Models sheet lists the installed model under Custom, with Scan QR.
    await tester.tap(find.byTooltip('Models'));
    await settle();
    expect(find.text('Custom'), findsOneWidget);
    expect(find.text('My Model'), findsOneWidget);
    await tester.tap(find.text('Scan QR'));
    await settle();
    expect(find.text('Scan a model QR code'), findsOneWidget);

    // The QR overlay lays out in landscape too, and Cancel ends the scan without importing.
    await tester.binding.setSurfaceSize(const Size(900, 430));
    await tester.pump();
    expect(find.text('Scan a model QR code'), findsOneWidget);
    await tester.tap(find.widgetWithText(CupertinoButton, 'Cancel'));
    await tester.pump();
    await tester.pump();
    expect(find.text('Scan a model QR code'), findsNothing);
    expect(imported, isEmpty);

    // A scan from the toolbar hands the decoded code to the host.
    await tester.binding.setSurfaceSize(const Size(390, 780));
    scan = Completer<String?>();
    await tester.tap(find.bySemanticsLabel('Scan QR'));
    await tester.pump();
    scan.complete('ultralytics://model/abc');
    await tester.pump();
    await tester.pump();
    expect(imported, ['ultralytics://model/abc']);

    // Selecting the custom model points YOLOView at it; a failed switch shows a readable error.
    await tester.tap(find.byTooltip('Models'));
    await settle();
    await tester.tap(find.text('My Model'));
    await settle();
    expect(view().modelPath, '${documents.path}/custom.tflite');
    expect(view().task, YOLOTask.detect);
    expect(find.text('My Model'), findsOneWidget);
    view().onModelLoad?.call(
      '${documents.path}/custom.tflite',
      YOLOTask.detect,
    );
    await tester.pump();
    view().onModelError?.call(
      const SocketException('Failed host lookup'),
      '${documents.path}/custom.tflite',
      YOLOTask.detect,
    );
    await tester.pump();
    expect(find.textContaining('cannot resolve the release host'), findsOne);
    expect(view().modelPath, '${documents.path}/custom.tflite');

    expect(
      calls.map((call) => call.method),
      containsAll([
        'tapToFocus',
        'setZoomLevel',
        'scanQRCode',
        'cancelQRCodeScan',
      ]),
    );
  });

  testWidgets('lens picker handles empty, single, and segmented lens sets', (
    tester,
  ) async {
    LensInfo? picked;

    Widget picker(List<LensInfo> lenses, {double zoom = 1}) {
      return MaterialApp(
        home: LensPicker(
          lenses: lenses,
          currentZoomFactor: zoom,
          onLensSelected: (lens) => picked = lens,
          trailing: const Text('Torch'),
        ),
      );
    }

    await tester.pumpWidget(picker(const []));
    expect(find.text('Torch'), findsOneWidget);

    await tester.pumpWidget(
      picker(const [LensInfo(zoomFactor: 0.5, label: 'Ultra wide')]),
    );
    await tester.tap(find.text('0.5'));
    expect(picked?.zoomFactor, 0.5);

    await tester.pumpWidget(
      picker(const [
        LensInfo(zoomFactor: 0.5, label: 'Ultra wide'),
        LensInfo(zoomFactor: 1, label: 'Wide'),
        LensInfo(zoomFactor: 2, label: 'Telephoto'),
      ], zoom: 1.5),
    );
    await tester.tap(find.text('2'));

    expect(picked?.zoomFactor, 2);
    expect(find.text('0.5'), findsOneWidget);
    expect(find.text('1'), findsOneWidget);
    expect(find.text('2'), findsOneWidget);
  });
}

class _ConnectingHttpClient implements HttpClient {
  final _connection = Completer<HttpClientRequest>();

  @override
  Future<HttpClientRequest> getUrl(Uri url) => _connection.future;

  @override
  void close({bool force = false}) {
    if (!_connection.isCompleted) {
      _connection.completeError(const SocketException('Download canceled'));
    }
  }

  @override
  dynamic noSuchMethod(Invocation invocation) => super.noSuchMethod(invocation);
}

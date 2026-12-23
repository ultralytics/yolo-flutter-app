# AGENTS.md

## Core Principles (CRITICAL)

**Less is more. The simplest solution is the best solution.** The action hierarchy for every change: **Delete > Replace > Add**.

1. **Solve at the owner**: Put behavior in the code path that owns or observes it. For fixes, never guard a symptom with a staleness check, initialization flag, skip-first-call branch, or `try/except` around broken logic; relocate the trigger and delete the wrong path. For features, extend the existing owner rather than creating a parallel abstraction.
2. **Search and reuse first**: Search the whole repository before creating a feature, component, helper, workflow, or utility. Reuse or adapt what exists, consolidate in-scope duplication in the shared owner, and delete duplicate paths. Three similar lines beat a helper nobody else calls.
3. **Delete and modify existing code before creating new code**: Bugfixes are net-negative by default unless deletion and relocation are demonstrably impossible. A new file must first prove it cannot fit cleanly in an existing owner.
4. **Keep scope minimal**: Implement only the simplest complete solution. Avoid impossible-state handling, speculative flags, compatibility shims, policy scaffolding, and unrelated cleanup. Tests are out of scope by default — rely on existing coverage and focused validation; only an uncovered, high-risk regression path justifies minimal new test code.
5. **Ship zero-regression, production-ready changes**: Understand what you remove instead of retaining broken code as insurance. Remove unused imports, functions, types, files, and comments; run relevant cleanup checks; and thoroughly debug and validate the changed owner. Do not break existing features or workflows unless the PR intentionally removes them with evidence.

**Review gate:** for every addition, the reviewer decides whether deleting or changing existing code would have fixed the problem instead — if it would, that is a blocking finding. A missing or thin PR description is never itself a finding.

NEVER push to `main`. NEVER force push. Always start work in a new git worktree (`git worktree add`) on a feature branch and open a PR — never edit the primary checkout directly, it may hold in-flight work.

## PR Workflow

After opening a PR:

1. Wait for the automated PR review and auto-format commit from Ultralytics Actions (`format.yml`), then pull and address every finding.
2. Review the full diff in-session against the Core Principles, performance, and the review gate above, then batch the fixes into one commit and push. After each round of bot or human commits, pull and resume the same reviewer on `<last-reviewed-sha>..HEAD` plus anything that delta could have invalidated. Repeat until the local head matches the live head.
3. Hand off or merge only on a clean final pass: one cold full-diff review returning LGTM with no findings, on a head that is still live at merge time.
4. Never fight other commits: Ultralytics Actions pushes auto-format and header commits, and multiple users may work on the same PR. `git pull --rebase` before pushing; never reset or revert commits you did not author.
5. After the PR merges, clean up: remove local worktrees and branches for it, then `git checkout main && git pull`.

## Commands

```bash
flutter pub get
flutter test
dart analyze --fatal-infos
dart pub publish --dry-run
g++ -std=c++17 android/src/test/cpp/depth-colorizer-test.cpp -o /tmp/depth-colorizer-test && /tmp/depth-colorizer-test
```

Run example commands from `example/` after `flutter pub get` there. `analysis_options.yaml` includes `flutter_lints` (not the `very_good_analysis` dev dependency) and excludes `android/` and `ios/`. CI builds the example (Android; iOS via Swift Package Manager) and checks only that it launches; inference correctness needs a device. Dart tests mock channels (`test/utils/test_helpers.dart`); `YOLOModelResolver` takes its iOS path on macOS hosts and its Android path on Linux CI. `example/integration_test/` holds manual on-device QNN tests that CI does not run.

## Where to look

- Dart API and model resolution → `lib/`.
- Android inference and platform channels → `android/src/main/`.
- iOS bridge and camera view → `ios/ultralytics_yolo/Sources/ultralytics_yolo/`; iOS inference lives in the `UltralyticsYOLO` package (yolo-ios-app). Bump its floor in `ios/ultralytics_yolo/Package.swift`. iOS builds use Swift Package Manager only.
- Example app → `example/`; asset export and packaging → `scripts/`; native performance decisions → `doc/performance.md`.

## Conventions

- License headers are added by Ultralytics Actions; don't add, revert, or flag them.
- Releases: bump the version in `pubspec.yaml` and `example/pubspec.yaml` (also bump its `+N` Play Store build number) together, and add a `CHANGELOG.md` entry. On merge, `publish.yml` tags `vX.Y.Z`; the tag runs `publish-on-tag.yml`, which uploads to pub.dev (payload set by `.pubignore`), and `play-store.yml`, which writes the "What's new" text from the changelog, uploads the example app to Play internal testing, and promotes it to production once the `play-production` environment is approved.
- `CHANGELOG.md` entries are `## X.Y.Z` headings with `- **Breaking**:`, `- **Fix**:`, `- **Feature**:`, or `- **Performance**:` bullets; `scripts/build_play_store_assets.sh` turns the current version's bullets into Play "what's new" text (warns above 500 bytes).
- Never commit model weights (`.gitignore` blocks `*.tflite`, `*.mlpackage(.zip)`, `*.aimodel(.zip)`, `*.onnx`, `*.pt`). Official assets are GitHub release attachments, fetched at runtime by the resolver or at build time by `scripts/fetch_bundled_models.sh`.
- `YOLOTask` (`lib/models/yolo_task.dart`) defines the canonical order `detect, segment, semantic, depth, classify, pose, obb`; the resolver generates the 35 official IDs from it. Kotlin parses the wire name with `YOLOTask.valueOf(task.uppercase())`, Swift with `YOLOTask.fromString` (from `UltralyticsYOLO`).

## Pitfalls

- Two non-multi-instance `YOLO` objects share the native `'default'` instance: Android `putIfAbsent` and iOS "already loaded → success" mean a second `loadModel` silently keeps the first model. Use `useMultiInstance: true` (or `dispose()` first) for two different models.
- Core AI is opt-in by file extension only (`.aimodel` path or `.aimodel.zip` asset/URL); official IDs always resolve to Core ML. Loading `.aimodel` needs an iOS 27+ device; neither CI nor the simulator can exercise it.
- The Dart resolver extracts iOS Flutter-asset models packaged as `.mlpackage.zip` or `.aimodel.zip` to documents. Other iOS asset paths load from the app bundle (`YOLOInstanceManager.resolveModelPath`). On Android, `assets/...` models are copied into the documents root (not the official `mobile-standard-v*/` cache) and never refreshed once the copy exists.
- The Android GPU program cache key is file basename + byte length, so a same-name, same-size model replacement collides.
- Android release builds need the plugin's `android/consumer-rules.pro` (LiteRT is invoked via JNI/reflection); the example duplicates them in `example/android/app/proguard-rules.pro`.
- QNN: `onnxruntime-android-qnn` is `compileOnly` in the plugin, so consumers must add it and `useLegacyPackaging = true` themselves; the example enables `useLegacyPackaging = true` for LiteRT NPU runtimes and adds `onnxruntime-android-qnn` only when `qnnEnabled` (`ENABLE_QNN` or `-Pqnn`). QNN models have no CPU fallback and are not resolved by model ID — pass the release URL or file path.

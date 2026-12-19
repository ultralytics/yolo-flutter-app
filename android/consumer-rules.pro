# Consumer ProGuard/R8 rules shipped with the ultralytics_yolo plugin. Applied automatically to any release build of an
# app that depends on the plugin, so they don't have to know about these internals.

# LiteRT 2.x ("LiteRT Next"): CompiledModel / Accelerator / TensorBuffer / Environment are invoked from the native
# libLiteRt.so via JNI/reflection. R8 must not strip or rename them, or release builds crash in the predictor's
# <init> when creating the CompiledModel.
-keep class com.google.ai.edge.litert.** { *; }
-keep interface com.google.ai.edge.litert.** { *; }
-dontwarn com.google.ai.edge.litert.**

# LiteRT pulls in WorkManager (through Play asset delivery), which creates its Room database class WorkDatabase_Impl and
# its InputMerger classes by reflection. Their own rules keep these classes but not their constructors, which R8 in
# Android Gradle Plugin 9 removes: the app then crashes at startup in WorkManager initialization, and work requests
# fail before they run.
-keep class * extends androidx.room.RoomDatabase { <init>(); }
-keep class * extends androidx.work.InputMerger { <init>(); }

# The TFLite model schema flatbuffers (org.tensorflow.lite.schema) that litert-metadata parses stay under org.tensorflow.
-keep class org.tensorflow.** { *; }
-keep interface org.tensorflow.** { *; }
-dontwarn org.tensorflow.**

# SnakeYAML parses embedded model metadata and uses reflection over its own classes.
-keep class org.yaml.snakeyaml.** { *; }
-dontwarn org.yaml.snakeyaml.**

# JNI entry points.
-keepclasseswithmembernames class * {
    native <methods>;
}

# ONNX Runtime QNN is an optional (compileOnly) dependency; apps that don't add it must not fail R8 shrinking.
-dontwarn ai.onnxruntime.**

// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

package com.ultralytics.yolo

import android.app.Application
import android.content.Context
import android.os.Build
import android.system.Os
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import com.google.ai.edge.litert.TensorType
import java.io.File
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Wraps a LiteRT 2.x [CompiledModel] behind a simple float-in / float-out API so the predictors don't deal with
 * [TensorBuffer]s or the accelerator framework directly.
 *
 * Accelerator ladder: the NPU first when the app packages LiteRT's dispatch library for the device's SoC vendor and the
 * whole model compiles for it, then the GPU, falling back to multi-threaded XNNPACK CPU when the GPU can't compile the
 * model or is known to run it slower than the CPU. Unlike the old `Interpreter`+`GpuDelegate`, `CompiledModel` compiles
 * the whole graph for one accelerator, and an NPU compile is kept only when every op runs on the NPU, so a model runs
 * fully on one accelerator.
 *
 * Input tensor name is `images` for legacy onnx2tf exports and `args_0` for litert-torch (`format=litert`) exports;
 * outputs can be `output_0`, `output_1`, ... for litert-torch, `output0`, `output1`, ... for current Ultralytics
 * TFLite exports, or `Identity`, `Identity_1`, ... for legacy onnx2tf.
 *
 * Input layout is detected from the input tensor shape: legacy onnx2tf exports are NHWC `[1,H,W,3]`, while
 * `format=litert` (litert-torch) exports are NCHW `[1,3,H,W]`. [inputDims] is always reported in the NHWC convention so
 * predictors stay layout-agnostic (matching [OrtQnnModel]); [inputUsesNchw] tells them when to write CHW directly.
 */
class LiteRtModel(
    private val context: Context,
    modelPath: String,
    useGpu: Boolean,
    private val tag: String,
) : InferenceModel {
    private data class PreparedModel(
        val model: CompiledModel,
        val inputBuffers: List<TensorBuffer>,
        val outputBuffers: List<TensorBuffer>,
        val inputDims: IntArray,
        val nchw: Boolean,
        val outputElementCounts: IntArray,
        val outputDims: List<IntArray>,
        val outputTypes: List<TensorType.ElementType?>,
    )

    private val model: CompiledModel
    private val inputBuffers: List<TensorBuffer>
    private val outputBuffers: List<TensorBuffer>
    private val outputTypes: List<TensorType.ElementType?>

    /** True when the model input is NCHW `[1,3,H,W]` (litert-torch) rather than NHWC `[1,H,W,3]` (legacy onnx2tf). */
    override val inputUsesNchw: Boolean

    /** Accelerator actually in use after the ladder resolves: "NPU", "GPU" or "CPU". */
    override val accelerator: String

    /**
     * Input tensor dimensions in NHWC convention, e.g. [1, 640, 640, 3], regardless of the model's native layout (NCHW
     * litert-torch shapes are reported transposed). Model load fails if the input shape can't be read by name.
     */
    override val inputDims: IntArray

    /** Float element count of each output buffer, in order. */
    override val outputElementCounts: IntArray

    /** Output tensor dimensions, in order (e.g. [[1, 84, 8400]] for detect). Empty entries if a name doesn't resolve. */
    override val outputDims: List<IntArray>

    init {
        var prepared: PreparedModel? = null
        var acc = "CPU"
        // NPU first when the app packages a LiteRT dispatch library for this SoC (litert-npu-runtime-*).
        val npu = if (useGpu) npuEnvironment(context) else null
        if (npu != null) {
            try {
                prepared = prepareModel(modelPath, Accelerator.NPU, npu)
                acc = "NPU"
            } catch (e: Throwable) {
                Log.w(tag, "NPU accelerator could not run model, falling back to GPU: ${e.message}")
            }
        }
        // LiteRT emulates INT8 on the GPU, which the Tensor G5's PowerVR runs slower than XNNPACK runs INT8 on the CPU.
        val slowGpu = Build.VERSION.SDK_INT >= 31 && Build.SOC_MODEL == "Tensor G5" &&
            File(modelPath).name.contains("int8")
        if (prepared == null && useGpu && !slowGpu) {
            try {
                prepared = prepareModel(modelPath, Accelerator.GPU)
                acc = "GPU"
            } catch (e: Throwable) {
                Log.w(tag, "GPU accelerator could not run model, falling back to CPU: ${e.message}")
            }
        }
        if (prepared == null) {
            prepared = prepareModel(modelPath, Accelerator.CPU)
            acc = "CPU"
        }
        model = prepared.model
        accelerator = acc

        inputBuffers = prepared.inputBuffers
        outputBuffers = prepared.outputBuffers
        inputDims = prepared.inputDims
        inputUsesNchw = prepared.nchw
        outputElementCounts = prepared.outputElementCounts
        outputDims = prepared.outputDims
        outputTypes = prepared.outputTypes

        Log.i(
            tag,
            "LiteRT compiled on $acc; inputDims=${inputDims.toList()} " +
                "outputDims=${outputDims.map { it.toList() }} outputCounts=${outputElementCounts.toList()}",
        )
    }

    private fun prepareModel(modelPath: String, accelerator: Accelerator, environment: Environment? = null): PreparedModel {
        val options = CompiledModel.Options(accelerator)
        if (accelerator == Accelerator.NPU) {
            // The HTP's default vote is backend-defined and slow; burst matches the ORT QNN path.
            options.qualcommOptions = CompiledModel.QualcommOptions(
                htpPerformanceMode = CompiledModel.QualcommOptions.HtpPerformanceMode.BURST,
            )
        } else if (accelerator == Accelerator.GPU) {
            // Serialize compiled GPU programs so subsequent model opens skip CL compilation entirely.
            options.gpuOptions = CompiledModel.GpuOptions(
                serializationDir = context.codeCacheDir.absolutePath,
                modelCacheKey = "${File(modelPath).name}_${File(modelPath).length()}",
                serializeProgramCache = true,
            )
        } else {
            options.cpuOptions = CompiledModel.CpuOptions(
                numThreads = Runtime.getRuntime().availableProcessors().coerceIn(1, 6),
            )
        }
        val compiled = CompiledModel.create(modelPath, options, environment)
        var inputs: List<TensorBuffer> = emptyList()
        var outputs: List<TensorBuffer> = emptyList()
        try {
            // Options(NPU) lets ops the vendor compiler rejects run on the CPU. Prefer the GPU in that case.
            check(accelerator != Accelerator.NPU || compiled.isNonCpuFullyAccelerated()) {
                "model is not fully on the NPU"
            }
            inputs = compiled.createInputBuffers()
            outputs = compiled.createOutputBuffers()

            // Read the input shape by name. litert-torch (format=litert) names the input `args_0`; legacy onnx2tf
            // exports name it `images`. Custom (non-Ultralytics) TFLite models may use other signature input names, so
            // also try a few common ones — LiteRT exposes the input shape only by name (no by-index lookup).
            val nativeDims = sequenceOf("images", "args_0", "input", "input_1", "serving_default_input")
                .firstNotNullOfOrNull { name ->
                    try {
                        compiled.getInputTensorType(inputName = name).layout?.dimensions?.toIntArray()?.takeIf { it.isNotEmpty() }
                    } catch (e: Throwable) {
                        null
                    }
                } ?: run {
                    // Unrecognized input name: size the (already-created) input buffer and fall back to NHWC [1,H,W,3]
                    // for a single square 3-channel image — the common non-Ultralytics TFLite layout. litert-torch NCHW
                    // exports are always named args_0 (handled above), so an unrecognized input is almost certainly
                    // NHWC; warn since the layout can't be confirmed from the name. Only fail when even that is
                    // impossible (non-square or non-3-channel input), which would otherwise feed the graph wrong data.
                    val count = inputs[0].readFloat().size
                    val side = if (count > 0 && count % 3 == 0) sqrt((count / 3).toDouble()).roundToInt() else 0
                    if (side > 0 && side * side * 3 == count) {
                        Log.w(tag, "Input tensor name not recognized; assuming NHWC [1, $side, $side, 3] from buffer size $count.")
                        intArrayOf(1, side, side, 3)
                    } else {
                        throw IllegalStateException(
                            "Could not read LiteRT input tensor shape: unrecognized input name and buffer size $count is not a square 3-channel image."
                        )
                    }
                }
            // litert-torch exports are NCHW [1,3,H,W]; legacy onnx2tf exports are NHWC [1,H,W,3]. Detect from the shape
            // and report NHWC to predictors either way so they stay layout-agnostic.
            val nchw = nativeDims.size >= 4 && nativeDims[1] == 3 && nativeDims.last() != 3
            val dims = if (nchw) intArrayOf(nativeDims[0], nativeDims[2], nativeDims[3], 3) else nativeDims

            // Warm up once with a zeroed input to (a) prime the accelerator and (b) learn each output's element count,
            // which the predictors use to reshape the flat float outputs. Keep this inside the accelerator fallback
            // path: some GPU drivers compile successfully but fail on first run.
            val inputFloats = if (dims.isNotEmpty()) dims.fold(1) { a, b -> a * b } else 0
            if (inputFloats > 0) {
                inputs[0].writeFloat(FloatArray(inputFloats))
                compiled.run(inputs, outputs)
            }
            val outputTensorTypes = List(outputs.size) { i ->
                // litert-torch (format=litert) names signature outputs output_0, output_1, …; current TFLite exports
                // use output0, output1, …; legacy onnx2tf uses Identity, Identity_1, …. Try every supported spelling;
                // a miss leaves outputDims empty, which breaks the segment/semantic/pose predictors that read it (the
                // detect/obb/classify heads fall back to the element count, so they survive a miss).
                val legacyName = if (i == 0) "Identity" else "Identity_$i"
                sequenceOf("output_$i", "output$i", legacyName).firstNotNullOfOrNull { name ->
                    try {
                        compiled.getOutputTensorType(outputName = name)
                    } catch (e: Throwable) {
                        null // also thrown for element types the Kotlin API can't read (e.g. uint8)
                    }
                }
            }
            val outputShapes = outputTensorTypes.map { it?.layout?.dimensions?.toIntArray() ?: IntArray(0) }
            val types = outputTensorTypes.map { it?.elementType }
            val elementCounts = IntArray(outputs.size) { readAsFloats(outputs[it], types[it]).size }
            return PreparedModel(compiled, inputs, outputs, dims, nchw, elementCounts, outputShapes, types)
        } catch (e: Throwable) {
            close(compiled, inputs, outputs)
            throw e
        }
    }

    /**
     * Run inference: write [input] floats in the model's native layout into the first input buffer, run, and return
     * each output as a flat float array.
     */
    override fun run(input: FloatArray): List<FloatArray> {
        inputBuffers[0].writeFloat(input)
        model.run(inputBuffers, outputBuffers)
        return List(outputBuffers.size) { readAsFloats(outputBuffers[it], outputTypes[it]) }
    }

    /**
     * Read a tensor buffer as floats; integer outputs (e.g. semantic class maps) are widened. Dispatch on the
     * declared element type - the native read functions don't type-check, so a mistyped read corrupts memory.
     */
    private fun readAsFloats(buffer: TensorBuffer, type: TensorType.ElementType?): FloatArray = when (type) {
        TensorType.ElementType.INT -> buffer.readInt().let { v -> FloatArray(v.size) { v[it].toFloat() } }
        TensorType.ElementType.INT8 -> widenToFloats(buffer.readInt8())
        TensorType.ElementType.INT64 -> buffer.readLong().let { v -> FloatArray(v.size) { v[it].toFloat() } }
        else -> buffer.readFloat() // FLOAT, or null when the type can't be read (all official assets are float)
    }

    companion object {
        private var npuEnv: Environment? = null

        @Synchronized
        private fun npuEnvironment(context: Context): Environment? {
            npuEnv?.let { return it }
            if (Build.VERSION.SDK_INT < 31) return null
            val vendor = when (Build.SOC_MANUFACTURER.trim().lowercase()) {
                "qualcomm", "qti" -> "Qualcomm"
                // Dimensity 9500 only: LiteRT 2.5.0 segfaults on Neuron drivers without NeuronModel_setName (Android 13),
                // and other tested chips either can't compile the official models or take 20+ s to load them.
                "mediatek", "mtk" -> if (Build.SOC_MODEL.startsWith("MT6993", true)) "MediaTek" else return null
                else -> return null
            }
            val libDir = File(context.applicationInfo.nativeLibraryDir)
            if (!File(libDir, "libLiteRtDispatch_$vendor.so").isFile) return null

            return try {
                // LiteRT picks the first dispatch library and stops at the first failing compiler plugin.
                // Keep the vendor's dependencies alongside them, without deleting another process's links.
                val dir = File(context.codeCacheDir, "litert_npu_${Application.getProcessName().replace(':', '_')}")
                dir.deleteRecursively()
                dir.mkdirs()
                for (lib in libDir.listFiles() ?: return null) {
                    if ((lib.name.startsWith("libLiteRtDispatch_") || lib.name.startsWith("libLiteRtCompilerPlugin_")) &&
                        !lib.name.endsWith("_$vendor.so")) continue
                    Os.symlink(lib.path, File(dir, lib.name).path)
                }
                Environment.create(context.applicationContext, mapOf(
                    Environment.Option.DispatchLibraryDir to dir.path,
                    Environment.Option.CompilerPluginLibraryDir to dir.path,
                )).also { npuEnv = it }
            } catch (e: Throwable) {
                Log.i("LiteRtModel", "LiteRT NPU unavailable: ${e.message}")
                null
            }
        }
    }

    override fun close() = close(model, inputBuffers, outputBuffers)

    private fun close(model: CompiledModel, inputs: List<TensorBuffer>, outputs: List<TensorBuffer>) {
        for (resource in inputs + outputs + model) {
            try {
                resource.close()
            } catch (_: Throwable) {
                // Continue releasing resources without masking the original load error.
            }
        }
    }
}

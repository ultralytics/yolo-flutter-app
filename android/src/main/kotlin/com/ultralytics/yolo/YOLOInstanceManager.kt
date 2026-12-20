// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

package com.ultralytics.yolo

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import java.util.concurrent.ConcurrentHashMap
import kotlin.coroutines.EmptyCoroutineContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.withContext

/**
 * Manages multiple YOLO instances with unique IDs
 */
class YOLOInstanceManager {
    private val tag = "YOLOInstanceManager"

    // Store YOLO instances by their ID
    private val instances = ConcurrentHashMap<String, YOLO>()

    /**
     * Gets a YOLO instance by ID
     */
    fun getInstance(instanceId: String): YOLO? {
        return instances[instanceId]
    }

    /**
     * Registers the YOLO instance for [instanceId] (an existing one is kept). Its model compiles lazily; call
     * [YOLO.predictorInstance] off the main thread to compile it now, since that can take seconds on an NPU.
     */
    fun loadModel(
        instanceId: String,
        context: Context,
        modelPath: String,
        task: YOLOTask,
        useGpu: Boolean,
        numItemsThreshold: Int,
        classifierOptions: Map<String, Any>?
    ): YOLO = instances.getOrPut(instanceId) {
        YOLO(context, modelPath, task, emptyList(), useGpu, numItemsThreshold, classifierOptions)
    }

    /** Whether [yolo] is still the instance registered for [instanceId] (not disposed or replaced). */
    fun isCurrent(instanceId: String, yolo: YOLO): Boolean = instances[instanceId] === yolo

    /** Removes and closes [yolo] if it is still registered for [instanceId], e.g. after its model failed to load. */
    suspend fun discard(instanceId: String, yolo: YOLO) {
        if (instances.remove(instanceId, yolo)) close(yolo)
    }

    /**
     * Runs inference on a specific instance
     */
    fun predict(
        instanceId: String,
        bitmap: Bitmap,
        confidenceThreshold: Float? = null,
        iouThreshold: Float? = null
    ): YOLOResult? {
        val yolo = instances[instanceId] ?: run {
            Log.e(tag, "No model loaded for instance: $instanceId")
            return null
        }

        return synchronized(yolo) {
            val originalConfThreshold = yolo.getConfidenceThreshold()
            val originalIouThreshold = yolo.getIouThreshold()
            confidenceThreshold?.let { yolo.setConfidenceThreshold(it) }
            iouThreshold?.let { yolo.setIouThreshold(it) }
            try {
                yolo.predict(bitmap)
            } catch (e: Exception) {
                Log.e(tag, "Prediction failed for instance $instanceId: ${e.message}")
                null
            } finally {
                yolo.setConfidenceThreshold(originalConfThreshold)
                yolo.setIouThreshold(originalIouThreshold)
            }
        }
    }

    /**
     * Disposes a specific instance
     */
    suspend fun dispose(instanceId: String) {
        instances.remove(instanceId)?.let { close(it) }
    }

    /** Closes a removed instance off the main thread; non-cancellable so a detaching engine cannot skip it. */
    private suspend fun close(yolo: YOLO) = withContext(NonCancellable + Dispatchers.IO) { yolo.close() }

    /**
     * Disposes all instances
     */
    fun disposeAll() {
        val all = instances.values.toList()
        instances.clear()
        if (all.isNotEmpty()) Dispatchers.IO.dispatch(EmptyCoroutineContext) { all.forEach(YOLO::close) }
    }

    /**
     * Checks if an instance exists
     */
    fun hasInstance(instanceId: String): Boolean {
        return instances.containsKey(instanceId)
    }

    /**
     * Gets all active instance IDs
     */
    fun getActiveInstanceIds(): List<String> {
        return instances.keys.toList()
    }

    /**
     * Clears all instances
     */
    fun clearAll() {
        disposeAll()
    }
}

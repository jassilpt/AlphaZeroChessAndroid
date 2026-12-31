package com.jassilpt.alphazerochess.ai

import java.lang.ref.ReferenceQueue
import java.lang.ref.WeakReference

/**
 * JNI bridge to the C++17 / ARM NEON native engine in src/main/cpp/resnet_native.cpp.
 * Gracefully falls back to pure-Kotlin execution when running in plain JVM environments
 * without the native shared library.
 */
object ResNetNative {
    val isAvailable: Boolean = try {
        System.loadLibrary("alphazero_native")
        true
    } catch (_: UnsatisfiedLinkError) {
        false
    }

    private class HandleRef(
        referent: Any,
        queue: ReferenceQueue<Any>,
        val handle: Long
    ) : WeakReference<Any>(referent, queue)

    private val refQueue = ReferenceQueue<Any>()
    private val activeRefs = HashSet<HandleRef>()

    fun track(owner: Any, handle: Long) {
        if (!isAvailable || handle == 0L) return
        drainQueue()
        synchronized(activeRefs) {
            activeRefs.add(HandleRef(owner, refQueue, handle))
        }
    }

    private fun drainQueue() {
        while (true) {
            val ref = (refQueue.poll() as? HandleRef) ?: break
            synchronized(activeRefs) {
                activeRefs.remove(ref)
            }
            if (ref.handle != 0L) {
                destroyHandle(ref.handle)
            }
        }
    }

    @JvmStatic external fun createHandle(): Long
    @JvmStatic external fun destroyHandle(handle: Long)
    @JvmStatic external fun setStepCount(handle: Long, steps: Int)
    @JvmStatic external fun resetMoments(handle: Long)
    @JvmStatic external fun syncWeightsToNative(
        handle: Long,
        weightArrays: Array<FloatArray>,
        steps: Int,
        resetMomentsFlag: Boolean
    )
    @JvmStatic external fun syncWeightsFromNative(
        handle: Long,
        weightArrays: Array<FloatArray>
    )
    @JvmStatic external fun cloneState(srcHandle: Long, dstHandle: Long)
    @JvmStatic external fun evaluate(
        handle: Long,
        activeIndices: IntArray,
        legalActions: IntArray
    ): FloatArray
    @JvmStatic external fun trainBatch(
        handle: Long,
        bs: Int,
        flatActive: IntArray,
        activeOffsets: IntArray,
        flatLegal: IntArray,
        legalOffsets: IntArray,
        flatTargetPi: FloatArray,
        targetZ: FloatArray,
        lr: Float
    ): FloatArray
}

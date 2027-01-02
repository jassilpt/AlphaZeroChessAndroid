package com.jassilpt.alphazerochess.ai

import com.jassilpt.alphazerochess.engine.BoardMode
import com.jassilpt.alphazerochess.engine.ChessState
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * SE-ResNet-28 Pro (Zero-Knowledge 8x8 Chess Neural Network):
 * - Input: 16 planes (12 piece planes + 4 castling planes) x 8x8
 * - Stem: Conv 3x3 (16 -> 28) + ReLU
 * - Trunk: 3 Residual Blocks x 28ch with Squeeze-and-Excitation (SE_HID = 8)
 * - Policy Head: Chessformer From x To Bilinear Attention (Dp = 48) + bFrom[64] + bTo[64]
 * - Value Head: Conv 1x1 (28 -> 2) + Dense(128 -> 48) + 3-class [Win, Draw, Loss] Softmax CE
 * - Total weights: 57,325 floats (~224 KB binary / ~1.1 MB JSON)
 * - Accelerated in C++17 / ARM NEON via SeResNetProNative with bit-exact pure-Kotlin fallback.
 */
class SeResNetProNet(
    override val mode: BoardMode = BoardMode.STANDARD_8X8_SE_PRO,
    initWeights: Boolean = true
) : ChessNet {

    companion object {
        const val C_IN = 16
        const val C = 28
        const val H = 8
        const val W = 8
        const val HW = 64
        const val PAD_W = 10
        const val PAD_HW = 100
        const val NUM_BLOCKS = 3
        const val SE_HID = 8
        const val DP = 48
        const val V_CH = 2
        const val V_FLAT = V_CH * HW // 128
        const val V_HID = 48
        const val NUM_W = 38

        private val INV_SQRT_DP = 1f / sqrt(DP.toFloat())

        val WEIGHT_SIZES = intArrayOf(
            C * C_IN * 9, C,                     // 0-1: Stem
            C * C * 9, C, C * C * 9, C,          // 2-5: Block 1 convs
            SE_HID * C, SE_HID, C * SE_HID, C,   // 6-9: Block 1 SE
            C * C * 9, C, C * C * 9, C,          // 10-13: Block 2 convs
            SE_HID * C, SE_HID, C * SE_HID, C,   // 14-17: Block 2 SE
            C * C * 9, C, C * C * 9, C,          // 18-21: Block 3 convs
            SE_HID * C, SE_HID, C * SE_HID, C,   // 22-25: Block 3 SE
            DP * C, DP,                          // 26-27: Policy From Q
            DP * C, DP,                          // 28-29: Policy To K
            HW, HW,                              // 30-31: bFrom, bTo
            V_CH * C, V_CH,                      // 32-33: Value conv1x1
            V_HID * V_FLAT, V_HID,               // 34-35: Value dense1
            3 * V_HID, 3                         // 36-37: Value WDL out
        )

        private val IS_WEIGHT = booleanArrayOf(
            true, false,
            true, false, true, false, true, false, true, false,
            true, false, true, false, true, false, true, false,
            true, false, true, false, true, false, true, false,
            true, false, true, false, false, false,
            true, false, true, false, true, false
        )

        private val WEIGHT_KEYS = arrayOf(
            "wStem", "bStem",
            "w1a", "b1a", "w1b", "b1b", "se1W1", "se1B1", "se1W2", "se1B2",
            "w2a", "b2a", "w2b", "b2b", "se2W1", "se2B1", "se2W2", "se2B2",
            "w3a", "b3a", "w3b", "b3b", "se3W1", "se3B1", "se3W2", "se3B2",
            "wQ", "bQ", "wK", "bK", "bFrom", "bTo",
            "wVConv", "bVConv", "wv1", "bv1", "wv2", "bv2"
        )
    }

    override var stepCount: Int = 0
        private set
    private var sessionSteps: Int = 0

    private val weightArrs = Array(NUM_W) { i -> FloatArray(WEIGHT_SIZES[i]) }
    private val mArrs = Array(NUM_W) { i -> FloatArray(WEIGHT_SIZES[i]) }
    private val vArrs = Array(NUM_W) { i -> FloatArray(WEIGHT_SIZES[i]) }
    private val gradArrs = Array(NUM_W) { i -> FloatArray(WEIGHT_SIZES[i]) }

    // Pre-allocated Kotlin scratch buffers (only used when native handle == 0L)
    private val xBuf = FloatArray(C_IN * HW)
    private val padX = FloatArray(C_IN * PAD_HW)
    private val x0Buf = FloatArray(C * HW)

    private class BlockCache {
        val xIn = FloatArray(C * HW)
        val padIn = FloatArray(C * PAD_HW)
        val xa = FloatArray(C * HW)
        val padXa = FloatArray(C * PAD_HW)
        val xb = FloatArray(C * HW)
        val pool = FloatArray(C)
        val seH = FloatArray(SE_HID)
        val seSig = FloatArray(C)
        val xOut = FloatArray(C * HW)
    }

    private val bCache = Array(NUM_BLOCKS) { BlockCache() }
    private val qMat = FloatArray(HW * DP)
    private val kMat = FloatArray(HW * DP)
    private val vFeatBuf = FloatArray(V_FLAT)
    private val vhBuf = FloatArray(V_HID)
    private val l3Buf = FloatArray(3)

    private val dCurBuf = FloatArray(C * HW)
    private val dNextBuf = FloatArray(C * HW)
    private val dxbBuf = FloatArray(C * HW)
    private val dxaBuf = FloatArray(C * HW)
    private val dPoolBuf = FloatArray(C)
    private val dSeHBuf = FloatArray(SE_HID)
    private val dSeSigBuf = FloatArray(C)
    private val dqBuf = FloatArray(HW * DP)
    private val dkBuf = FloatArray(HW * DP)
    private val dvfBuf = FloatArray(V_FLAT)
    private val dvhBuf = FloatArray(V_HID)
    private val dPadBuf = FloatArray(C * PAD_HW)
    private val dPadInDummy = FloatArray(C_IN * PAD_HW)
    private val dxDummyBuf = FloatArray(C_IN * HW)
    private var pLogitsBuf = FloatArray(256)

    private var nativeHandle: Long = if (SeResNetProNative.isAvailable) {
        SeResNetProNative.createHandle().also { SeResNetProNative.track(this, it) }
    } else 0L
    private var weightsDirtyFromNative: Boolean = false

    init {
        if (initWeights) {
            reset()
        }
    }

    private fun nextGaussian(rng: Random): Float {
        val u1 = max(1e-7, rng.nextDouble())
        val u2 = rng.nextDouble()
        return (sqrt(-2.0 * ln(u1)) * cos(2.0 * PI * u2)).toFloat()
    }

    private fun fillHe(arr: FloatArray, std: Float, rng: Random) {
        for (i in arr.indices) arr[i] = nextGaussian(rng) * std
    }

    @Synchronized
    override fun reset() {
        val rng = Random.Default
        fillHe(weightArrs[0], sqrt(2f / (C_IN * 9f)), rng) // wStem
        weightArrs[1].fill(0f)

        for (b in 0 until NUM_BLOCKS) {
            val o = 2 + b * 8
            fillHe(weightArrs[o + 0], sqrt(2f / (C * 9f)), rng)        // conv1
            weightArrs[o + 1].fill(0f)
            fillHe(weightArrs[o + 2], sqrt(2f / (C * 9f)) * 0.5f, rng) // conv2 residual scaled
            weightArrs[o + 3].fill(0f)
            fillHe(weightArrs[o + 4], sqrt(2f / C.toFloat()), rng)     // seW1
            weightArrs[o + 5].fill(0f)
            fillHe(weightArrs[o + 6], sqrt(1f / SE_HID.toFloat()), rng) // seW2
            weightArrs[o + 7].fill(0f)
        }

        fillHe(weightArrs[26], sqrt(1f / C.toFloat()), rng) // wQ
        weightArrs[27].fill(0f)
        fillHe(weightArrs[28], sqrt(1f / C.toFloat()), rng) // wK
        weightArrs[29].fill(0f)
        weightArrs[30].fill(0f) // bFrom
        weightArrs[31].fill(0f) // bTo

        fillHe(weightArrs[32], sqrt(2f / C.toFloat()), rng) // wVConv
        weightArrs[33].fill(0f)
        fillHe(weightArrs[34], sqrt(2f / V_FLAT.toFloat()), rng) // wv1
        weightArrs[35].fill(0f)
        fillHe(weightArrs[36], sqrt(1f / V_HID.toFloat()), rng) // wv2
        weightArrs[37].fill(0f)

        for (k in 0 until NUM_W) {
            mArrs[k].fill(0f)
            vArrs[k].fill(0f)
            gradArrs[k].fill(0f)
        }
        stepCount = 0
        sessionSteps = 0
        weightsDirtyFromNative = false
        if (nativeHandle != 0L) {
            SeResNetProNative.syncWeightsToNative(nativeHandle, weightArrs, 0, true)
        }
    }

    private fun ensureKotlinSynced() {
        if (weightsDirtyFromNative && nativeHandle != 0L) {
            SeResNetProNative.syncWeightsFromNative(nativeHandle, weightArrs)
            weightsDirtyFromNative = false
        }
    }

    @Synchronized
    override fun setStepCountForLoad(steps: Int) {
        stepCount = steps
        sessionSteps = 0
        for (k in 0 until NUM_W) {
            mArrs[k].fill(0f)
            vArrs[k].fill(0f)
            gradArrs[k].fill(0f)
        }
        weightsDirtyFromNative = false
        if (nativeHandle != 0L) {
            SeResNetProNative.syncWeightsToNative(nativeHandle, weightArrs, steps, true)
        }
    }

    @Synchronized
    override fun getWeightArrays(): List<FloatArray> {
        ensureKotlinSynced()
        return weightArrs.toList()
    }

    @Synchronized
    override fun cloneForInference(): ChessNet {
        val copy = SeResNetProNet(mode, initWeights = false)
        if (nativeHandle != 0L && copy.nativeHandle != 0L) {
            SeResNetProNative.cloneState(nativeHandle, copy.nativeHandle)
            copy.stepCount = stepCount
            copy.weightsDirtyFromNative = true
            return copy
        }
        ensureKotlinSynced()
        for (k in 0 until NUM_W) {
            System.arraycopy(weightArrs[k], 0, copy.weightArrs[k], 0, WEIGHT_SIZES[k])
        }
        copy.setStepCountForLoad(stepCount)
        return copy
    }

    @Synchronized
    override fun toJsonString(): String {
        ensureKotlinSynced()
        val obj = JSONObject()
        obj.put("mode", mode.name)
        obj.put("stepCount", stepCount)
        for (k in 0 until NUM_W) {
            val ja = JSONArray()
            val arr = weightArrs[k]
            for (v in arr) ja.put(v.toDouble())
            obj.put(WEIGHT_KEYS[k], ja)
        }
        return obj.toString()
    }

    @Synchronized
    override fun fromJsonString(jsonStr: String) {
        val obj = JSONObject(jsonStr)
        val mName = obj.optString("mode", mode.name)
        if (mName != mode.name) {
            throw IllegalArgumentException("Expected mode ${mode.name}, got $mName")
        }
        val loadedSteps = obj.optInt("stepCount", 0)
        for (k in 0 until NUM_W) {
            val ja = obj.getJSONArray(WEIGHT_KEYS[k])
            if (ja.length() != WEIGHT_SIZES[k]) {
                throw IllegalArgumentException("Size mismatch for ${WEIGHT_KEYS[k]}: ${ja.length()} != ${WEIGHT_SIZES[k]}")
            }
            val arr = weightArrs[k]
            for (i in arr.indices) arr[i] = ja.getDouble(i).toFloat()
        }
        setStepCountForLoad(loadedSteps)
    }

    // ---- Pure Kotlin Compute Kernels (fallback when nativeHandle == 0L) ----

    private fun decodePlanes(active: IntArray, dst: FloatArray) {
        dst.fill(0f)
        val castlingBase = 12 * HW
        for (idx in active) {
            if (idx in 0 until castlingBase) {
                dst[idx] = 1f
            } else {
                val cPlane = 12 + (idx - castlingBase)
                if (cPlane in 12..15) {
                    val base = cPlane * HW
                    for (sq in 0 until HW) dst[base + sq] = 1f
                }
            }
        }
    }

    private fun padPlanes(src: FloatArray, ch: Int, padDst: FloatArray) {
        padDst.fill(0f)
        for (c in 0 until ch) {
            val sBase = c * HW
            val dBase = c * PAD_HW
            for (r in 0 until H) {
                System.arraycopy(src, sBase + r * W, padDst, dBase + (r + 1) * PAD_W + 1, W)
            }
        }
    }

    private fun conv3x3ForwardPadded(
        padIn: FloatArray, cIn: Int,
        w: FloatArray, b: FloatArray, cOut: Int,
        out: FloatArray, applyRelu: Boolean
    ) {
        for (co in 0 until cOut) {
            val outOff = co * HW
            val bias = b[co]
            for (sq in 0 until HW) out[outOff + sq] = bias

            val wCoOff = co * cIn * 9
            for (ci in 0 until cIn) {
                val pBase = ci * PAD_HW
                val wOff = wCoOff + ci * 9
                val w0 = w[wOff]; val w1 = w[wOff + 1]; val w2 = w[wOff + 2]
                val w3 = w[wOff + 3]; val w4 = w[wOff + 4]; val w5 = w[wOff + 5]
                val w6 = w[wOff + 6]; val w7 = w[wOff + 7]; val w8 = w[wOff + 8]

                var oIdx = outOff
                for (r in 0 until H) {
                    var p = pBase + (r + 1) * PAD_W + 1
                    for (c in 0 until W) {
                        out[oIdx++] +=
                            padIn[p - 11] * w0 + padIn[p - 10] * w1 + padIn[p - 9] * w2 +
                            padIn[p - 1] * w3 + padIn[p] * w4 + padIn[p + 1] * w5 +
                            padIn[p + 9] * w6 + padIn[p + 10] * w7 + padIn[p + 11] * w8
                        p++
                    }
                }
            }
            if (applyRelu) {
                for (sq in 0 until HW) {
                    if (out[outOff + sq] < 0f) out[outOff + sq] = 0f
                }
            }
        }
    }

    private fun conv3x3BackwardPadded(
        padIn: FloatArray, cIn: Int,
        w: FloatArray, cOut: Int,
        dOut: FloatArray, dIn: FloatArray,
        dPadTmp: FloatArray,
        gw: FloatArray, gb: FloatArray
    ) {
        dPadTmp.fill(0f)
        for (co in 0 until cOut) {
            val outOff = co * HW
            var bSum = 0f
            for (sq in 0 until HW) bSum += dOut[outOff + sq]
            gb[co] += bSum

            val wCoOff = co * cIn * 9
            for (ci in 0 until cIn) {
                val pBase = ci * PAD_HW
                val wOff = wCoOff + ci * 9
                val w0 = w[wOff]; val w1 = w[wOff + 1]; val w2 = w[wOff + 2]
                val w3 = w[wOff + 3]; val w4 = w[wOff + 4]; val w5 = w[wOff + 5]
                val w6 = w[wOff + 6]; val w7 = w[wOff + 7]; val w8 = w[wOff + 8]

                var gw0 = 0f; var gw1 = 0f; var gw2 = 0f
                var gw3 = 0f; var gw4 = 0f; var gw5 = 0f
                var gw6 = 0f; var gw7 = 0f; var gw8 = 0f

                var oIdx = outOff
                for (r in 0 until H) {
                    var p = pBase + (r + 1) * PAD_W + 1
                    for (c in 0 until W) {
                        val g = dOut[oIdx++]
                        if (g != 0f) {
                            gw0 += g * padIn[p - 11]; gw1 += g * padIn[p - 10]; gw2 += g * padIn[p - 9]
                            gw3 += g * padIn[p - 1];  gw4 += g * padIn[p];      gw5 += g * padIn[p + 1]
                            gw6 += g * padIn[p + 9];  gw7 += g * padIn[p + 10]; gw8 += g * padIn[p + 11]

                            dPadTmp[p - 11] += g * w0; dPadTmp[p - 10] += g * w1; dPadTmp[p - 9] += g * w2
                            dPadTmp[p - 1] += g * w3;  dPadTmp[p] += g * w4;      dPadTmp[p + 1] += g * w5
                            dPadTmp[p + 9] += g * w6;  dPadTmp[p + 10] += g * w7; dPadTmp[p + 11] += g * w8
                        }
                        p++
                    }
                }
                gw[wOff] += gw0; gw[wOff + 1] += gw1; gw[wOff + 2] += gw2
                gw[wOff + 3] += gw3; gw[wOff + 4] += gw4; gw[wOff + 5] += gw5
                gw[wOff + 6] += gw6; gw[wOff + 7] += gw7; gw[wOff + 8] += gw8
            }
        }

        for (ci in 0 until cIn) {
            val dOff = ci * HW
            val pBase = ci * PAD_HW
            for (r in 0 until H) {
                val pRow = pBase + (r + 1) * PAD_W + 1
                val dRow = dOff + r * W
                for (c in 0 until W) dIn[dRow + c] += dPadTmp[pRow + c]
            }
        }
    }

    private fun dot48(a: FloatArray, aOff: Int, b: FloatArray, bOff: Int): Float {
        var s = 0f
        for (d in 0 until DP) s += a[aOff + d] * b[bOff + d]
        return s
    }

    private fun forwardAll(activeIndices: IntArray) {
        decodePlanes(activeIndices, xBuf)
        padPlanes(xBuf, C_IN, padX)
        conv3x3ForwardPadded(padX, C_IN, weightArrs[0], weightArrs[1], C, x0Buf, applyRelu = true)

        var cur = x0Buf
        for (b in 0 until NUM_BLOCKS) {
            val bc = bCache[b]
            val o = 2 + b * 8
            System.arraycopy(cur, 0, bc.xIn, 0, C * HW)
            padPlanes(bc.xIn, C, bc.padIn)
            conv3x3ForwardPadded(bc.padIn, C, weightArrs[o + 0], weightArrs[o + 1], C, bc.xa, applyRelu = true)
            padPlanes(bc.xa, C, bc.padXa)
            conv3x3ForwardPadded(bc.padXa, C, weightArrs[o + 2], weightArrs[o + 3], C, bc.xb, applyRelu = false)

            for (c in 0 until C) {
                var s = 0f
                val off = c * HW
                for (sq in 0 until HW) s += bc.xb[off + sq]
                bc.pool[c] = s / HW
            }
            val seW1 = weightArrs[o + 4]
            val seB1 = weightArrs[o + 5]
            for (i in 0 until SE_HID) {
                var s = seB1[i]
                val wOff = i * C
                for (c in 0 until C) s += seW1[wOff + c] * bc.pool[c]
                bc.seH[i] = if (s > 0f) s else 0f
            }
            val seW2 = weightArrs[o + 6]
            val seB2 = weightArrs[o + 7]
            for (c in 0 until C) {
                var s = seB2[c]
                val wOff = c * SE_HID
                for (i in 0 until SE_HID) s += seW2[wOff + i] * bc.seH[i]
                s = s.coerceIn(-15f, 15f)
                val sc = 1f / (1f + exp(-s.toDouble()).toFloat())
                bc.seSig[c] = sc
                val cOff = c * HW
                for (sq in 0 until HW) {
                    val v = bc.xb[cOff + sq] * sc + bc.xIn[cOff + sq]
                    bc.xOut[cOff + sq] = if (v > 0f) v else 0f
                }
            }
            cur = bc.xOut
        }

        val towerOut = bCache[NUM_BLOCKS - 1].xOut

        // From-To Policy Q[64, DP], K[64, DP]
        val wQ = weightArrs[26]; val bQ = weightArrs[27]
        val wK = weightArrs[28]; val bK = weightArrs[29]
        for (sq in 0 until HW) {
            val rowOff = sq * DP
            for (d in 0 until DP) {
                var sqv = bQ[d]
                var skv = bK[d]
                val wOff = d * C
                for (c in 0 until C) {
                    val feat = towerOut[c * HW + sq]
                    sqv += wQ[wOff + c] * feat
                    skv += wK[wOff + c] * feat
                }
                qMat[rowOff + d] = sqv
                kMat[rowOff + d] = skv
            }
        }

        // WDL Value Head
        val wVC = weightArrs[32]; val bVC = weightArrs[33]
        for (vc in 0 until V_CH) {
            val vfOff = vc * HW
            val bias = bVC[vc]
            for (sq in 0 until HW) vFeatBuf[vfOff + sq] = bias
            val wOff = vc * C
            for (c in 0 until C) {
                val wt = wVC[wOff + c]
                val inOff = c * HW
                for (sq in 0 until HW) vFeatBuf[vfOff + sq] += towerOut[inOff + sq] * wt
            }
            for (sq in 0 until HW) if (vFeatBuf[vfOff + sq] < 0f) vFeatBuf[vfOff + sq] = 0f
        }

        val wv1 = weightArrs[34]; val bv1 = weightArrs[35]
        for (i in 0 until V_HID) {
            var s = bv1[i]
            val wOff = i * V_FLAT
            for (j in 0 until V_FLAT) s += wv1[wOff + j] * vFeatBuf[j]
            vhBuf[i] = if (s > 0f) s else 0f
        }

        val wv2 = weightArrs[36]; val bv2 = weightArrs[37]
        for (k in 0 until 3) {
            var s = bv2[k]
            val wOff = k * V_HID
            for (i in 0 until V_HID) s += wv2[wOff + i] * vhBuf[i]
            l3Buf[k] = s
        }
    }

    @Synchronized
    override fun evaluate(state: ChessState, legalActions: IntArray): EvalResult {
        val active = NeuralNet.encodeSparse(state)
        if (nativeHandle != 0L) {
            val out = SeResNetProNative.evaluate(nativeHandle, active, legalActions)
            return EvalResult(out[0], out.copyOfRange(1, out.size))
        }

        forwardAll(active)

        val mx3 = max(l3Buf[0], max(l3Buf[1], l3Buf[2]))
        val ew = exp((l3Buf[0] - mx3).toDouble()).toFloat()
        val ed = exp((l3Buf[1] - mx3).toDouble()).toFloat()
        val el = exp((l3Buf[2] - mx3).toDouble()).toFloat()
        val value = (ew - el) / (ew + ed + el)

        val priors = FloatArray(legalActions.size)
        if (legalActions.isNotEmpty()) {
            val bFrom = weightArrs[30]
            val bTo = weightArrs[31]
            var maxL = Float.NEGATIVE_INFINITY
            for (k in legalActions.indices) {
                val a = legalActions[k]
                var s = 0f
                if (a in 0 until HW * HW) {
                    val f = a / 64
                    val t = a % 64
                    val dot = dot48(qMat, f * DP, kMat, t * DP)
                    s = bFrom[f] + bTo[t] + dot * INV_SQRT_DP
                }
                priors[k] = s
                if (s > maxL) maxL = s
            }
            var sumExp = 0f
            for (k in priors.indices) {
                val e = exp((priors[k] - maxL).toDouble()).toFloat()
                priors[k] = e
                sumExp += e
            }
            if (sumExp > 0f) {
                val inv = 1f / sumExp
                for (k in priors.indices) priors[k] *= inv
            }
        }
        return EvalResult(value, priors)
    }

    @Synchronized
    override fun trainBatch(batch: List<TrainingSample>, lr: Float): LossResult {
        val bs = batch.size
        if (bs == 0) return LossResult(0f, 0f)

        if (nativeHandle != 0L) {
            var totalActive = 0
            var totalLegal = 0
            for (s in batch) {
                totalActive += s.activeIndices.size
                totalLegal += s.legalActions.size
            }
            val flatActive = IntArray(totalActive)
            val activeOffsets = IntArray(bs + 1)
            val flatLegal = IntArray(totalLegal)
            val legalOffsets = IntArray(bs + 1)
            val flatTargetPi = FloatArray(totalLegal)
            val targetZ = FloatArray(bs)

            var aPos = 0
            var lPos = 0
            for (i in 0 until bs) {
                val s = batch[i]
                activeOffsets[i] = aPos
                System.arraycopy(s.activeIndices, 0, flatActive, aPos, s.activeIndices.size)
                aPos += s.activeIndices.size

                legalOffsets[i] = lPos
                System.arraycopy(s.legalActions, 0, flatLegal, lPos, s.legalActions.size)
                System.arraycopy(s.targetPi, 0, flatTargetPi, lPos, s.legalActions.size)
                lPos += s.legalActions.size

                targetZ[i] = s.targetZ
            }
            activeOffsets[bs] = aPos
            legalOffsets[bs] = lPos

            val out = SeResNetProNative.trainBatch(
                nativeHandle, bs,
                flatActive, activeOffsets,
                flatLegal, legalOffsets,
                flatTargetPi, targetZ, lr
            )
            stepCount = out[2].toInt()
            weightsDirtyFromNative = true
            return LossResult(out[0], out[1])
        }

        for (k in 0 until NUM_W) gradArrs[k].fill(0f)
        val invB = 1f / bs.toFloat()
        var totalVLoss = 0f
        var totalPLoss = 0f

        for (sample in batch) {
            forwardAll(sample.activeIndices)
            val towerOut = bCache[NUM_BLOCKS - 1].xOut

            // 1. WDL Value Loss & Backward
            val z = sample.targetZ.coerceIn(-1f, 1f)
            val tw = if (z >= 0f) z else 0f
            val td = if (z >= 0f) (1f - z) else (1f + z)
            val tl = if (z >= 0f) 0f else -z
            val mx3 = max(l3Buf[0], max(l3Buf[1], l3Buf[2]))
            val ew = exp((l3Buf[0] - mx3).toDouble()).toFloat()
            val ed = exp((l3Buf[1] - mx3).toDouble()).toFloat()
            val el = exp((l3Buf[2] - mx3).toDouble()).toFloat()
            val s3 = ew + ed + el
            val pw = ew / s3
            val pd = ed / s3
            val pl = el / s3
            totalVLoss += -(
                tw * ln(max(1e-7f, pw).toDouble()).toFloat() +
                td * ln(max(1e-7f, pd).toDouble()).toFloat() +
                tl * ln(max(1e-7f, pl).toDouble()).toFloat()
            )
            val dl3 = floatArrayOf((pw - tw) * invB, (pd - td) * invB, (pl - tl) * invB)

            dvhBuf.fill(0f)
            val wv2 = weightArrs[36]; val gwv2 = gradArrs[36]; val gbv2 = gradArrs[37]
            for (k in 0 until 3) {
                val d = dl3[k]
                gbv2[k] += d
                val wOff = k * V_HID
                for (i in 0 until V_HID) {
                    gwv2[wOff + i] += d * vhBuf[i]
                    dvhBuf[i] += d * wv2[wOff + i]
                }
            }
            for (i in 0 until V_HID) if (vhBuf[i] <= 0f) dvhBuf[i] = 0f

            dvfBuf.fill(0f)
            val wv1 = weightArrs[34]; val gwv1 = gradArrs[34]; val gbv1 = gradArrs[35]
            for (i in 0 until V_HID) {
                val d = dvhBuf[i]
                if (d == 0f) continue
                gbv1[i] += d
                val wOff = i * V_FLAT
                for (j in 0 until V_FLAT) {
                    gwv1[wOff + j] += d * vFeatBuf[j]
                    dvfBuf[j] += d * wv1[wOff + j]
                }
            }

            dCurBuf.fill(0f)
            val wVC = weightArrs[32]; val gwVC = gradArrs[32]; val gbVC = gradArrs[33]
            for (vc in 0 until V_CH) {
                for (sq in 0 until HW) {
                    if (vFeatBuf[vc * HW + sq] <= 0f) continue
                    val d = dvfBuf[vc * HW + sq]
                    gbVC[vc] += d
                    val wOff = vc * C
                    for (c in 0 until C) {
                        gwVC[wOff + c] += d * towerOut[c * HW + sq]
                        dCurBuf[c * HW + sq] += d * wVC[wOff + c]
                    }
                }
            }

            // 2. From-To Policy Loss & Backward
            dqBuf.fill(0f)
            dkBuf.fill(0f)
            val legal = sample.legalActions
            val targetPi = sample.targetPi
            if (legal.isNotEmpty()) {
                if (pLogitsBuf.size < legal.size) pLogitsBuf = FloatArray(legal.size)
                val bFrom = weightArrs[30]; val bTo = weightArrs[31]
                var maxL = Float.NEGATIVE_INFINITY
                for (k in legal.indices) {
                    val a = legal[k]
                    val f = a / 64; val t = a % 64
                    val l = bFrom[f] + bTo[t] + dot48(qMat, f * DP, kMat, t * DP) * INV_SQRT_DP
                    pLogitsBuf[k] = l
                    if (l > maxL) maxL = l
                }
                var sumExp = 0f
                for (k in legal.indices) {
                    val e = exp((pLogitsBuf[k] - maxL).toDouble()).toFloat()
                    pLogitsBuf[k] = e
                    sumExp += e
                }
                val invSum = if (sumExp > 0f) 1f / sumExp else 1f
                val gbFrom = gradArrs[30]; val gbTo = gradArrs[31]
                for (k in legal.indices) {
                    val prob = pLogitsBuf[k] * invSum
                    val tp = targetPi[k]
                    if (tp > 0f) totalPLoss += -tp * ln(max(1e-7f, prob).toDouble()).toFloat()
                    val gL = (prob - tp) * invB
                    val a = legal[k]
                    val f = a / 64; val t = a % 64
                    gbFrom[f] += gL
                    gbTo[t] += gL
                    val gDot = gL * INV_SQRT_DP
                    val dqOff = f * DP
                    val dkOff = t * DP
                    for (d in 0 until DP) {
                        dqBuf[dqOff + d] += gDot * kMat[dkOff + d]
                        dkBuf[dkOff + d] += gDot * qMat[dqOff + d]
                    }
                }
            }
            val wQ = weightArrs[26]; val wK = weightArrs[28]
            val gwQ = gradArrs[26]; val gbQ = gradArrs[27]
            val gwK = gradArrs[28]; val gbK = gradArrs[29]
            for (sq in 0 until HW) {
                for (d in 0 until DP) {
                    val gdq = dqBuf[sq * DP + d]
                    val gdk = dkBuf[sq * DP + d]
                    gbQ[d] += gdq
                    gbK[d] += gdk
                    val wOff = d * C
                    for (c in 0 until C) {
                        val feat = towerOut[c * HW + sq]
                        gwQ[wOff + c] += gdq * feat
                        gwK[wOff + c] += gdk * feat
                        dCurBuf[c * HW + sq] += gdq * wQ[wOff + c] + gdk * wK[wOff + c]
                    }
                }
            }

            // 3. SE-ResBlocks Backward
            for (b in NUM_BLOCKS - 1 downTo 0) {
                val bc = bCache[b]
                val o = 2 + b * 8
                dNextBuf.fill(0f)
                dxbBuf.fill(0f)

                for (c in 0 until C) {
                    val sc = bc.seSig[c]
                    var dSc = 0f
                    val cOff = c * HW
                    for (sq in 0 until HW) {
                        if (bc.xOut[cOff + sq] <= 0f) continue
                        val dxo = dCurBuf[cOff + sq]
                        dNextBuf[cOff + sq] += dxo
                        dxbBuf[cOff + sq] += dxo * sc
                        dSc += dxo * bc.xb[cOff + sq]
                    }
                    dSeSigBuf[c] = dSc * sc * (1f - sc)
                }

                dSeHBuf.fill(0f)
                val seW2 = weightArrs[o + 6]
                val gSeW2 = gradArrs[o + 6]; val gSeB2 = gradArrs[o + 7]
                for (c in 0 until C) {
                    val ds = dSeSigBuf[c]
                    gSeB2[c] += ds
                    val wOff = c * SE_HID
                    for (i in 0 until SE_HID) {
                        gSeW2[wOff + i] += ds * bc.seH[i]
                        dSeHBuf[i] += ds * seW2[wOff + i]
                    }
                }

                dPoolBuf.fill(0f)
                val seW1 = weightArrs[o + 4]
                val gSeW1 = gradArrs[o + 4]; val gSeB1 = gradArrs[o + 5]
                for (i in 0 until SE_HID) {
                    if (bc.seH[i] <= 0f) continue
                    val dh = dSeHBuf[i]
                    gSeB1[i] += dh
                    val wOff = i * C
                    for (c in 0 until C) {
                        gSeW1[wOff + c] += dh * bc.pool[c]
                        dPoolBuf[c] += dh * seW1[wOff + c]
                    }
                }
                for (c in 0 until C) {
                    val dp = dPoolBuf[c] / HW
                    val cOff = c * HW
                    for (sq in 0 until HW) dxbBuf[cOff + sq] += dp
                }

                dxaBuf.fill(0f)
                conv3x3BackwardPadded(
                    bc.padXa, C, weightArrs[o + 2], C,
                    dxbBuf, dxaBuf, dPadBuf,
                    gradArrs[o + 2], gradArrs[o + 3]
                )
                for (i in dxaBuf.indices) if (bc.xa[i] <= 0f) dxaBuf[i] = 0f
                conv3x3BackwardPadded(
                    bc.padIn, C, weightArrs[o + 0], C,
                    dxaBuf, dNextBuf, dPadBuf,
                    gradArrs[o + 0], gradArrs[o + 1]
                )
                System.arraycopy(dNextBuf, 0, dCurBuf, 0, dCurBuf.size)
            }

            // 4. Stem Backward
            for (i in dCurBuf.indices) if (x0Buf[i] <= 0f) dCurBuf[i] = 0f
            dxDummyBuf.fill(0f)
            conv3x3BackwardPadded(
                padX, C_IN, weightArrs[0], C,
                dCurBuf, dxDummyBuf, dPadInDummy,
                gradArrs[0], gradArrs[1]
            )
        }

        stepCount++
        sessionSteps++
        val effLr = if (stepCount > sessionSteps && sessionSteps <= 64) {
            lr * (sessionSteps / 64f)
        } else {
            lr
        }
        val b1Corr = (1.0 - 0.9.pow(sessionSteps)).toFloat()
        val b2Corr = (1.0 - 0.999.pow(sessionSteps)).toFloat()

        for (k in 0 until NUM_W) {
            val wd = if (IS_WEIGHT[k]) 1e-4f else 0f
            adamUpdate(weightArrs[k], gradArrs[k], mArrs[k], vArrs[k], effLr, wd, b1Corr, b2Corr)
        }
        return LossResult(totalVLoss * invB, totalPLoss * invB)
    }

    private fun adamUpdate(
        w: FloatArray, gArr: FloatArray,
        m: FloatArray, v: FloatArray,
        lr: Float, wd: Float,
        b1Corr: Float, b2Corr: Float
    ) {
        for (i in w.indices) {
            var g = gArr[i]
            if (wd > 0f) g += wd * w[i]
            if (g > 1f) g = 1f else if (g < -1f) g = -1f
            m[i] = 0.9f * m[i] + 0.1f * g
            v[i] = 0.999f * v[i] + 0.001f * g * g
            val mHat = m[i] / b1Corr
            val vHat = v[i] / b2Corr
            w[i] -= lr * mHat / (sqrt(vHat) + 1e-8f)
        }
    }
}

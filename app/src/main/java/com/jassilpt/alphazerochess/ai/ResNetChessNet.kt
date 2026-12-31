package com.jassilpt.alphazerochess.ai

import com.jassilpt.alphazerochess.engine.BoardMode
import com.jassilpt.alphazerochess.engine.ChessState
import org.json.JSONArray
import org.json.JSONObject
import java.util.Random
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Mobile-optimized Mini-ResNet (CNN) for 8x8 Chess:
 * - Spatial 3x3 convolutions natively learn ranks, files, diagonals, and knight forks across all 64 squares.
 * - Architecture:
 *     Input (16 x 8 x 8) -> Stem Conv3x3 (16->32, ReLU)
 *     -> ResBlock 1 (Conv3x3 32->32 + ReLU + Conv3x3 32->32 + Skip + ReLU)
 *     -> ResBlock 2 (Conv3x3 32->32 + ReLU + Conv3x3 32->32 + Skip + ReLU)
 *     -> Policy Head: Conv1x1 (32->8, ReLU) -> Linear (512 -> 4096 masked to legal moves)
 *     -> Value Head:  Conv1x1 (32->4, ReLU) -> Linear (256 -> 64, ReLU) -> Linear (64 -> 1, tanh)
 */
class ResNetChessNet(override val mode: BoardMode = BoardMode.STANDARD_8X8_RESNET) : ChessNet {
    companion object {
        const val C_IN = 16
        const val C = 32
        const val H = 8
        const val W = 8
        const val HW = 64
        const val P_CH = 8
        const val P_FLAT = P_CH * HW // 512
        const val V_CH = 4
        const val V_FLAT = V_CH * HW // 256
        const val V_HID = 64
        const val POL_DIM = 4096
    }

    override var stepCount: Int = 0
        private set

    override fun setStepCountForLoad(steps: Int) {
        stepCount = steps
    }

    private val rng = Random()

    // Stem
    lateinit var wStem: FloatArray; lateinit var bStem: FloatArray
    // ResBlock 1
    lateinit var w1a: FloatArray; lateinit var b1a: FloatArray
    lateinit var w1b: FloatArray; lateinit var b1b: FloatArray
    // ResBlock 2
    lateinit var w2a: FloatArray; lateinit var b2a: FloatArray
    lateinit var w2b: FloatArray; lateinit var b2b: FloatArray
    // Policy Head
    lateinit var wPConv: FloatArray; lateinit var bPConv: FloatArray
    lateinit var wp: FloatArray; lateinit var bp: FloatArray
    // Value Head
    lateinit var wVConv: FloatArray; lateinit var bVConv: FloatArray
    lateinit var wv1: FloatArray; lateinit var bv1: FloatArray
    lateinit var wv2: FloatArray; lateinit var bv2: FloatArray

    // Adam momentums
    private lateinit var mArrs: List<FloatArray>
    private lateinit var vArrs: List<FloatArray>

    init {
        reset()
    }

    private fun initArr(size: Int, std: Float): FloatArray {
        val a = FloatArray(size)
        for (i in a.indices) a[i] = (rng.nextGaussian() * std).toFloat()
        return a
    }

    @Synchronized
    override fun reset() {
        stepCount = 0
        wStem = initArr(C * C_IN * 9, sqrt(2.0 / (C_IN * 9)).toFloat())
        bStem = FloatArray(C)

        val resStd = sqrt(2.0 / (C * 9)).toFloat()
        w1a = initArr(C * C * 9, resStd); b1a = FloatArray(C)
        w1b = initArr(C * C * 9, resStd * 0.5f); b1b = FloatArray(C)
        w2a = initArr(C * C * 9, resStd); b2a = FloatArray(C)
        w2b = initArr(C * C * 9, resStd * 0.5f); b2b = FloatArray(C)

        wPConv = initArr(P_CH * C, sqrt(2.0 / C).toFloat())
        bPConv = FloatArray(P_CH)
        wp = initArr(POL_DIM * P_FLAT, 0.03f)
        bp = FloatArray(POL_DIM)

        wVConv = initArr(V_CH * C, sqrt(2.0 / C).toFloat())
        bVConv = FloatArray(V_CH)
        wv1 = initArr(V_HID * V_FLAT, sqrt(2.0 / V_FLAT).toFloat())
        bv1 = FloatArray(V_HID)
        wv2 = initArr(V_HID, 0.04f)
        bv2 = FloatArray(1)

        val weights = getWeightArrays()
        mArrs = weights.map { FloatArray(it.size) }
        vArrs = weights.map { FloatArray(it.size) }
    }

    override fun getWeightArrays(): List<FloatArray> = listOf(
        wStem, bStem,
        w1a, b1a, w1b, b1b,
        w2a, b2a, w2b, b2b,
        wPConv, bPConv, wp, bp,
        wVConv, bVConv, wv1, bv1, wv2, bv2
    )

    private fun decodePlanes(activeIndices: IntArray, dst: FloatArray) {
        dst.fill(0f)
        val castlingBase = 12 * HW
        for (idx in activeIndices) {
            if (idx < castlingBase) {
                dst[idx] = 1f
            } else {
                val cPlane = 12 + (idx - castlingBase)
                if (cPlane in 12..15) {
                    val off = cPlane * HW
                    for (sq in 0 until HW) dst[off + sq] = 1f
                }
            }
        }
    }

    private fun conv3x3Forward(
        inp: FloatArray, cIn: Int,
        w: FloatArray, b: FloatArray, cOut: Int,
        out: FloatArray, applyRelu: Boolean
    ) {
        for (co in 0 until cOut) {
            val outOff = co * HW
            val bias = b[co]
            for (sq in 0 until HW) out[outOff + sq] = bias
            val wCoOff = co * cIn * 9
            for (ci in 0 until cIn) {
                val inOff = ci * HW
                val wOff = wCoOff + ci * 9
                for (r in 0 until H) {
                    for (c in 0 until W) {
                        var sum = 0f
                        for (ky in -1..1) {
                            val nr = r + ky
                            if (nr < 0 || nr >= H) continue
                            val rowIn = inOff + nr * W
                            val wRow = wOff + (ky + 1) * 3
                            for (kx in -1..1) {
                                val nc = c + kx
                                if (nc < 0 || nc >= W) continue
                                sum += inp[rowIn + nc] * w[wRow + (kx + 1)]
                            }
                        }
                        out[outOff + r * W + c] += sum
                    }
                }
            }
            if (applyRelu) {
                for (sq in 0 until HW) {
                    val v = out[outOff + sq]
                    if (v < 0f) out[outOff + sq] = 0f
                }
            }
        }
    }

    private fun conv3x3Backward(
        inp: FloatArray, cIn: Int,
        w: FloatArray, cOut: Int,
        dOut: FloatArray, dIn: FloatArray,
        gw: FloatArray, gb: FloatArray
    ) {
        for (co in 0 until cOut) {
            val outOff = co * HW
            var bSum = 0f
            for (sq in 0 until HW) bSum += dOut[outOff + sq]
            gb[co] += bSum

            val wCoOff = co * cIn * 9
            for (ci in 0 until cIn) {
                val inOff = ci * HW
                val wOff = wCoOff + ci * 9
                for (r in 0 until H) {
                    for (c in 0 until W) {
                        val gradOut = dOut[outOff + r * W + c]
                        if (gradOut == 0f) continue
                        for (ky in -1..1) {
                            val nr = r + ky
                            if (nr < 0 || nr >= H) continue
                            val rowIn = inOff + nr * W
                            val wRow = wOff + (ky + 1) * 3
                            for (kx in -1..1) {
                                val nc = c + kx
                                if (nc < 0 || nc >= W) continue
                                val inIdx = rowIn + nc
                                val wIdx = wRow + (kx + 1)
                                gw[wIdx] += gradOut * inp[inIdx]
                                dIn[inIdx] += gradOut * w[wIdx]
                            }
                        }
                    }
                }
            }
        }
    }

    private fun conv1x1Forward(
        inp: FloatArray, cIn: Int,
        w: FloatArray, b: FloatArray, cOut: Int,
        out: FloatArray
    ) {
        for (co in 0 until cOut) {
            val outOff = co * HW
            val bias = b[co]
            for (sq in 0 until HW) out[outOff + sq] = bias
            val wOff = co * cIn
            for (ci in 0 until cIn) {
                val wt = w[wOff + ci]
                val inOff = ci * HW
                for (sq in 0 until HW) {
                    out[outOff + sq] += inp[inOff + sq] * wt
                }
            }
            for (sq in 0 until HW) {
                if (out[outOff + sq] < 0f) out[outOff + sq] = 0f
            }
        }
    }

    private fun conv1x1Backward(
        inp: FloatArray, cIn: Int,
        w: FloatArray, cOut: Int,
        dOut: FloatArray, dIn: FloatArray,
        gw: FloatArray, gb: FloatArray
    ) {
        for (co in 0 until cOut) {
            val outOff = co * HW
            var bSum = 0f
            for (sq in 0 until HW) bSum += dOut[outOff + sq]
            gb[co] += bSum
            val wOff = co * cIn
            for (ci in 0 until cIn) {
                val wt = w[wOff + ci]
                val inOff = ci * HW
                var gSum = 0f
                for (sq in 0 until HW) {
                    val go = dOut[outOff + sq]
                    if (go != 0f) {
                        gSum += go * inp[inOff + sq]
                        dIn[inOff + sq] += go * wt
                    }
                }
                gw[wOff + ci] += gSum
            }
        }
    }

    @Synchronized
    override fun evaluate(state: ChessState, legalActions: IntArray): EvalResult {
        val x = FloatArray(C_IN * HW)
        decodePlanes(NeuralNet.encodeSparse(state), x)

        val x0 = FloatArray(C * HW)
        conv3x3Forward(x, C_IN, wStem, bStem, C, x0, applyRelu = true)

        val x1a = FloatArray(C * HW)
        conv3x3Forward(x0, C, w1a, b1a, C, x1a, applyRelu = true)
        val x1 = FloatArray(C * HW)
        conv3x3Forward(x1a, C, w1b, b1b, C, x1, applyRelu = false)
        for (i in x1.indices) {
            val s = x1[i] + x0[i]
            x1[i] = if (s > 0f) s else 0f
        }

        val x2a = FloatArray(C * HW)
        conv3x3Forward(x1, C, w2a, b2a, C, x2a, applyRelu = true)
        val x2 = FloatArray(C * HW)
        conv3x3Forward(x2a, C, w2b, b2b, C, x2, applyRelu = false)
        for (i in x2.indices) {
            val s = x2[i] + x1[i]
            x2[i] = if (s > 0f) s else 0f
        }

        // Value Head
        val vFeat = FloatArray(V_FLAT)
        conv1x1Forward(x2, C, wVConv, bVConv, V_CH, vFeat)
        val vh = FloatArray(V_HID)
        for (i in 0 until V_HID) {
            var s = bv1[i]
            val off = i * V_FLAT
            for (j in 0 until V_FLAT) {
                val v = vFeat[j]
                if (v != 0f) s += wv1[off + j] * v
            }
            vh[i] = if (s > 0f) s else 0f
        }
        var vLogit = bv2[0]
        for (j in 0 until V_HID) vLogit += wv2[j] * vh[j]
        val value = tanh(vLogit.toDouble()).toFloat()

        // Policy Head
        val priors = FloatArray(legalActions.size)
        if (legalActions.isNotEmpty()) {
            val pFeat = FloatArray(P_FLAT)
            conv1x1Forward(x2, C, wPConv, bPConv, P_CH, pFeat)
            var maxL = Float.NEGATIVE_INFINITY
            for (k in legalActions.indices) {
                val a = legalActions[k]
                var s = bp[a]
                val off = a * P_FLAT
                for (j in 0 until P_FLAT) {
                    val v = pFeat[j]
                    if (v != 0f) s += wp[off + j] * v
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
            val inv = 1f / (if (sumExp > 0f) sumExp else 1f)
            for (k in priors.indices) priors[k] *= inv
        }

        return EvalResult(value, priors)
    }

    @Synchronized
    override fun trainBatch(batch: List<TrainingSample>, lr: Float): LossResult {
        val bs = batch.size
        if (bs == 0) return LossResult(0f, 0f)

        val gwStem = FloatArray(wStem.size); val gbStem = FloatArray(bStem.size)
        val gw1a = FloatArray(w1a.size); val gb1a = FloatArray(b1a.size)
        val gw1b = FloatArray(w1b.size); val gb1b = FloatArray(b1b.size)
        val gw2a = FloatArray(w2a.size); val gb2a = FloatArray(b2a.size)
        val gw2b = FloatArray(w2b.size); val gb2b = FloatArray(b2b.size)
        val gwPConv = FloatArray(wPConv.size); val gbPConv = FloatArray(bPConv.size)
        val gwp = FloatArray(wp.size); val gbp = FloatArray(bp.size)
        val gwVConv = FloatArray(wVConv.size); val gbVConv = FloatArray(bVConv.size)
        val gwv1 = FloatArray(wv1.size); val gbv1 = FloatArray(bv1.size)
        val gwv2 = FloatArray(wv2.size); val gbv2 = FloatArray(1)

        var totalVLoss = 0f
        var totalPLoss = 0f

        val x = FloatArray(C_IN * HW)
        val x0 = FloatArray(C * HW)
        val x1a = FloatArray(C * HW)
        val x1 = FloatArray(C * HW)
        val x2a = FloatArray(C * HW)
        val x2 = FloatArray(C * HW)
        val pFeat = FloatArray(P_FLAT)
        val vFeat = FloatArray(V_FLAT)
        val vh = FloatArray(V_HID)

        val dvh = FloatArray(V_HID)
        val dvFeat = FloatArray(V_FLAT)
        val dpFeat = FloatArray(P_FLAT)
        val dx2 = FloatArray(C * HW)
        val dx2b = FloatArray(C * HW)
        val dx2a = FloatArray(C * HW)
        val dx1 = FloatArray(C * HW)
        val dx1b = FloatArray(C * HW)
        val dx1a = FloatArray(C * HW)
        val dx0 = FloatArray(C * HW)
        val dxDummy = FloatArray(C_IN * HW)

        for (sample in batch) {
            decodePlanes(sample.activeIndices, x)

            // Forward trunk
            conv3x3Forward(x, C_IN, wStem, bStem, C, x0, applyRelu = true)
            conv3x3Forward(x0, C, w1a, b1a, C, x1a, applyRelu = true)
            conv3x3Forward(x1a, C, w1b, b1b, C, x1, applyRelu = false)
            for (i in x1.indices) {
                val s = x1[i] + x0[i]
                x1[i] = if (s > 0f) s else 0f
            }
            conv3x3Forward(x1, C, w2a, b2a, C, x2a, applyRelu = true)
            conv3x3Forward(x2a, C, w2b, b2b, C, x2, applyRelu = false)
            for (i in x2.indices) {
                val s = x2[i] + x1[i]
                x2[i] = if (s > 0f) s else 0f
            }

            // Value forward
            conv1x1Forward(x2, C, wVConv, bVConv, V_CH, vFeat)
            for (i in 0 until V_HID) {
                var s = bv1[i]
                val off = i * V_FLAT
                for (j in 0 until V_FLAT) {
                    val v = vFeat[j]
                    if (v != 0f) s += wv1[off + j] * v
                }
                vh[i] = if (s > 0f) s else 0f
            }
            var vLogit = bv2[0]
            for (j in 0 until V_HID) vLogit += wv2[j] * vh[j]
            val vPred = tanh(vLogit.toDouble()).toFloat()
            val vErr = vPred - sample.targetZ
            totalVLoss += vErr * vErr

            // Value backward
            val dvLogit = (2f * vErr * (1f - vPred * vPred)) / bs
            gbv2[0] += dvLogit
            dvh.fill(0f)
            for (j in 0 until V_HID) {
                gwv2[j] += dvLogit * vh[j]
                if (vh[j] > 0f) dvh[j] = dvLogit * wv2[j]
            }
            dvFeat.fill(0f)
            for (i in 0 until V_HID) {
                val dv = dvh[i]
                if (dv == 0f) continue
                gbv1[i] += dv
                val off = i * V_FLAT
                for (j in 0 until V_FLAT) {
                    gwv1[off + j] += dv * vFeat[j]
                    if (vFeat[j] > 0f) dvFeat[j] += dv * wv1[off + j]
                }
            }
            dx2.fill(0f)
            conv1x1Backward(x2, C, wVConv, V_CH, dvFeat, dx2, gwVConv, gbVConv)

            // Policy forward & backward
            val legal = sample.legalActions
            val pi = sample.targetPi
            if (legal.isNotEmpty()) {
                conv1x1Forward(x2, C, wPConv, bPConv, P_CH, pFeat)
                val pLogits = FloatArray(legal.size)
                var maxL = Float.NEGATIVE_INFINITY
                for (k in legal.indices) {
                    val a = legal[k]
                    var s = bp[a]
                    val off = a * P_FLAT
                    for (j in 0 until P_FLAT) {
                        val v = pFeat[j]
                        if (v != 0f) s += wp[off + j] * v
                    }
                    pLogits[k] = s
                    if (s > maxL) maxL = s
                }
                var sumExp = 0f
                for (k in pLogits.indices) {
                    val e = exp((pLogits[k] - maxL).toDouble()).toFloat()
                    pLogits[k] = e
                    sumExp += e
                }
                val invSum = 1f / (if (sumExp > 0f) sumExp else 1f)
                dpFeat.fill(0f)
                for (k in legal.indices) {
                    val p = pLogits[k] * invSum
                    if (pi[k] > 0f) totalPLoss -= pi[k] * ln((p + 1e-8f).toDouble()).toFloat()
                    val dLogit = (p - pi[k]) / bs
                    val a = legal[k]
                    gbp[a] += dLogit
                    val off = a * P_FLAT
                    for (j in 0 until P_FLAT) {
                        gwp[off + j] += dLogit * pFeat[j]
                        if (pFeat[j] > 0f) dpFeat[j] += dLogit * wp[off + j]
                    }
                }
                conv1x1Backward(x2, C, wPConv, P_CH, dpFeat, dx2, gwPConv, gbPConv)
            }

            // Backward ResBlock 2
            for (i in dx2b.indices) {
                dx2b[i] = if (x2[i] > 0f) dx2[i] else 0f
            }
            dx1.fill(0f)
            System.arraycopy(dx2b, 0, dx1, 0, dx1.size) // Skip connection gradient
            dx2a.fill(0f)
            conv3x3Backward(x2a, C, w2b, C, dx2b, dx2a, gw2b, gb2b)
            for (i in dx2a.indices) if (x2a[i] <= 0f) dx2a[i] = 0f
            conv3x3Backward(x1, C, w2a, C, dx2a, dx1, gw2a, gb2a)

            // Backward ResBlock 1
            for (i in dx1b.indices) {
                dx1b[i] = if (x1[i] > 0f) dx1[i] else 0f
            }
            dx0.fill(0f)
            System.arraycopy(dx1b, 0, dx0, 0, dx0.size) // Skip connection gradient
            dx1a.fill(0f)
            conv3x3Backward(x1a, C, w1b, C, dx1b, dx1a, gw1b, gb1b)
            for (i in dx1a.indices) if (x1a[i] <= 0f) dx1a[i] = 0f
            conv3x3Backward(x0, C, w1a, C, dx1a, dx0, gw1a, gb1a)

            // Backward Stem
            for (i in dx0.indices) if (x0[i] <= 0f) dx0[i] = 0f
            dxDummy.fill(0f)
            conv3x3Backward(x, C_IN, wStem, C, dx0, dxDummy, gwStem, gbStem)
        }

        stepCount++
        val b1Corr = 1f - 0.9.pow(stepCount).toFloat()
        val b2Corr = 1f - 0.999.pow(stepCount).toFloat()

        val grads = listOf(
            gwStem, gbStem,
            gw1a, gb1a, gw1b, gb1b,
            gw2a, gb2a, gw2b, gb2b,
            gwPConv, gbPConv, gwp, gbp,
            gwVConv, gbVConv, gwv1, gbv1, gwv2, gbv2
        )
        val weights = getWeightArrays()
        val isWeight = listOf(
            true, false, true, false, true, false, true, false, true, false,
            true, false, true, false, true, false, true, false, true, false
        )
        for (k in weights.indices) {
            adamUpdate(weights[k], grads[k], mArrs[k], vArrs[k], lr, if (isWeight[k]) 1e-4f else 0f, b1Corr, b2Corr)
        }

        return LossResult(totalVLoss / bs, totalPLoss / bs)
    }

    private fun adamUpdate(
        w: FloatArray, gArr: FloatArray, m: FloatArray, v: FloatArray,
        lr: Float, wd: Float, b1Corr: Float, b2Corr: Float
    ) {
        for (i in w.indices) {
            var g = gArr[i]
            if (wd > 0f) g += wd * w[i]
            if (g > 1f) g = 1f else if (g < -1f) g = -1f
            m[i] = 0.9f * m[i] + 0.1f * g
            v[i] = 0.999f * v[i] + 0.001f * g * g
            val mHat = m[i] / b1Corr
            val vHat = v[i] / b2Corr
            w[i] -= lr * mHat / (sqrt(vHat.toDouble()).toFloat() + 1e-8f)
        }
    }

    @Synchronized
    override fun cloneForInference(): ChessNet {
        val copy = ResNetChessNet(mode)
        copy.stepCount = stepCount
        val src = getWeightArrays()
        val dst = copy.getWeightArrays()
        for (i in src.indices) {
            System.arraycopy(src[i], 0, dst[i], 0, src[i].size)
        }
        return copy
    }

    @Synchronized
    override fun toJsonString(): String {
        val obj = JSONObject()
        obj.put("mode", mode.name)
        obj.put("stepCount", stepCount)
        val keys = arrayOf(
            "wStem", "bStem", "w1a", "b1a", "w1b", "b1b", "w2a", "b2a", "w2b", "b2b",
            "wPConv", "bPConv", "wp", "bp", "wVConv", "bVConv", "wv1", "bv1", "wv2", "bv2"
        )
        val arrs = getWeightArrays()
        for (i in keys.indices) {
            val ja = JSONArray()
            for (v in arrs[i]) ja.put(v.toDouble())
            obj.put(keys[i], ja)
        }
        return obj.toString()
    }

    @Synchronized
    override fun fromJsonString(jsonStr: String) {
        val obj = JSONObject(jsonStr)
        val mName = obj.optString("mode", mode.name)
        require(mName == mode.name) { "Model mode mismatch: expected ${mode.name}, got $mName" }
        reset()
        stepCount = obj.optInt("stepCount", 0)
        val keys = arrayOf(
            "wStem", "bStem", "w1a", "b1a", "w1b", "b1b", "w2a", "b2a", "w2b", "b2b",
            "wPConv", "bPConv", "wp", "bp", "wVConv", "bVConv", "wv1", "bv1", "wv2", "bv2"
        )
        val arrs = getWeightArrays()
        for (i in keys.indices) {
            val ja = obj.getJSONArray(keys[i])
            val dst = arrs[i]
            val n = minOf(ja.length(), dst.size)
            for (j in 0 until n) dst[j] = ja.getDouble(j).toFloat()
        }
    }
}

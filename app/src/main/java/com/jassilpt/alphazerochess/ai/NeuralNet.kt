package com.jassilpt.alphazerochess.ai

import com.jassilpt.alphazerochess.engine.BoardMode
import com.jassilpt.alphazerochess.engine.ChessEngine
import com.jassilpt.alphazerochess.engine.ChessState
import org.json.JSONArray
import org.json.JSONObject
import java.util.Random
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.sqrt
import kotlin.math.tanh

data class TrainingSample(
    val activeIndices: IntArray,
    val legalActions: IntArray,
    val targetPi: FloatArray,
    val targetZ: Float
)

data class EvalResult(
    val value: Float,
    val priors: FloatArray
)

data class LossResult(
    val valLoss: Float,
    val polLoss: Float
)

interface ChessNet {
    val mode: BoardMode
    val stepCount: Int
    fun setStepCountForLoad(steps: Int)
    fun reset()
    fun evaluate(state: ChessState, legalActions: IntArray): EvalResult
    fun trainBatch(batch: List<TrainingSample>, lr: Float = 0.0015f): LossResult
    fun cloneForInference(): ChessNet
    fun getWeightArrays(): List<FloatArray>
    fun toJsonString(): String
    fun fromJsonString(jsonStr: String)
}

class NeuralNet(override val mode: BoardMode) : ChessNet {
    val inDim = mode.nnInputSize
    val h1Dim = if (mode == BoardMode.MINI_5X5) 128 else 192
    val h2Dim = if (mode == BoardMode.MINI_5X5) 96 else 128
    val polDim = mode.numActions
    val valDim = if (mode == BoardMode.MINI_5X5) 32 else 48

    override var stepCount: Int = 0
        private set

    private var sessionSteps: Int = 0

    override fun setStepCountForLoad(steps: Int) {
        stepCount = steps
        sessionSteps = 0
    }

    private val rng = Random()

    lateinit var w1: FloatArray
    lateinit var b1: FloatArray
    lateinit var w2: FloatArray
    lateinit var b2: FloatArray
    lateinit var wp: FloatArray
    lateinit var bp: FloatArray
    lateinit var wv1: FloatArray
    lateinit var bv1: FloatArray
    lateinit var wv2: FloatArray
    lateinit var bv2: FloatArray

    // Adam momentums
    private lateinit var mw1: FloatArray; private lateinit var vw1: FloatArray
    private lateinit var mb1: FloatArray; private lateinit var vb1: FloatArray
    private lateinit var mw2: FloatArray; private lateinit var vw2: FloatArray
    private lateinit var mb2: FloatArray; private lateinit var vb2: FloatArray
    private lateinit var mwp: FloatArray; private lateinit var vwp: FloatArray
    private lateinit var mbp: FloatArray; private lateinit var vbp: FloatArray
    private lateinit var mwv1: FloatArray; private lateinit var vwv1: FloatArray
    private lateinit var mbv1: FloatArray; private lateinit var vbv1: FloatArray
    private lateinit var mwv2: FloatArray; private lateinit var vwv2: FloatArray
    private lateinit var mbv2: FloatArray; private lateinit var vbv2: FloatArray

    init {
        reset()
    }

    @Synchronized
    override fun reset() {
        stepCount = 0
        sessionSteps = 0
        w1 = initWeights(h1Dim * inDim, sqrt(2.0 / inDim).toFloat())
        b1 = FloatArray(h1Dim)
        w2 = initWeights(h2Dim * h1Dim, sqrt(2.0 / h1Dim).toFloat())
        b2 = FloatArray(h2Dim)
        wp = initWeights(polDim * h2Dim, 0.04f)
        bp = FloatArray(polDim)
        wv1 = initWeights(valDim * h2Dim, sqrt(2.0 / h2Dim).toFloat())
        bv1 = FloatArray(valDim)
        wv2 = initWeights(valDim, 0.04f)
        bv2 = FloatArray(1)

        mw1 = FloatArray(w1.size); vw1 = FloatArray(w1.size)
        mb1 = FloatArray(b1.size); vb1 = FloatArray(b1.size)
        mw2 = FloatArray(w2.size); vw2 = FloatArray(w2.size)
        mb2 = FloatArray(b2.size); vb2 = FloatArray(b2.size)
        mwp = FloatArray(wp.size); vwp = FloatArray(wp.size)
        mbp = FloatArray(bp.size); vbp = FloatArray(bp.size)
        mwv1 = FloatArray(wv1.size); vwv1 = FloatArray(wv1.size)
        mbv1 = FloatArray(bv1.size); vbv1 = FloatArray(bv1.size)
        mwv2 = FloatArray(wv2.size); vwv2 = FloatArray(wv2.size)
        mbv2 = FloatArray(bv2.size); vbv2 = FloatArray(bv2.size)
    }

    private fun initWeights(size: Int, std: Float): FloatArray {
        val arr = FloatArray(size)
        for (i in arr.indices) {
            arr[i] = (rng.nextGaussian() * std).toFloat()
        }
        return arr
    }

    companion object {
        fun encodeSparse(state: ChessState): IntArray {
            val size = state.mode.size
            val numSq = state.mode.numSquares
            val turn = state.turn
            val active = ArrayList<Int>(36)

            for (sq in state.board.indices) {
                val p = state.board[sq]
                if (p == 0) continue
                val isMine = (p * turn > 0)
                val type = abs(p) - 1
                val plane = (if (isMine) 0 else 6) + type
                val cSq = if (turn == 1) sq else ChessEngine.flipSquare(sq, size)
                active.add(plane * numSq + cSq)
            }

            if (state.mode.isStandard8x8) {
                val base = 12 * numSq
                val cr = state.castlingRights
                if (turn == 1) {
                    if ((cr and 1) != 0) active.add(base)
                    if ((cr and 2) != 0) active.add(base + 1)
                    if ((cr and 4) != 0) active.add(base + 2)
                    if ((cr and 8) != 0) active.add(base + 3)
                } else {
                    if ((cr and 4) != 0) active.add(base)
                    if ((cr and 8) != 0) active.add(base + 1)
                    if ((cr and 1) != 0) active.add(base + 2)
                    if ((cr and 2) != 0) active.add(base + 3)
                }
            }
            return active.toIntArray()
        }
    }

    @Synchronized
    override fun evaluate(state: ChessState, legalActions: IntArray): EvalResult {
        val active = encodeSparse(state)
        val h1 = FloatArray(h1Dim)
        for (i in 0 until h1Dim) {
            var s = b1[i]
            val off = i * inDim
            for (idx in active) s += w1[off + idx]
            h1[i] = if (s > 0f) s else 0f
        }

        val h2 = FloatArray(h2Dim)
        for (i in 0 until h2Dim) {
            var s = b2[i]
            val off = i * h1Dim
            for (j in 0 until h1Dim) {
                val v = h1[j]
                if (v != 0f) s += w2[off + j] * v
            }
            h2[i] = if (s > 0f) s else 0f
        }

        val vh = FloatArray(valDim)
        for (i in 0 until valDim) {
            var s = bv1[i]
            val off = i * h2Dim
            for (j in 0 until h2Dim) s += wv1[off + j] * h2[j]
            vh[i] = if (s > 0f) s else 0f
        }
        var vLogit = bv2[0]
        for (j in 0 until valDim) vLogit += wv2[j] * vh[j]
        val value = tanh(vLogit.toDouble()).toFloat()

        val priors = FloatArray(legalActions.size)
        if (legalActions.isNotEmpty()) {
            var maxL = Float.NEGATIVE_INFINITY
            for (k in legalActions.indices) {
                val a = legalActions[k]
                var s = bp[a]
                val off = a * h2Dim
                for (j in 0 until h2Dim) s += wp[off + j] * h2[j]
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

        val gw1 = FloatArray(w1.size); val gb1 = FloatArray(b1.size)
        val gw2 = FloatArray(w2.size); val gb2 = FloatArray(b2.size)
        val gwp = FloatArray(wp.size); val gbp = FloatArray(bp.size)
        val gwv1 = FloatArray(wv1.size); val gbv1 = FloatArray(bv1.size)
        val gwv2 = FloatArray(wv2.size); val gbv2 = FloatArray(1)

        var totalVLoss = 0f
        var totalPLoss = 0f

        val h1 = FloatArray(h1Dim)
        val h2 = FloatArray(h2Dim)
        val vh = FloatArray(valDim)
        val dh2 = FloatArray(h2Dim)
        val dh1 = FloatArray(h1Dim)
        val dvh = FloatArray(valDim)

        for (sample in batch) {
            val active = sample.activeIndices
            val legal = sample.legalActions
            val pi = sample.targetPi
            val z = sample.targetZ

            for (i in 0 until h1Dim) {
                var s = b1[i]
                val off = i * inDim
                for (idx in active) s += w1[off + idx]
                h1[i] = if (s > 0f) s else 0f
            }

            for (i in 0 until h2Dim) {
                var s = b2[i]
                val off = i * h1Dim
                for (j in 0 until h1Dim) {
                    val v = h1[j]
                    if (v != 0f) s += w2[off + j] * v
                }
                h2[i] = if (s > 0f) s else 0f
            }

            for (i in 0 until valDim) {
                var s = bv1[i]
                val off = i * h2Dim
                for (j in 0 until h2Dim) s += wv1[off + j] * h2[j]
                vh[i] = if (s > 0f) s else 0f
            }
            var vLogit = bv2[0]
            for (j in 0 until valDim) vLogit += wv2[j] * vh[j]
            val vPred = tanh(vLogit.toDouble()).toFloat()

            val vErr = vPred - z
            totalVLoss += vErr * vErr

            val dvLogit = (2f * vErr * (1f - vPred * vPred)) / bs
            gbv2[0] += dvLogit
            dvh.fill(0f)
            for (j in 0 until valDim) {
                gwv2[j] += dvLogit * vh[j]
                if (vh[j] > 0f) dvh[j] = dvLogit * wv2[j]
            }

            dh2.fill(0f)
            for (i in 0 until valDim) {
                val dv = dvh[i]
                if (dv == 0f) continue
                gbv1[i] += dv
                val off = i * h2Dim
                for (j in 0 until h2Dim) {
                    gwv1[off + j] += dv * h2[j]
                    dh2[j] += dv * wv1[off + j]
                }
            }

            val lCount = legal.size
            if (lCount > 0) {
                val pLogits = FloatArray(lCount)
                var maxL = Float.NEGATIVE_INFINITY
                for (k in 0 until lCount) {
                    val a = legal[k]
                    var s = bp[a]
                    val off = a * h2Dim
                    for (j in 0 until h2Dim) s += wp[off + j] * h2[j]
                    pLogits[k] = s
                    if (s > maxL) maxL = s
                }
                var sumExp = 0f
                for (k in 0 until lCount) {
                    val e = exp((pLogits[k] - maxL).toDouble()).toFloat()
                    pLogits[k] = e
                    sumExp += e
                }
                val invSum = 1f / (if (sumExp > 0f) sumExp else 1f)
                for (k in 0 until lCount) {
                    val p = pLogits[k] * invSum
                    if (pi[k] > 0f) totalPLoss -= pi[k] * ln((p + 1e-8f).toDouble()).toFloat()
                    val dLogit = (p - pi[k]) / bs
                    val a = legal[k]
                    gbp[a] += dLogit
                    val off = a * h2Dim
                    for (j in 0 until h2Dim) {
                        gwp[off + j] += dLogit * h2[j]
                        dh2[j] += dLogit * wp[off + j]
                    }
                }
            }

            dh1.fill(0f)
            for (i in 0 until h2Dim) {
                if (h2[i] <= 0f) continue
                val d2 = dh2[i]
                gb2[i] += d2
                val off = i * h1Dim
                for (j in 0 until h1Dim) {
                    gw2[off + j] += d2 * h1[j]
                    dh1[j] += d2 * w2[off + j]
                }
            }

            for (i in 0 until h1Dim) {
                if (h1[i] <= 0f) continue
                val d1 = dh1[i]
                gb1[i] += d1
                val off = i * inDim
                for (idx in active) gw1[off + idx] += d1
            }
        }

        stepCount++
        sessionSteps++
        val effLr = if (stepCount > sessionSteps && sessionSteps <= 64) {
            lr * (sessionSteps / 64f)
        } else {
            lr
        }
        val b1Corr = 1f - 0.9.pow(sessionSteps).toFloat()
        val b2Corr = 1f - 0.999.pow(sessionSteps).toFloat()

        adamUpdate(w1, gw1, mw1, vw1, effLr, 1e-4f, b1Corr, b2Corr)
        adamUpdate(b1, gb1, mb1, vb1, effLr, 0f, b1Corr, b2Corr)
        adamUpdate(w2, gw2, mw2, vw2, effLr, 1e-4f, b1Corr, b2Corr)
        adamUpdate(b2, gb2, mb2, vb2, effLr, 0f, b1Corr, b2Corr)
        adamUpdate(wp, gwp, mwp, vwp, effLr, 1e-4f, b1Corr, b2Corr)
        adamUpdate(bp, gbp, mbp, vbp, effLr, 0f, b1Corr, b2Corr)
        adamUpdate(wv1, gwv1, mwv1, vwv1, effLr, 1e-4f, b1Corr, b2Corr)
        adamUpdate(bv1, gbv1, mbv1, vbv1, effLr, 0f, b1Corr, b2Corr)
        adamUpdate(wv2, gwv2, mwv2, vwv2, effLr, 1e-4f, b1Corr, b2Corr)
        adamUpdate(bv2, gbv2, mbv2, vbv2, effLr, 0f, b1Corr, b2Corr)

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

    override fun getWeightArrays(): List<FloatArray> =
        listOf(w1, b1, w2, b2, wp, bp, wv1, bv1, wv2, bv2)

    @Synchronized
    override fun cloneForInference(): ChessNet {
        val copy = NeuralNet(mode)
        copy.stepCount = stepCount
        copy.w1 = w1.copyOf(); copy.b1 = b1.copyOf()
        copy.w2 = w2.copyOf(); copy.b2 = b2.copyOf()
        copy.wp = wp.copyOf(); copy.bp = bp.copyOf()
        copy.wv1 = wv1.copyOf(); copy.bv1 = bv1.copyOf()
        copy.wv2 = wv2.copyOf(); copy.bv2 = bv2.copyOf()
        return copy
    }

    @Synchronized
    override fun toJsonString(): String {
        val obj = JSONObject()
        obj.put("mode", mode.name)
        obj.put("stepCount", stepCount)
        obj.put("w1", floatArrToJson(w1))
        obj.put("b1", floatArrToJson(b1))
        obj.put("w2", floatArrToJson(w2))
        obj.put("b2", floatArrToJson(b2))
        obj.put("wp", floatArrToJson(wp))
        obj.put("bp", floatArrToJson(bp))
        obj.put("wv1", floatArrToJson(wv1))
        obj.put("bv1", floatArrToJson(bv1))
        obj.put("wv2", floatArrToJson(wv2))
        obj.put("bv2", floatArrToJson(bv2))
        return obj.toString()
    }

    @Synchronized
    override fun fromJsonString(jsonStr: String) {
        val obj = JSONObject(jsonStr)
        val mName = obj.optString("mode", mode.name)
        require(mName == mode.name) { "Model mode mismatch: expected ${mode.name}, got $mName" }
        reset()
        stepCount = obj.optInt("stepCount", 0)
        jsonToFloatArr(obj.getJSONArray("w1"), w1)
        jsonToFloatArr(obj.getJSONArray("b1"), b1)
        jsonToFloatArr(obj.getJSONArray("w2"), w2)
        jsonToFloatArr(obj.getJSONArray("b2"), b2)
        jsonToFloatArr(obj.getJSONArray("wp"), wp)
        jsonToFloatArr(obj.getJSONArray("bp"), bp)
        jsonToFloatArr(obj.getJSONArray("wv1"), wv1)
        jsonToFloatArr(obj.getJSONArray("bv1"), bv1)
        jsonToFloatArr(obj.getJSONArray("wv2"), wv2)
        jsonToFloatArr(obj.getJSONArray("bv2"), bv2)
    }

    private fun floatArrToJson(arr: FloatArray): JSONArray {
        val ja = JSONArray()
        for (v in arr) ja.put(v.toDouble())
        return ja
    }

    private fun jsonToFloatArr(ja: JSONArray, dst: FloatArray) {
        val n = minOf(ja.length(), dst.size)
        for (i in 0 until n) dst[i] = ja.getDouble(i).toFloat()
    }
}

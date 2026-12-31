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
 * - Uses 10x10 zero-padded unrolled 3x3 kernels, pre-allocated scratch buffers (zero per-call GC),
 *   and sparse Adam updates on touched policy actions for smooth mobile training.
 * - Architecture:
 *     Input (16 x 8 x 8) -> Stem Conv3x3 (16->20, ReLU)
 *     -> ResBlock 1 (Conv3x3 20->20 + ReLU + Conv3x3 20->20 + Skip + ReLU)
 *     -> ResBlock 2 (Conv3x3 20->20 + ReLU + Conv3x3 20->20 + Skip + ReLU)
 *     -> Policy Head: Conv1x1 (20->4, ReLU) -> Linear (256 -> 4096 masked to legal moves)
 *     -> Value Head:  Conv1x1 (20->2, ReLU) -> Linear (128 -> 48, ReLU) -> Linear (48 -> 1, tanh)
 */
class ResNetChessNet(override val mode: BoardMode = BoardMode.STANDARD_8X8_RESNET) : ChessNet {
    companion object {
        const val C_IN = 16
        const val C = 20
        const val H = 8
        const val W = 8
        const val HW = 64
        const val PAD_W = 10
        const val PAD_HW = 100
        const val P_CH = 4
        const val P_FLAT = P_CH * HW // 256
        const val V_CH = 2
        const val V_FLAT = V_CH * HW // 128
        const val V_HID = 48
        const val POL_DIM = 4096
    }

    override var stepCount: Int = 0
        private set

    private var sessionSteps: Int = 0
    private var nativeHandle: Long = 0L
    private var weightsDirtyFromNative: Boolean = false

    @Synchronized
    override fun setStepCountForLoad(steps: Int) {
        stepCount = steps
        sessionSteps = 0
        weightsDirtyFromNative = false
        if (nativeHandle != 0L) {
            ResNetNative.syncWeightsToNative(nativeHandle, rawWeightArrays().toTypedArray(), steps, true)
        }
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
    private val actionSteps = IntArray(POL_DIM)

    // Pre-allocated forward & backward scratch buffers (guarded by @Synchronized)
    private val padX = FloatArray(C_IN * PAD_HW)
    private val padX0 = FloatArray(C * PAD_HW)
    private val padX1a = FloatArray(C * PAD_HW)
    private val padX1 = FloatArray(C * PAD_HW)
    private val padX2a = FloatArray(C * PAD_HW)

    private val xBuf = FloatArray(C_IN * HW)
    private val x0Buf = FloatArray(C * HW)
    private val x1aBuf = FloatArray(C * HW)
    private val x1Buf = FloatArray(C * HW)
    private val x2aBuf = FloatArray(C * HW)
    private val x2Buf = FloatArray(C * HW)
    private val pFeatBuf = FloatArray(P_FLAT)
    private val vFeatBuf = FloatArray(V_FLAT)
    private val vhBuf = FloatArray(V_HID)

    private val dPadBuf = FloatArray(C * PAD_HW)
    private val dPadInDummy = FloatArray(C_IN * PAD_HW)
    private val dvhBuf = FloatArray(V_HID)
    private val dvFeatBuf = FloatArray(V_FLAT)
    private val dpFeatBuf = FloatArray(P_FLAT)
    private val dx2Buf = FloatArray(C * HW)
    private val dx2bBuf = FloatArray(C * HW)
    private val dx2aBuf = FloatArray(C * HW)
    private val dx1Buf = FloatArray(C * HW)
    private val dx1bBuf = FloatArray(C * HW)
    private val dx1aBuf = FloatArray(C * HW)
    private val dx0Buf = FloatArray(C * HW)
    private val dxDummyBuf = FloatArray(C_IN * HW)
    private val pLogitsBuf = FloatArray(256)

    // Pre-allocated gradient buffers
    private lateinit var gradArrs: List<FloatArray>
    private val touchedActionFlags = BooleanArray(POL_DIM)
    private val touchedActionList = IntArray(POL_DIM)

    init {
        reset()
        if (ResNetNative.isAvailable) {
            nativeHandle = ResNetNative.createHandle()
            ResNetNative.track(this, nativeHandle)
            ResNetNative.syncWeightsToNative(nativeHandle, rawWeightArrays().toTypedArray(), 0, true)
        }
    }

    private fun initArr(size: Int, std: Float): FloatArray {
        val a = FloatArray(size)
        for (i in a.indices) a[i] = (rng.nextGaussian() * std).toFloat()
        return a
    }

    @Synchronized
    override fun reset() {
        stepCount = 0
        sessionSteps = 0
        weightsDirtyFromNative = false
        actionSteps.fill(0)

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

        val weights = rawWeightArrays()
        mArrs = weights.map { FloatArray(it.size) }
        vArrs = weights.map { FloatArray(it.size) }
        gradArrs = weights.map { FloatArray(it.size) }

        if (nativeHandle != 0L) {
            ResNetNative.syncWeightsToNative(nativeHandle, weights.toTypedArray(), 0, true)
        }
    }

    private fun rawWeightArrays(): List<FloatArray> = listOf(
        wStem, bStem,
        w1a, b1a, w1b, b1b,
        w2a, b2a, w2b, b2b,
        wPConv, bPConv, wp, bp,
        wVConv, bVConv, wv1, bv1, wv2, bv2
    )

    @Synchronized
    override fun getWeightArrays(): List<FloatArray> {
        val raw = rawWeightArrays()
        if (nativeHandle != 0L && weightsDirtyFromNative) {
            ResNetNative.syncWeightsFromNative(nativeHandle, raw.toTypedArray())
            weightsDirtyFromNative = false
        }
        return raw
    }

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

    private fun padPlanes(src: FloatArray, ch: Int, padDst: FloatArray) {
        padDst.fill(0f)
        for (c in 0 until ch) {
            val sOff = c * HW
            val pOff = c * PAD_HW
            for (r in 0 until H) {
                System.arraycopy(src, sOff + r * W, padDst, pOff + (r + 1) * PAD_W + 1, W)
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
                    val v = out[outOff + sq]
                    if (v < 0f) out[outOff + sq] = 0f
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

        // Accumulate inner 8x8 from dPadTmp into dIn
        for (ci in 0 until cIn) {
            val dOff = ci * HW
            val pBase = ci * PAD_HW
            for (r in 0 until H) {
                val pRow = pBase + (r + 1) * PAD_W + 1
                val dRow = dOff + r * W
                for (c in 0 until W) {
                    dIn[dRow + c] += dPadTmp[pRow + c]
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
        val active = NeuralNet.encodeSparse(state)
        if (nativeHandle != 0L) {
            val out = ResNetNative.evaluate(nativeHandle, active, legalActions)
            return EvalResult(out[0], out.copyOfRange(1, out.size))
        }
        decodePlanes(active, xBuf)

        padPlanes(xBuf, C_IN, padX)
        conv3x3ForwardPadded(padX, C_IN, wStem, bStem, C, x0Buf, applyRelu = true)

        padPlanes(x0Buf, C, padX0)
        conv3x3ForwardPadded(padX0, C, w1a, b1a, C, x1aBuf, applyRelu = true)
        padPlanes(x1aBuf, C, padX1a)
        conv3x3ForwardPadded(padX1a, C, w1b, b1b, C, x1Buf, applyRelu = false)
        for (i in x1Buf.indices) {
            val s = x1Buf[i] + x0Buf[i]
            x1Buf[i] = if (s > 0f) s else 0f
        }

        padPlanes(x1Buf, C, padX1)
        conv3x3ForwardPadded(padX1, C, w2a, b2a, C, x2aBuf, applyRelu = true)
        padPlanes(x2aBuf, C, padX2a)
        conv3x3ForwardPadded(padX2a, C, w2b, b2b, C, x2Buf, applyRelu = false)
        for (i in x2Buf.indices) {
            val s = x2Buf[i] + x1Buf[i]
            x2Buf[i] = if (s > 0f) s else 0f
        }

        // Value Head
        conv1x1Forward(x2Buf, C, wVConv, bVConv, V_CH, vFeatBuf)
        for (i in 0 until V_HID) {
            var s = bv1[i]
            val off = i * V_FLAT
            for (j in 0 until V_FLAT) {
                val v = vFeatBuf[j]
                if (v != 0f) s += wv1[off + j] * v
            }
            vhBuf[i] = if (s > 0f) s else 0f
        }
        var vLogit = bv2[0]
        for (j in 0 until V_HID) vLogit += wv2[j] * vhBuf[j]
        val value = tanh(vLogit.toDouble()).toFloat()

        // Policy Head
        val priors = FloatArray(legalActions.size)
        if (legalActions.isNotEmpty()) {
            conv1x1Forward(x2Buf, C, wPConv, bPConv, P_CH, pFeatBuf)
            var maxL = Float.NEGATIVE_INFINITY
            for (k in legalActions.indices) {
                val a = legalActions[k]
                var s = bp[a]
                val off = a * P_FLAT
                for (j in 0 until P_FLAT) {
                    val v = pFeatBuf[j]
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

            val out = ResNetNative.trainBatch(
                nativeHandle, bs,
                flatActive, activeOffsets,
                flatLegal, legalOffsets,
                flatTargetPi, targetZ, lr
            )
            stepCount = out[2].toInt()
            weightsDirtyFromNative = true
            return LossResult(out[0], out[1])
        }

        // Zero dense gradient buffers (indices 12 & 13 are wp & bp, cleared sparsely via touchedActionList)
        for (k in gradArrs.indices) {
            if (k != 12 && k != 13) gradArrs[k].fill(0f)
        }
        val gwStem = gradArrs[0]; val gbStem = gradArrs[1]
        val gw1a = gradArrs[2]; val gb1a = gradArrs[3]
        val gw1b = gradArrs[4]; val gb1b = gradArrs[5]
        val gw2a = gradArrs[6]; val gb2a = gradArrs[7]
        val gw2b = gradArrs[8]; val gb2b = gradArrs[9]
        val gwPConv = gradArrs[10]; val gbPConv = gradArrs[11]
        val gwp = gradArrs[12]; val gbp = gradArrs[13]
        val gwVConv = gradArrs[14]; val gbVConv = gradArrs[15]
        val gwv1 = gradArrs[16]; val gbv1 = gradArrs[17]
        val gwv2 = gradArrs[18]; val gbv2 = gradArrs[19]

        var touchedCount = 0
        var totalVLoss = 0f
        var totalPLoss = 0f

        for (sample in batch) {
            decodePlanes(sample.activeIndices, xBuf)

            // Forward trunk
            padPlanes(xBuf, C_IN, padX)
            conv3x3ForwardPadded(padX, C_IN, wStem, bStem, C, x0Buf, applyRelu = true)

            padPlanes(x0Buf, C, padX0)
            conv3x3ForwardPadded(padX0, C, w1a, b1a, C, x1aBuf, applyRelu = true)
            padPlanes(x1aBuf, C, padX1a)
            conv3x3ForwardPadded(padX1a, C, w1b, b1b, C, x1Buf, applyRelu = false)
            for (i in x1Buf.indices) {
                val s = x1Buf[i] + x0Buf[i]
                x1Buf[i] = if (s > 0f) s else 0f
            }

            padPlanes(x1Buf, C, padX1)
            conv3x3ForwardPadded(padX1, C, w2a, b2a, C, x2aBuf, applyRelu = true)
            padPlanes(x2aBuf, C, padX2a)
            conv3x3ForwardPadded(padX2a, C, w2b, b2b, C, x2Buf, applyRelu = false)
            for (i in x2Buf.indices) {
                val s = x2Buf[i] + x1Buf[i]
                x2Buf[i] = if (s > 0f) s else 0f
            }

            // Value forward
            conv1x1Forward(x2Buf, C, wVConv, bVConv, V_CH, vFeatBuf)
            for (i in 0 until V_HID) {
                var s = bv1[i]
                val off = i * V_FLAT
                for (j in 0 until V_FLAT) {
                    val v = vFeatBuf[j]
                    if (v != 0f) s += wv1[off + j] * v
                }
                vhBuf[i] = if (s > 0f) s else 0f
            }
            var vLogit = bv2[0]
            for (j in 0 until V_HID) vLogit += wv2[j] * vhBuf[j]
            val vPred = tanh(vLogit.toDouble()).toFloat()
            val vErr = vPred - sample.targetZ
            totalVLoss += vErr * vErr

            // Value backward
            val dvLogit = (2f * vErr * (1f - vPred * vPred)) / bs
            gbv2[0] += dvLogit
            dvhBuf.fill(0f)
            for (j in 0 until V_HID) {
                gwv2[j] += dvLogit * vhBuf[j]
                if (vhBuf[j] > 0f) dvhBuf[j] = dvLogit * wv2[j]
            }
            dvFeatBuf.fill(0f)
            for (i in 0 until V_HID) {
                val dv = dvhBuf[i]
                if (dv == 0f) continue
                gbv1[i] += dv
                val off = i * V_FLAT
                for (j in 0 until V_FLAT) {
                    gwv1[off + j] += dv * vFeatBuf[j]
                    if (vFeatBuf[j] > 0f) dvFeatBuf[j] += dv * wv1[off + j]
                }
            }
            dx2Buf.fill(0f)
            conv1x1Backward(x2Buf, C, wVConv, V_CH, dvFeatBuf, dx2Buf, gwVConv, gbVConv)

            // Policy forward & backward
            val legal = sample.legalActions
            val pi = sample.targetPi
            if (legal.isNotEmpty()) {
                conv1x1Forward(x2Buf, C, wPConv, bPConv, P_CH, pFeatBuf)
                val pLogits = if (legal.size <= pLogitsBuf.size) pLogitsBuf else FloatArray(legal.size)
                var maxL = Float.NEGATIVE_INFINITY
                for (k in legal.indices) {
                    val a = legal[k]
                    var s = bp[a]
                    val off = a * P_FLAT
                    for (j in 0 until P_FLAT) {
                        val v = pFeatBuf[j]
                        if (v != 0f) s += wp[off + j] * v
                    }
                    pLogits[k] = s
                    if (s > maxL) maxL = s
                }
                var sumExp = 0f
                for (k in legal.indices) {
                    val e = exp((pLogits[k] - maxL).toDouble()).toFloat()
                    pLogits[k] = e
                    sumExp += e
                }
                val invSum = 1f / (if (sumExp > 0f) sumExp else 1f)
                dpFeatBuf.fill(0f)
                for (k in legal.indices) {
                    val p = pLogits[k] * invSum
                    if (pi[k] > 0f) totalPLoss -= pi[k] * ln((p + 1e-8f).toDouble()).toFloat()
                    val dLogit = (p - pi[k]) / bs
                    val a = legal[k]
                    if (!touchedActionFlags[a]) {
                        touchedActionFlags[a] = true
                        touchedActionList[touchedCount++] = a
                    }
                    gbp[a] += dLogit
                    val off = a * P_FLAT
                    for (j in 0 until P_FLAT) {
                        val pf = pFeatBuf[j]
                        if (pf != 0f) {
                            gwp[off + j] += dLogit * pf
                            dpFeatBuf[j] += dLogit * wp[off + j]
                        }
                    }
                }
                conv1x1Backward(x2Buf, C, wPConv, P_CH, dpFeatBuf, dx2Buf, gwPConv, gbPConv)
            }

            // Backward ResBlock 2
            for (i in dx2bBuf.indices) {
                dx2bBuf[i] = if (x2Buf[i] > 0f) dx2Buf[i] else 0f
            }
            System.arraycopy(dx2bBuf, 0, dx1Buf, 0, dx1Buf.size) // Skip connection gradient
            dx2aBuf.fill(0f)
            conv3x3BackwardPadded(padX2a, C, w2b, C, dx2bBuf, dx2aBuf, dPadBuf, gw2b, gb2b)
            for (i in dx2aBuf.indices) if (x2aBuf[i] <= 0f) dx2aBuf[i] = 0f
            conv3x3BackwardPadded(padX1, C, w2a, C, dx2aBuf, dx1Buf, dPadBuf, gw2a, gb2a)

            // Backward ResBlock 1
            for (i in dx1bBuf.indices) {
                dx1bBuf[i] = if (x1Buf[i] > 0f) dx1Buf[i] else 0f
            }
            System.arraycopy(dx1bBuf, 0, dx0Buf, 0, dx0Buf.size) // Skip connection gradient
            dx1aBuf.fill(0f)
            conv3x3BackwardPadded(padX1a, C, w1b, C, dx1bBuf, dx1aBuf, dPadBuf, gw1b, gb1b)
            for (i in dx1aBuf.indices) if (x1aBuf[i] <= 0f) dx1aBuf[i] = 0f
            conv3x3BackwardPadded(padX0, C, w1a, C, dx1aBuf, dx0Buf, dPadBuf, gw1a, gb1a)

            // Backward Stem
            for (i in dx0Buf.indices) if (x0Buf[i] <= 0f) dx0Buf[i] = 0f
            dxDummyBuf.fill(0f)
            conv3x3BackwardPadded(padX, C_IN, wStem, C, dx0Buf, dxDummyBuf, dPadInDummy, gwStem, gbStem)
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

        val weights = getWeightArrays()
        val isWeight = booleanArrayOf(
            true, false, true, false, true, false, true, false, true, false,
            true, false, true, false, true, false, true, false, true, false
        )
        for (k in weights.indices) {
            if (k == 12 || k == 13) continue // Sparse Adam on wp & bp below
            adamUpdate(weights[k], gradArrs[k], mArrs[k], vArrs[k], effLr, if (isWeight[k]) 1e-4f else 0f, b1Corr, b2Corr)
        }

        // Sparse Adam update for touched policy head actions & immediate gradient cleanup
        val mWp = mArrs[12]; val vWp = vArrs[12]
        val mBp = mArrs[13]; val vBp = vArrs[13]
        for (idx in 0 until touchedCount) {
            val a = touchedActionList[idx]
            val aStep = ++actionSteps[a]
            val ab1 = 1f - 0.9.pow(aStep).toFloat()
            val ab2 = 1f - 0.999.pow(aStep).toFloat()

            var gbVal = gbp[a]
            if (gbVal > 1f) gbVal = 1f else if (gbVal < -1f) gbVal = -1f
            mBp[a] = 0.9f * mBp[a] + 0.1f * gbVal
            vBp[a] = 0.999f * vBp[a] + 0.001f * gbVal * gbVal
            bp[a] -= effLr * (mBp[a] / ab1) / (sqrt((vBp[a] / ab2).toDouble()).toFloat() + 1e-8f)
            gbp[a] = 0f

            val off = a * P_FLAT
            for (j in 0 until P_FLAT) {
                val pIdx = off + j
                var gwVal = gwp[pIdx] + 1e-4f * wp[pIdx]
                if (gwVal > 1f) gwVal = 1f else if (gwVal < -1f) gwVal = -1f
                mWp[pIdx] = 0.9f * mWp[pIdx] + 0.1f * gwVal
                vWp[pIdx] = 0.999f * vWp[pIdx] + 0.001f * gwVal * gwVal
                wp[pIdx] -= effLr * (mWp[pIdx] / ab1) / (sqrt((vWp[pIdx] / ab2).toDouble()).toFloat() + 1e-8f)
                gwp[pIdx] = 0f
            }
            touchedActionFlags[a] = false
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
        if (nativeHandle != 0L && copy.nativeHandle != 0L) {
            ResNetNative.cloneState(nativeHandle, copy.nativeHandle)
            copy.stepCount = stepCount
            copy.weightsDirtyFromNative = true
            return copy
        }
        copy.stepCount = stepCount
        val src = getWeightArrays()
        val dst = copy.rawWeightArrays()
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
        val loadedSteps = obj.optInt("stepCount", 0)
        val keys = arrayOf(
            "wStem", "bStem", "w1a", "b1a", "w1b", "b1b", "w2a", "b2a", "w2b", "b2b",
            "wPConv", "bPConv", "wp", "bp", "wVConv", "bVConv", "wv1", "bv1", "wv2", "bv2"
        )
        val arrs = rawWeightArrays()
        for (i in keys.indices) {
            val ja = obj.getJSONArray(keys[i])
            val dst = arrs[i]
            require(ja.length() == dst.size) {
                "Incompatible weight shape for ${keys[i]}: expected ${dst.size}, got ${ja.length()}"
            }
            for (j in 0 until dst.size) dst[j] = ja.getDouble(j).toFloat()
        }
        setStepCountForLoad(loadedSteps)
    }
}

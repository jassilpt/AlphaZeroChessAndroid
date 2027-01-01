package com.jassilpt.alphazerochess

import com.jassilpt.alphazerochess.ai.MCTS
import com.jassilpt.alphazerochess.ai.NeuralNet
import com.jassilpt.alphazerochess.ai.ResNetChessNet
import com.jassilpt.alphazerochess.ai.ResNetNative
import com.jassilpt.alphazerochess.ai.TrainingSample
import com.jassilpt.alphazerochess.engine.BoardMode
import com.jassilpt.alphazerochess.engine.ChessEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ChessEngineTest {
    @Test
    fun initialMoveCountsAreCorrect() {
        val s5 = ChessEngine.createInitialState(BoardMode.MINI_5X5)
        val m5 = ChessEngine.generateLegalMoves(s5)
        // 5 pawns (1 step each) + 1 knight (2 moves) = 7 legal moves
        assertEquals(7, m5.size)

        val s8 = ChessEngine.createInitialState(BoardMode.STANDARD_8X8)
        val m8 = ChessEngine.generateLegalMoves(s8)
        // 8 pawns * 2 + 2 knights * 2 = 20 legal moves
        assertEquals(20, m8.size)

        val sResNet = ChessEngine.createInitialState(BoardMode.STANDARD_8X8_RESNET)
        val mResNet = ChessEngine.generateLegalMoves(sResNet)
        assertEquals(20, mResNet.size)
    }

    @Test
    fun mctsAndNeuralNetRunCleanlyOnAllModes() {
        for (mode in BoardMode.entries) {
            val nn = if (mode == BoardMode.STANDARD_8X8_RESNET) {
                ResNetChessNet(mode)
            } else {
                NeuralNet(mode)
            }
            val state = ChessEngine.createInitialState(mode)
            val res = MCTS.search(nn, state, iterations = 10, addDirichletNoise = true)
            assertNotNull(res.bestMove)
            assertTrue(res.thoughts.isNotEmpty())
            val evalRes = MCTS.search(nn, state, iterations = 10, addDirichletNoise = false)
            assertNotNull(evalRes.bestMove)
            assertTrue(evalRes.thoughts.isNotEmpty())
        }
    }

    @Test
    fun resNetTrainAndCloneWorkCleanly() {
        if (System.getProperty("native.lib.enabled") == "true") {
            assertTrue("Expected native JNI library to load on CI", ResNetNative.isAvailable)
        }
        val net = ResNetChessNet(BoardMode.STANDARD_8X8_RESNET)
        val state = ChessEngine.createInitialState(BoardMode.STANDARD_8X8_RESNET)
        val moves = ChessEngine.generateLegalMoves(state)
        val res = MCTS.search(net, state, iterations = 8, addDirichletNoise = true)
        val legalActions = moves.map { ChessEngine.moveToAction(it, state.turn, state.mode) }.toIntArray()
        val sample = TrainingSample(
            activeIndices = NeuralNet.encodeSparse(state),
            legalActions = legalActions,
            targetPi = res.pi,
            targetZ = 0.25f
        )
        val loss1 = net.trainBatch(listOf(sample, sample), lr = 0.001f)
        val loss2 = net.trainBatch(listOf(sample, sample), lr = 0.001f)
        assertTrue(!loss1.valLoss.isNaN() && !loss1.polLoss.isNaN())
        assertTrue(!loss2.valLoss.isNaN() && !loss2.polLoss.isNaN())
        assertEquals(2, net.stepCount)
        assertEquals(20, net.getWeightArrays().size)

        val cloned = net.cloneForInference()
        assertEquals(2, cloned.stepCount)
        val evalOrig = net.evaluate(state, legalActions)
        val evalClone = cloned.evaluate(state, legalActions)
        assertEquals(evalOrig.value, evalClone.value, 1e-4f)
        assertEquals(1f, evalOrig.priors.sum(), 1e-3f)
    }

    private fun maxAbsDelta(a: FloatArray, b: FloatArray): Float {
        var maxD = 0f
        for (i in a.indices) {
            val d = kotlin.math.abs(a[i] - b[i])
            if (d > maxD) maxD = d
        }
        return maxD
    }

    @Test
    fun postRestartAdamHasNoWeightShock() {
        val state = ChessEngine.createInitialState(BoardMode.STANDARD_8X8_RESNET)
        val moves = ChessEngine.generateLegalMoves(state)
        val legalActions = moves.map { ChessEngine.moveToAction(it, state.turn, state.mode) }.toIntArray()
        val pi = FloatArray(legalActions.size) { 1f / legalActions.size }
        val sample = TrainingSample(NeuralNet.encodeSparse(state), legalActions, pi, 0.5f)

        val resNet = ResNetChessNet(BoardMode.STANDARD_8X8_RESNET)
        resNet.setStepCountForLoad(50000)
        val beforeRes = resNet.getWeightArrays()[0].copyOf()
        resNet.trainBatch(listOf(sample, sample), lr = 0.0005f)
        val afterRes = resNet.getWeightArrays()[0]
        val maxDeltaRes = maxAbsDelta(beforeRes, afterRes)
        assertTrue("ResNet post-restart max weight delta too large: $maxDeltaRes", maxDeltaRes < 0.0005f)
        assertEquals(50001, resNet.stepCount)

        val mlp = NeuralNet(BoardMode.STANDARD_8X8)
        mlp.setStepCountForLoad(50000)
        val beforeMlp = mlp.getWeightArrays()[0].copyOf()
        mlp.trainBatch(listOf(sample, sample), lr = 0.0005f)
        val afterMlp = mlp.getWeightArrays()[0]
        val maxDeltaMlp = maxAbsDelta(beforeMlp, afterMlp)
        assertTrue("MLP post-restart max weight delta too large: $maxDeltaMlp", maxDeltaMlp < 0.0005f)
        assertEquals(50001, mlp.stepCount)
    }

    @Test
    fun benchmarkRunsCleanly() {
        val nn5 = NeuralNet(BoardMode.MINI_5X5)
        val report5 = com.jassilpt.alphazerochess.ai.Benchmarks.runFullBenchmark(nn5, null, gamesPerLevel = 2)
        assertTrue(report5.estimatedElo in 400..1550)
    }
}

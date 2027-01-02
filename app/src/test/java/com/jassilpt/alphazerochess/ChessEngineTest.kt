package com.jassilpt.alphazerochess

import com.jassilpt.alphazerochess.ai.Benchmarks
import com.jassilpt.alphazerochess.ai.MCTS
import com.jassilpt.alphazerochess.ai.NeuralNet
import com.jassilpt.alphazerochess.ai.ResNetChessNet
import com.jassilpt.alphazerochess.ai.ResNetNative
import com.jassilpt.alphazerochess.ai.SeResNetProNative
import com.jassilpt.alphazerochess.ai.SeResNetProNet
import com.jassilpt.alphazerochess.ai.TrainingSample
import com.jassilpt.alphazerochess.engine.BoardMode
import com.jassilpt.alphazerochess.engine.ChessEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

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

        val sSePro = ChessEngine.createInitialState(BoardMode.STANDARD_8X8_SE_PRO)
        val mSePro = ChessEngine.generateLegalMoves(sSePro)
        assertEquals(20, mSePro.size)
        assertTrue(BoardMode.STANDARD_8X8_SE_PRO.isStandard8x8)
    }

    @Test
    fun mctsAndNeuralNetRunCleanlyOnAllModes() {
        for (mode in BoardMode.entries) {
            val nn = when (mode) {
                BoardMode.STANDARD_8X8_RESNET -> ResNetChessNet(mode)
                BoardMode.STANDARD_8X8_SE_PRO -> SeResNetProNet(mode)
                else -> NeuralNet(mode)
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

    @Test
    fun playSessionRoundTripPersistsStateAndHistory() {
        for (mode in BoardMode.entries) {
            val s0 = ChessEngine.createInitialState(mode)
            val m1 = ChessEngine.generateLegalMoves(s0).first()
            val s1 = ChessEngine.applyMove(s0, m1)
            val m2 = ChessEngine.generateLegalMoves(s1).first()
            val s2 = ChessEngine.applyMove(s1, m2)

            val thoughts = listOf(
                com.jassilpt.alphazerochess.ai.MoveThought(
                    move = m2,
                    algebraic = ChessEngine.moveToAlgebraic(m2, mode.size),
                    visits = 19,
                    prior = 0.25f,
                    qValue = 0.14f
                )
            )
            val orig = com.jassilpt.alphazerochess.ui.PlaySession(
                humanSide = -1,
                flipped = true,
                state = s2,
                history = listOf(s0, s1),
                selectedSq = 12,
                thoughts = thoughts,
                evalWhite = -0.35f,
                aiDepth = 100
            )
            val baos = java.io.ByteArrayOutputStream()
            java.io.DataOutputStream(baos).use { out ->
                com.jassilpt.alphazerochess.storage.BrainStorage.writePlaySession(out, orig)
            }
            val restored = java.io.DataInputStream(java.io.ByteArrayInputStream(baos.toByteArray())).use { inp ->
                com.jassilpt.alphazerochess.storage.BrainStorage.readPlaySession(inp, mode)
            }
            assertNotNull(restored)
            restored!!
            assertEquals(-1, restored.humanSide)
            assertEquals(true, restored.flipped)
            assertEquals(-1, restored.selectedSq)
            assertEquals(100, restored.aiDepth)
            assertEquals(-0.35f, restored.evalWhite, 1e-4f)
            assertEquals(s2.positionHash(), restored.state.positionHash())
            assertEquals(s2.ply, restored.state.ply)
            assertEquals(s2.lastMove, restored.state.lastMove)
            assertEquals(2, restored.history.size)
            assertEquals(s0.positionHash(), restored.history[0].positionHash())
            assertEquals(s1.positionHash(), restored.history[1].positionHash())
            assertEquals(1, restored.thoughts.size)
            assertEquals(m2, restored.thoughts[0].move)
            assertEquals(19, restored.thoughts[0].visits)
        }
    }

    @Test
    fun mctsTreeReuseAndRepetitionWorkCleanly() {
        val nn = ResNetChessNet(BoardMode.STANDARD_8X8_RESNET)
        val s0 = ChessEngine.createInitialState(BoardMode.STANDARD_8X8_RESNET)
        val res1 = MCTS.search(nn, s0, iterations = 50, addDirichletNoise = false)
        assertNotNull(res1.bestMove)
        assertNotNull(res1.rootNode)

        val child1 = MCTS.advanceTree(res1.rootNode, res1.bestMove)
        val s1 = ChessEngine.applyMove(s0, res1.bestMove!!)
        if (child1 != null) {
            assertEquals(s1.positionHash(), child1.hash)
        }

        val repMap = hashMapOf(s0.positionHash() to 2, s1.positionHash() to 1)
        val res2 = MCTS.search(
            nn = nn,
            rootState = s1,
            iterations = 50,
            addDirichletNoise = false,
            reuseNode = child1,
            historyHashes = repMap
        )
        assertNotNull(res2.bestMove)
        if (child1 != null && child1.edges != null) {
            assertTrue(res2.reusedVisits >= 0)
        }

        // Benchmark <50 sims should NOT shrink iteration budget via tree reuse
        val res25 = MCTS.search(
            nn = nn,
            rootState = s1,
            iterations = 25,
            addDirichletNoise = false,
            reuseNode = child1,
            historyHashes = repMap
        )
        assertNotNull(res25.bestMove)
        assertEquals(0, res25.reusedVisits)
    }

    @Test
    fun seResNetProTrainCloneWarmupAndBenchWorkCleanly() {
        if (System.getProperty("native.lib.enabled") == "true") {
            assertTrue("Expected native SE-Pro JNI library to load on CI", SeResNetProNative.isAvailable)
        }
        val net = SeResNetProNet(BoardMode.STANDARD_8X8_SE_PRO)
        val totalParams = net.getWeightArrays().sumOf { it.size }
        assertEquals(57325, totalParams)

        val state = ChessEngine.createInitialState(BoardMode.STANDARD_8X8_SE_PRO)
        val moves = ChessEngine.generateLegalMoves(state)
        val legalActions = moves.map { ChessEngine.moveToAction(it, state.turn, state.mode) }.toIntArray()

        val ev0 = net.evaluate(state, legalActions)
        assertTrue(ev0.value.isFinite() && ev0.value in -1f..1f)
        assertEquals(legalActions.size, ev0.priors.size)
        assertTrue(abs(ev0.priors.sum() - 1f) < 1e-4f)

        val res = MCTS.search(net, state, iterations = 8, addDirichletNoise = true)
        val sample = TrainingSample(NeuralNet.encodeSparse(state), res.legalActions, res.pi, 1f)
        val loss1 = net.trainBatch(listOf(sample), lr = 0.001f)
        val loss2 = net.trainBatch(listOf(sample), lr = 0.001f)
        assertTrue(loss1.valLoss.isFinite() && loss1.polLoss.isFinite())
        assertTrue(loss2.valLoss.isFinite() && loss2.polLoss.isFinite())
        assertEquals(2, net.stepCount)

        val clone = net.cloneForInference()
        val evOrig = net.evaluate(state, legalActions)
        val evClone = clone.evaluate(state, legalActions)
        assertTrue(abs(evOrig.value - evClone.value) < 1e-5f)
        for (i in evOrig.priors.indices) {
            assertTrue(abs(evOrig.priors[i] - evClone.priors[i]) < 1e-5f)
        }

        // Verify 64-step post-restart Adam warmup damps first update after load
        net.setStepCountForLoad(1000)
        val w0Before = net.getWeightArrays()[0].copyOf()
        net.trainBatch(listOf(sample), lr = 0.001f)
        val w0After = net.getWeightArrays()[0]
        assertEquals(1001, net.stepCount)
        var maxDelta = 0f
        for (i in w0Before.indices) {
            val d = abs(w0After[i] - w0Before[i])
            if (d > maxDelta) maxDelta = d
        }
        assertTrue("Warmup delta too large: $maxDelta", maxDelta < 0.0005f)

        val bench = Benchmarks.runFullBenchmark(net, null, gamesPerLevel = 1)
        assertTrue(bench.strengthPercent in 0f..100f)
        val pvs = Benchmarks.probeEmergentPieceValues(net)
        assertEquals(5, pvs.size)
    }
}

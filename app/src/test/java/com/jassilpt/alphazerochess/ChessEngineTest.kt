package com.jassilpt.alphazerochess

import com.jassilpt.alphazerochess.ai.MCTS
import com.jassilpt.alphazerochess.ai.NeuralNet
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
    }

    @Test
    fun mctsAndNeuralNetRunCleanlyOnBothModes() {
        for (mode in BoardMode.entries) {
            val nn = NeuralNet(mode)
            val state = ChessEngine.createInitialState(mode)
            val res = MCTS.search(nn, state, iterations = 10, addDirichletNoise = true)
            assertNotNull(res.bestMove)
            assertTrue(res.thoughts.isNotEmpty())
        }
    }

    @Test
    fun benchmarkRunsCleanly() {
        val nn5 = NeuralNet(BoardMode.MINI_5X5)
        val report5 = com.jassilpt.alphazerochess.ai.Benchmarks.runFullBenchmark(nn5, null, gamesPerLevel = 2)
        assertTrue(report5.estimatedElo in 400..1550)
    }
}

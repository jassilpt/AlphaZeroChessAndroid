package com.jassilpt.alphazerochess.ai

import com.jassilpt.alphazerochess.engine.BoardMode
import com.jassilpt.alphazerochess.engine.ChessEngine
import com.jassilpt.alphazerochess.engine.ChessMove
import com.jassilpt.alphazerochess.engine.ChessState
import java.util.Random
import kotlin.math.abs

data class MatchStats(
    val winRate: Float,
    val wins: Int,
    val draws: Int,
    val losses: Int
) {
    fun shortSummary(): String = "${wins}W ${draws}D ${losses}L"
}

data class BenchmarkReport(
    val vsRandom: MatchStats,
    val vsGreedy: MatchStats,
    val vsPastSelf: MatchStats?,
    val strengthPercent: Float,
    val estimatedElo: Int
)

object Benchmarks {
    private val rng = Random()

    // Used ONLY by the Level-2 Greedy Test Bot (never used in NN or MCTS training)
    private val TEST_BOT_PIECE_VALUES = intArrayOf(0, 1, 3, 3, 5, 9, 100)

    fun runFullBenchmark(
        nn: NeuralNet,
        pastCheckpoint: NeuralNet?,
        gamesPerLevel: Int = 8
    ): BenchmarkReport {
        val vsRandom = playMatchVsBot(nn, gamesPerLevel) { _, moves ->
            moves[rng.nextInt(moves.size)]
        }
        val vsGreedy = playMatchVsBot(nn, gamesPerLevel) { state, moves ->
            greedyCaptureMove(state, moves)
        }
        val vsPast = if (pastCheckpoint != null) {
            playMatchVsBot(nn, gamesPerLevel) { state, _ ->
                MCTS.search(pastCheckpoint, state, iterations = 20, addDirichletNoise = false).bestMove!!
            }
        } else null

        val strength = (vsRandom.winRate * 0.40f + vsGreedy.winRate * 0.60f).coerceIn(0f, 100f)
        val elo = (400 + (strength / 100f) * 950).toInt()

        return BenchmarkReport(
            vsRandom = vsRandom,
            vsGreedy = vsGreedy,
            vsPastSelf = vsPast,
            strengthPercent = strength,
            estimatedElo = elo
        )
    }

    private fun playMatchVsBot(
        nn: NeuralNet,
        numGames: Int,
        opponentPolicy: (ChessState, List<ChessMove>) -> ChessMove
    ): MatchStats {
        var wins = 0
        var draws = 0
        var losses = 0
        val mctsIters = if (nn.mode == BoardMode.MINI_5X5) 16 else 25

        for (g in 0 until numGames) {
            val aiSide = if (g % 2 == 0) 1 else -1
            var state = ChessEngine.createInitialState(nn.mode)
            val repMap = HashMap<Long, Int>()
            var winner = 0

            while (true) {
                val h = state.positionHash()
                val rc = (repMap[h] ?: 0) + 1
                repMap[h] = rc
                val moves = ChessEngine.generateLegalMoves(state)
                val res = ChessEngine.getGameResult(state, rc, moves)
                if (res != null) {
                    winner = res.outcome
                    break
                }
                val move = if (state.turn == aiSide) {
                    MCTS.search(nn, state, iterations = mctsIters, addDirichletNoise = false).bestMove!!
                } else {
                    opponentPolicy(state, moves)
                }
                state = ChessEngine.applyMove(state, move)
            }

            when (winner) {
                aiSide -> wins++
                0 -> draws++
                else -> losses++
            }
        }

        val score = wins + 0.5f * draws
        return MatchStats(
            winRate = (score / numGames) * 100f,
            wins = wins,
            draws = draws,
            losses = losses
        )
    }

    private fun greedyCaptureMove(state: ChessState, moves: List<ChessMove>): ChessMove {
        var bestScore = -1
        val bestMoves = ArrayList<ChessMove>()
        for (m in moves) {
            val target = abs(state.board[m.to])
            val valScore = if (target in 1..6) TEST_BOT_PIECE_VALUES[target] else 0
            if (valScore > bestScore) {
                bestScore = valScore
                bestMoves.clear()
                bestMoves.add(m)
            } else if (valScore == bestScore) {
                bestMoves.add(m)
            }
        }
        return bestMoves[rng.nextInt(bestMoves.size)]
    }

    fun probeEmergentPieceValues(nn: NeuralNet): Map<Int, Float> {
        val mode = nn.mode
        val size = mode.size
        val baseBoard = IntArray(mode.numSquares)
        baseBoard[0] = -ChessEngine.KING
        baseBoard[mode.numSquares - 1] = ChessEngine.KING

        val testSquares = if (mode == BoardMode.MINI_5X5) {
            intArrayOf(17, 13, 21, 11)
        } else {
            intArrayOf(35, 36, 27, 44)
        }

        val out = HashMap<Int, Float>()
        for (piece in 1..5) {
            var sum = 0f
            var count = 0
            for (sq in testSquares) {
                val bUs = baseBoard.copyOf()
                bUs[sq] = piece
                val bThem = baseBoard.copyOf()
                bThem[sq] = -piece
                if (!ChessEngine.isInCheck(bUs, size, -1) && !ChessEngine.isInCheck(bThem, size, 1)) {
                    val vUs = nn.evaluate(ChessState(mode, bUs, turn = 1), IntArray(0)).value
                    val vThem = nn.evaluate(ChessState(mode, bThem, turn = 1), IntArray(0)).value
                    sum += (vUs - vThem) * 0.5f
                    count++
                }
            }
            out[piece] = if (count > 0) sum / count else 0f
        }
        return out
    }
}

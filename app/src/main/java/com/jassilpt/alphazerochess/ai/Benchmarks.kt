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
    val vsTactical: MatchStats,
    val vsPastSelf: MatchStats?,
    val strengthPercent: Float,
    val estimatedElo: Int
)

object Benchmarks {
    private val rng = Random()

    // Used ONLY by Level-2 Greedy & Level-3 Tactical Test Bots (never used in NN or MCTS training)
    private val TEST_BOT_PIECE_VALUES = intArrayOf(0, 100, 310, 330, 500, 900, 10000)

    fun runFullBenchmark(
        nn: ChessNet,
        pastCheckpoint: ChessNet?,
        gamesPerLevel: Int = 6
    ): BenchmarkReport {
        val vsRandom = playMatchVsBot(nn, gamesPerLevel) { _, moves ->
            moves[rng.nextInt(moves.size)]
        }
        val vsGreedy = playMatchVsBot(nn, gamesPerLevel) { state, moves ->
            greedyCaptureMove(state, moves)
        }
        val vsTactical = playMatchVsBot(nn, gamesPerLevel) { state, moves ->
            tactical2PlyMove(state, moves)
        }
        val vsPast = if (pastCheckpoint != null) {
            playMatchVsBot(nn, gamesPerLevel) { state, _ ->
                MCTS.search(pastCheckpoint, state, iterations = 20, addDirichletNoise = false).bestMove!!
            }
        } else null

        val strength = (vsRandom.winRate * 0.20f + vsGreedy.winRate * 0.35f + vsTactical.winRate * 0.45f)
            .coerceIn(0f, 100f)
        val elo = (400 + (strength / 100f) * 1150).toInt() // Scales from 400 up to 1550

        return BenchmarkReport(
            vsRandom = vsRandom,
            vsGreedy = vsGreedy,
            vsTactical = vsTactical,
            vsPastSelf = vsPast,
            strengthPercent = strength,
            estimatedElo = elo
        )
    }

    private fun playMatchVsBot(
        nn: ChessNet,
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
                    MCTS.search(
                        nn = nn,
                        rootState = state,
                        iterations = mctsIters,
                        addDirichletNoise = false,
                        historyHashes = repMap
                    ).bestMove!!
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

    // Level-3 Tactical Bot: 2-Ply Alpha-Beta Search with MVV-LVA move ordering
    private fun tactical2PlyMove(state: ChessState, moves: List<ChessMove>): ChessMove {
        val botSide = state.turn
        val ordered = moves.sortedByDescending { m ->
            val victim = abs(state.board[m.to])
            if (victim in 1..6) TEST_BOT_PIECE_VALUES[victim] else 0
        }

        var alpha = -999999
        val beta = 999999
        var bestScore = -999999
        val bestMoves = ArrayList<ChessMove>()

        for (m in ordered) {
            val s1 = ChessEngine.applyMove(state, m)
            val oppMoves = ChessEngine.generateLegalMoves(s1)
            val res1 = ChessEngine.getGameResult(s1, 1, oppMoves)
            val score: Int = if (res1 != null) {
                when (res1.outcome) {
                    botSide -> 50000 - s1.ply
                    0 -> 0
                    else -> -50000 + s1.ply
                }
            } else {
                // Reply ply (opponent minimizes bot's score)
                val oppOrdered = oppMoves.sortedByDescending { om ->
                    val victim = abs(s1.board[om.to])
                    if (victim in 1..6) TEST_BOT_PIECE_VALUES[victim] else 0
                }
                var minOpp = 999999
                for (om in oppOrdered) {
                    val s2 = ChessEngine.applyMove(s1, om)
                    val ev = evalMaterialAndCenter(s2, botSide)
                    if (ev < minOpp) minOpp = ev
                    if (minOpp <= alpha) break // Alpha-beta cutoff
                }
                minOpp
            }

            if (score > bestScore) {
                bestScore = score
                bestMoves.clear()
                bestMoves.add(m)
            } else if (score == bestScore) {
                bestMoves.add(m)
            }
            if (bestScore > alpha) alpha = bestScore
        }
        return bestMoves[rng.nextInt(bestMoves.size)]
    }

    private fun evalMaterialAndCenter(state: ChessState, forSide: Int): Int {
        val board = state.board
        val size = state.mode.size
        val center = (size - 1) / 2.0f
        var score = 0
        for (sq in board.indices) {
            val p = board[sq]
            if (p == 0) continue
            val type = abs(p)
            val mat = if (type in 1..6) TEST_BOT_PIECE_VALUES[type] else 0
            val r = sq / size
            val c = sq % size
            val dist = abs(r - center) + abs(c - center)
            val posBonus = if (type != ChessEngine.KING) ((size - dist) * 4f).toInt() else 0
            val total = mat + posBonus
            if (p * forSide > 0) score += total else score -= total
        }
        return score
    }

    fun probeEmergentPieceValues(nn: ChessNet): Map<Int, Float> {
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

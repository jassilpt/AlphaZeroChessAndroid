package com.jassilpt.alphazerochess.ai

import com.jassilpt.alphazerochess.engine.ChessEngine
import com.jassilpt.alphazerochess.engine.ChessMove
import com.jassilpt.alphazerochess.engine.ChessState
import java.util.Random
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.sqrt

data class MoveThought(
    val move: ChessMove,
    val algebraic: String,
    val visits: Int,
    val prior: Float,
    val qValue: Float
)

data class MCTSResult(
    val bestMove: ChessMove?,
    val legalActions: IntArray,
    val pi: FloatArray,
    val thoughts: List<MoveThought>,
    val rootValue: Float,
    val bestQ: Float = rootValue
)

object MCTS {
    private val rng = Random()

    private class Edge(
        val move: ChessMove,
        val prior: Float,
        var visits: Int = 0,
        var totalValue: Float = 0f,
        var child: Node? = null
    )

    private class Node(
        val state: ChessState,
        var visits: Int = 0,
        var totalValue: Float = 0f,
        var edges: Array<Edge>? = null,
        var isTerminal: Boolean = false,
        var terminalValue: Float = 0f
    )

    private fun gammaSample(alpha: Double): Double {
        val d = alpha + 1.0 - 1.0 / 3.0
        val c = 1.0 / sqrt(9.0 * d)
        while (true) {
            var x: Double
            var v: Double
            do {
                x = rng.nextGaussian()
                v = 1.0 + c * x
            } while (v <= 0.0)
            v = v * v * v
            val u = rng.nextDouble()
            if (u < 1.0 - 0.0331 * x * x * x * x) return (d * v) * rng.nextDouble().pow(1.0 / alpha)
            if (ln(u) < 0.5 * x * x + d * (1.0 - v + ln(v))) return (d * v) * rng.nextDouble().pow(1.0 / alpha)
        }
    }

    fun search(
        nn: ChessNet,
        rootState: ChessState,
        iterations: Int,
        addDirichletNoise: Boolean = false,
        cPuct: Float = 1.5f
    ): MCTSResult {
        val rootMoves = ChessEngine.generateLegalMoves(rootState)
        if (rootMoves.isEmpty()) {
            return MCTSResult(null, IntArray(0), FloatArray(0), emptyList(), 0f)
        }

        val rootActions = IntArray(rootMoves.size) {
            ChessEngine.moveToAction(rootMoves[it], rootState.turn, rootState.mode)
        }

        // Pure-rule Mate-in-1 check (only inspects moves that give check)
        val size = rootState.mode.size
        for (i in rootMoves.indices) {
            val nextState = ChessEngine.applyMove(rootState, rootMoves[i])
            if (ChessEngine.isInCheck(nextState.board, size, nextState.turn) &&
                ChessEngine.generateLegalMoves(nextState).isEmpty()
            ) {
                val pi = FloatArray(rootMoves.size)
                pi[i] = 1f
                val thoughts = listOf(
                    MoveThought(
                        move = rootMoves[i],
                        algebraic = ChessEngine.moveToAlgebraic(rootMoves[i], size),
                        visits = iterations,
                        prior = 1f,
                        qValue = 1f
                    )
                )
                return MCTSResult(rootMoves[i], rootActions, pi, thoughts, 1f)
            }
        }
        val rootEval = nn.evaluate(rootState, rootActions)
        val rootPriors = rootEval.priors.copyOf()

        if (addDirichletNoise && rootMoves.size > 1) {
            val noise = DoubleArray(rootMoves.size)
            var sum = 0.0
            for (i in noise.indices) {
                noise[i] = gammaSample(0.3)
                sum += noise[i]
            }
            val inv = if (sum > 0.0) 1.0 / sum else 1.0
            for (i in rootPriors.indices) {
                rootPriors[i] = 0.75f * rootPriors[i] + 0.25f * (noise[i] * inv).toFloat()
            }
        }

        // Self-play keeps broad exploration (FPU=0, cPuct=1.5) to preserve decisive checkmates;
        // Play & Benchmarks focus deeper (FPU = nodeQ - 0.25, cPuct=1.25) for ~3.5x deeper tactical lookahead.
        val effectivePuct = if (addDirichletNoise) cPuct else minOf(cPuct, 1.25f)
        val fpuReduction = if (addDirichletNoise) 0f else 0.25f

        val rootEdges = Array(rootMoves.size) { i -> Edge(rootMoves[i], rootPriors[i]) }
        val root = Node(
            state = rootState,
            visits = if (addDirichletNoise) 0 else 1,
            totalValue = if (addDirichletNoise) 0f else rootEval.value,
            edges = rootEdges
        )

        val nodePath = ArrayList<Node>(16)
        val edgePath = ArrayList<Edge>(16)

        for (iter in 0 until iterations) {
            var cur = root
            nodePath.clear()
            edgePath.clear()

            while (cur.edges != null && cur.edges!!.isNotEmpty()) {
                val edges = cur.edges!!
                var bestEdge = edges[0]
                var bestScore = Float.NEGATIVE_INFINITY
                val sqrtN = sqrt((cur.visits + 1e-6f).toDouble()).toFloat()
                val nodeQ = if (cur.visits > 0) cur.totalValue / cur.visits else 0f
                val fpu = if (fpuReduction > 0f) nodeQ - fpuReduction else 0f

                for (e in edges) {
                    val q = if (e.visits > 0) e.totalValue / e.visits else fpu
                    val u = effectivePuct * e.prior * sqrtN / (1 + e.visits)
                    val score = q + u
                    if (score > bestScore) {
                        bestScore = score
                        bestEdge = e
                    }
                }
                nodePath.add(cur)
                edgePath.add(bestEdge)
                if (bestEdge.child == null) {
                    val nextState = ChessEngine.applyMove(cur.state, bestEdge.move)
                    bestEdge.child = Node(nextState)
                    cur = bestEdge.child!!
                    break
                }
                cur = bestEdge.child!!
            }

            val leafVal: Float = if (cur.isTerminal) {
                cur.terminalValue
            } else if (cur.edges == null) {
                val legal = ChessEngine.generateLegalMoves(cur.state)
                val res = ChessEngine.getGameResult(cur.state, repetitionCount = 1, legalMovesOpt = legal)
                if (res != null) {
                    cur.isTerminal = true
                    cur.terminalValue = if (res.outcome == 0) -0.10f else (res.outcome * cur.state.turn).toFloat()
                    cur.terminalValue
                } else {
                    val actions = IntArray(legal.size) {
                        ChessEngine.moveToAction(legal[it], cur.state.turn, cur.state.mode)
                    }
                    val ev = nn.evaluate(cur.state, actions)
                    cur.edges = Array(legal.size) { i -> Edge(legal[i], ev.priors[i]) }
                    ev.value
                }
            } else {
                0f
            }

            cur.visits += 1
            cur.totalValue += leafVal
            var v = -leafVal
            for (i in edgePath.indices.reversed()) {
                val pNode = nodePath[i]
                val e = edgePath[i]
                e.visits += 1
                e.totalValue += v
                pNode.visits += 1
                pNode.totalValue += v
                v = -v
            }
        }

        var totalVisits = 0
        var bestIdx = 0
        for (i in rootEdges.indices) {
            totalVisits += rootEdges[i].visits
            if (rootEdges[i].visits > rootEdges[bestIdx].visits) bestIdx = i
        }
        val pi = FloatArray(rootEdges.size)
        val invTotal = if (totalVisits > 0) 1f / totalVisits else 1f
        for (i in pi.indices) pi[i] = rootEdges[i].visits * invTotal

        val thoughts = rootEdges.map { e ->
            MoveThought(
                move = e.move,
                algebraic = ChessEngine.moveToAlgebraic(e.move, rootState.mode.size),
                visits = e.visits,
                prior = e.prior,
                qValue = if (e.visits > 0) e.totalValue / e.visits else 0f
            )
        }.sortedByDescending { it.visits }

        val bestChild = rootEdges[bestIdx]
        val bestQ = if (bestChild.visits > 0) bestChild.totalValue / bestChild.visits else rootEval.value

        return MCTSResult(
            bestMove = bestChild.move,
            legalActions = rootActions,
            pi = pi,
            thoughts = thoughts,
            rootValue = rootEval.value,
            bestQ = bestQ
        )
    }
}

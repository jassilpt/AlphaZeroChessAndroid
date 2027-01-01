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

class SearchNode internal constructor(
    val state: ChessState,
    val hash: Long = state.positionHash(),
    var visits: Int = 0,
    var totalValue: Float = 0f,
    internal var edges: Array<Edge>? = null,
    var isTerminal: Boolean = false,
    var terminalValue: Float = 0f
)

internal class Edge(
    val move: ChessMove,
    var prior: Float,
    var visits: Int = 0,
    var totalValue: Float = 0f,
    var child: SearchNode? = null
)

data class MCTSResult(
    val bestMove: ChessMove?,
    val legalActions: IntArray,
    val pi: FloatArray,
    val thoughts: List<MoveThought>,
    val rootValue: Float,
    val bestQ: Float = rootValue,
    val rootNode: SearchNode? = null,
    val reusedVisits: Int = 0
)

object MCTS {
    private val rng = Random()

    fun advanceTree(node: SearchNode?, move: ChessMove?): SearchNode? {
        if (node == null || move == null) return null
        val edges = node.edges ?: return null
        for (e in edges) {
            if (e.move == move) return e.child
        }
        return null
    }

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
        cPuct: Float = 1.5f,
        reuseNode: SearchNode? = null,
        historyHashes: Map<Long, Int>? = null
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

        val rootHash = rootState.positionHash()
        val canReuse = reuseNode != null &&
            reuseNode.edges != null &&
            reuseNode.hash == rootHash &&
            reuseNode.edges!!.size == rootMoves.size &&
            (addDirichletNoise || iterations >= 50)

        var reusedVisits = 0
        val rootEvalValue: Float
        val root: SearchNode
        if (canReuse) {
            root = reuseNode!!
            reusedVisits = maxOf(0, root.visits - 1)
            rootEvalValue = if (root.visits > 0) root.totalValue / root.visits else 0f
        } else {
            val rootEval = nn.evaluate(rootState, rootActions)
            rootEvalValue = rootEval.value
            val rootEdges = Array(rootMoves.size) { i -> Edge(rootMoves[i], rootEval.priors[i]) }
            root = SearchNode(
                state = rootState,
                hash = rootHash,
                visits = 1,
                totalValue = rootEvalValue,
                edges = rootEdges
            )
        }
        val rootEdges = root.edges!!

        if (addDirichletNoise && rootEdges.size > 1) {
            val noise = DoubleArray(rootEdges.size)
            var sum = 0.0
            for (i in noise.indices) {
                noise[i] = gammaSample(0.3)
                sum += noise[i]
            }
            val inv = if (sum > 0.0) 1.0 / sum else 1.0
            for (i in rootEdges.indices) {
                rootEdges[i].prior = 0.75f * rootEdges[i].prior + 0.25f * (noise[i] * inv).toFloat()
            }
        }

        // Project-Aware Master Formula:
        // - Self-Play (noise=true): cPuct=1.50, FPU = nodeQ - 0.15
        // - Play / Deep Eval (>=50 sims): cPuct=1.10, FPU = nodeQ - 0.35 (deeper tactical lookahead)
        // - Fast Benchmarks (<50 sims, e.g. 25 sims): cPuct=1.25, FPU = nodeQ - 0.25 (preserves 33% vs Tactical)
        val effectivePuct: Float
        val fpuReduction: Float
        if (addDirichletNoise) {
            effectivePuct = cPuct
            fpuReduction = 0.15f
        } else if (iterations >= 50) {
            effectivePuct = minOf(cPuct, 1.10f)
            fpuReduction = 0.35f
        } else {
            effectivePuct = minOf(cPuct, 1.25f)
            fpuReduction = 0.25f
        }

        val runIters = if (reusedVisits > 0) {
            maxOf(6, iterations / 2, iterations - reusedVisits / 2)
        } else {
            iterations
        }

        val nodePath = ArrayList<SearchNode>(24)
        val edgePath = ArrayList<Edge>(24)
        val pathHashes = ArrayList<Long>(24)

        for (iter in 0 until runIters) {
            var cur = root
            nodePath.clear()
            edgePath.clear()
            pathHashes.clear()
            pathHashes.add(cur.hash)

            while (cur.edges != null && cur.edges!!.isNotEmpty()) {
                val edges = cur.edges!!
                var bestEdge = edges[0]
                var bestScore = Float.NEGATIVE_INFINITY
                val sqrtN = sqrt((cur.visits + 1e-6f).toDouble()).toFloat()
                val nodeQ = if (cur.visits > 0) cur.totalValue / cur.visits else 0f
                val fpu = nodeQ - fpuReduction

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
                    bestEdge.child = SearchNode(nextState, nextState.positionHash())
                    cur = bestEdge.child!!
                    break
                }
                cur = bestEdge.child!!
                pathHashes.add(cur.hash)
            }

            val leafVal: Float = if (cur.isTerminal) {
                cur.terminalValue
            } else if (cur.edges == null) {
                val h = cur.hash
                var pathRepeatCount = 0
                for (i in 1 until pathHashes.size) {
                    if (pathHashes[i] == h) pathRepeatCount++
                }
                val gameSeen = historyHashes?.get(h) ?: 0
                val isTreeRep = (gameSeen + pathRepeatCount) >= 2
                if (isTreeRep) {
                    cur.isTerminal = true
                    cur.terminalValue = -0.10f
                    -0.10f
                } else {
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
        val bestQ = if (bestChild.visits > 0) bestChild.totalValue / bestChild.visits else rootEvalValue

        return MCTSResult(
            bestMove = bestChild.move,
            legalActions = rootActions,
            pi = pi,
            thoughts = thoughts,
            rootValue = rootEvalValue,
            bestQ = bestQ,
            rootNode = root,
            reusedVisits = reusedVisits
        )
    }
}

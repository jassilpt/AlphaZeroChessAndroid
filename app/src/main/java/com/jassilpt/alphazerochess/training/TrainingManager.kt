package com.jassilpt.alphazerochess.training

import android.content.Context
import com.jassilpt.alphazerochess.ai.Benchmarks
import com.jassilpt.alphazerochess.ai.MCTS
import com.jassilpt.alphazerochess.ai.NeuralNet
import com.jassilpt.alphazerochess.ai.TrainingSample
import com.jassilpt.alphazerochess.engine.BoardMode
import com.jassilpt.alphazerochess.engine.ChessEngine
import com.jassilpt.alphazerochess.engine.ChessMove
import com.jassilpt.alphazerochess.engine.ChessState
import com.jassilpt.alphazerochess.storage.BrainStorage
import com.jassilpt.alphazerochess.storage.PersistedStats
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.yield
import java.util.Random

data class TrainerUiState(
    val mode: BoardMode = BoardMode.MINI_5X5,
    val isTraining: Boolean = false,
    val mctsDepth: Int = 25,
    val totalGames: Int = 0,
    val decisiveGames: Int = 0,
    val trainingSteps: Int = 0,
    val bufferSize: Int = 0,
    val strengthPercent: Float = 0f,
    val estimatedElo: Int = 400,
    val winRateVsRandom: Float? = null,
    val winRateVsGreedy: Float? = null,
    val winRateVsTactical: Float? = null,
    val winRateVsPast: Float? = null,
    val wdlRandom: String? = null,
    val wdlGreedy: String? = null,
    val wdlTactical: String? = null,
    val wdlPast: String? = null,
    val lastValLoss: Float? = null,
    val lastPolLoss: Float? = null,
    val strengthHistory: List<Float> = emptyList(),
    val lossHistory: List<Float> = emptyList(),
    val emergentPieceValues: Map<Int, Float> = emptyMap(),
    val liveState: ChessState = ChessEngine.createInitialState(BoardMode.MINI_5X5),
    val liveEval: Float = 0f,
    val showLiveBoard: Boolean = true,
    val statusNote: String = ""
)

object TrainingManager {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var trainingJob: Job? = null
    private val rng = Random()

    private val nets = mapOf(
        BoardMode.MINI_5X5 to NeuralNet(BoardMode.MINI_5X5),
        BoardMode.STANDARD_8X8 to NeuralNet(BoardMode.STANDARD_8X8)
    )
    private val buffers = mapOf(
        BoardMode.MINI_5X5 to ArrayList<TrainingSample>(),
        BoardMode.STANDARD_8X8 to ArrayList<TrainingSample>()
    )
    // Separate prioritized buffer for decisive (checkmate) games so draws don't drown out +1/-1 signals
    private val decisiveBuffers = mapOf(
        BoardMode.MINI_5X5 to ArrayList<TrainingSample>(),
        BoardMode.STANDARD_8X8 to ArrayList<TrainingSample>()
    )
    private val pastCheckpoints = mutableMapOf<BoardMode, NeuralNet?>()
    private val persistedStats = mutableMapOf<BoardMode, PersistedStats>()

    @Volatile
    private var initialized = false

    private val _uiState = MutableStateFlow(TrainerUiState())
    val uiState: StateFlow<TrainerUiState> = _uiState.asStateFlow()

    fun initAsync(ctx: Context) {
        if (initialized) return
        val appCtx = ctx.applicationContext
        scope.launch(Dispatchers.IO) {
            init(appCtx)
        }
    }

    @Synchronized
    fun init(ctx: Context) {
        if (initialized) return
        for (mode in BoardMode.entries) {
            val stats = BrainStorage.loadBrain(ctx, nets[mode]!!)
            persistedStats[mode] = stats
            decisiveBuffers[mode]!!.clear()
            decisiveBuffers[mode]!!.addAll(BrainStorage.loadDecisiveBuffer(ctx, mode))
        }
        initialized = true
        refreshUiFromMode(_uiState.value.mode)
    }

    fun getNet(mode: BoardMode): NeuralNet = nets[mode]!!

    fun switchMode(mode: BoardMode) {
        if (_uiState.value.isTraining) return
        refreshUiFromMode(mode)
    }

    fun setMctsDepth(depth: Int) {
        _uiState.value = _uiState.value.copy(mctsDepth = depth)
    }

    fun setShowLiveBoard(show: Boolean) {
        _uiState.value = _uiState.value.copy(showLiveBoard = show)
    }

    private fun refreshUiFromMode(mode: BoardMode) {
        val nn = nets[mode]!!
        val stats = persistedStats[mode] ?: PersistedStats()
        val buf = buffers[mode]!!
        val pvs = Benchmarks.probeEmergentPieceValues(nn)
        _uiState.value = _uiState.value.copy(
            mode = mode,
            totalGames = stats.totalGames,
            decisiveGames = stats.decisiveGames,
            trainingSteps = nn.stepCount,
            bufferSize = buf.size,
            strengthPercent = stats.strengthPercent,
            estimatedElo = stats.estimatedElo,
            winRateVsRandom = stats.winRateVsRandom,
            winRateVsGreedy = stats.winRateVsGreedy,
            winRateVsTactical = stats.winRateVsTactical,
            winRateVsPast = stats.winRateVsPast,
            wdlRandom = stats.wdlRandom,
            wdlGreedy = stats.wdlGreedy,
            wdlTactical = stats.wdlTactical,
            wdlPast = stats.wdlPast,
            lastValLoss = stats.lastValLoss,
            lastPolLoss = stats.lastPolLoss,
            strengthHistory = stats.strengthHistory,
            lossHistory = stats.lossHistory,
            emergentPieceValues = pvs,
            liveState = ChessEngine.createInitialState(mode),
            liveEval = 0f
        )
    }

    fun startTraining(ctx: Context, onProgressUpdate: ((TrainerUiState) -> Unit)? = null) {
        if (trainingJob?.isActive == true) return
        init(ctx)
        val appCtx = ctx.applicationContext
        val mode = _uiState.value.mode
        val nn = nets[mode]!!
        val buf = buffers[mode]!!
        val decBuf = decisiveBuffers[mode]!!
        val maxBuf = if (mode == BoardMode.MINI_5X5) 8000 else 15000
        val maxDecBuf = if (mode == BoardMode.MINI_5X5) 4000 else 8000

        if (pastCheckpoints[mode] == null && nn.stepCount > 0) {
            pastCheckpoints[mode] = nn.cloneForInference()
        }

        _uiState.value = _uiState.value.copy(isTraining = true)

        trainingJob = scope.launch {
            while (isActive) {
                val winner = playOneSelfPlayGame(nn, buf, decBuf, maxBuf, maxDecBuf) { state, whiteEval ->
                    if (_uiState.value.showLiveBoard) {
                        _uiState.value = _uiState.value.copy(
                            liveState = state,
                            liveEval = whiteEval
                        )
                    }
                }

                var curStats = persistedStats[mode] ?: PersistedStats()
                val newTotalGames = curStats.totalGames + 1
                val newDecisiveGames = curStats.decisiveGames + (if (winner != 0) 1 else 0)

                var vLoss = curStats.lastValLoss
                var pLoss = curStats.lastPolLoss
                val warmupTarget = if (mode == BoardMode.STANDARD_8X8) 1000 else 400
                val activeLr = when {
                    nn.stepCount < 40000 -> 0.0008f
                    nn.stepCount < 80000 -> 0.0004f
                    else -> 0.0002f
                }
                val note = if (buf.size < warmupTarget) {
                    "Warming up buffer (${buf.size}/$warmupTarget)..."
                } else {
                    "Training (LR=${String.format("%.4f", activeLr)})"
                }

                if (buf.size >= warmupTarget) {
                    var vSum = 0f
                    var pSum = 0f
                    val iters = 8
                    for (i in 0 until iters) {
                        val batch = samplePrioritizedBatch(buf, decBuf, 32)
                        val loss = nn.trainBatch(batch, lr = activeLr)
                        vSum += loss.valLoss
                        pSum += loss.polLoss
                    }
                    vLoss = vSum / iters
                    pLoss = pSum / iters
                }

                val benchmarkEvery = if (mode == BoardMode.MINI_5X5) 20 else 15
                var strength = curStats.strengthPercent
                var elo = curStats.estimatedElo
                var wrRand = curStats.winRateVsRandom
                var wrGreedy = curStats.winRateVsGreedy
                var wrTact = curStats.winRateVsTactical
                var wrPast = curStats.winRateVsPast
                var wdlRand = curStats.wdlRandom
                var wdlGreedy = curStats.wdlGreedy
                var wdlTact = curStats.wdlTactical
                var wdlPast = curStats.wdlPast
                val sHist = curStats.strengthHistory.toMutableList()
                val lHist = curStats.lossHistory.toMutableList()

                if (newTotalGames % benchmarkEvery == 0) {
                    val report = Benchmarks.runFullBenchmark(nn, pastCheckpoints[mode], gamesPerLevel = 6)
                    strength = report.strengthPercent
                    elo = report.estimatedElo
                    wrRand = report.vsRandom.winRate
                    wrGreedy = report.vsGreedy.winRate
                    wrTact = report.vsTactical.winRate
                    wrPast = report.vsPastSelf?.winRate
                    wdlRand = report.vsRandom.shortSummary()
                    wdlGreedy = report.vsGreedy.shortSummary()
                    wdlTact = report.vsTactical.shortSummary()
                    wdlPast = report.vsPastSelf?.shortSummary()
                    sHist.add(strength)
                    if (sHist.size > 100) sHist.removeAt(0)
                    if (vLoss != null && pLoss != null) {
                        lHist.add(vLoss + pLoss)
                        if (lHist.size > 100) lHist.removeAt(0)
                    }
                }

                if (newTotalGames % 200 == 0) {
                    pastCheckpoints[mode] = nn.cloneForInference()
                }

                curStats = PersistedStats(
                    totalGames = newTotalGames,
                    decisiveGames = newDecisiveGames,
                    strengthPercent = strength,
                    estimatedElo = elo,
                    winRateVsRandom = wrRand,
                    winRateVsGreedy = wrGreedy,
                    winRateVsTactical = wrTact,
                    winRateVsPast = wrPast,
                    wdlRandom = wdlRand,
                    wdlGreedy = wdlGreedy,
                    wdlTactical = wdlTact,
                    wdlPast = wdlPast,
                    lastValLoss = vLoss,
                    lastPolLoss = pLoss,
                    strengthHistory = sHist,
                    lossHistory = lHist
                )
                persistedStats[mode] = curStats

                if (newTotalGames % 5 == 0) {
                    BrainStorage.saveBrain(appCtx, nn, curStats)
                }
                if (newTotalGames % 10 == 0 && decBuf.isNotEmpty()) {
                    BrainStorage.saveDecisiveBuffer(appCtx, mode, decBuf)
                }

                val pvs = if (newTotalGames % 3 == 0) {
                    Benchmarks.probeEmergentPieceValues(nn)
                } else {
                    _uiState.value.emergentPieceValues
                }

                val updated = _uiState.value.copy(
                    totalGames = newTotalGames,
                    decisiveGames = newDecisiveGames,
                    trainingSteps = nn.stepCount,
                    bufferSize = buf.size,
                    strengthPercent = strength,
                    estimatedElo = elo,
                    winRateVsRandom = wrRand,
                    winRateVsGreedy = wrGreedy,
                    winRateVsTactical = wrTact,
                    winRateVsPast = wrPast,
                    wdlRandom = wdlRand,
                    wdlGreedy = wdlGreedy,
                    wdlTactical = wdlTact,
                    wdlPast = wdlPast,
                    lastValLoss = vLoss,
                    lastPolLoss = pLoss,
                    strengthHistory = sHist,
                    lossHistory = lHist,
                    emergentPieceValues = pvs,
                    statusNote = note
                )
                _uiState.value = updated
                onProgressUpdate?.invoke(updated)
                yield()
            }
        }
    }

    fun stopTraining(ctx: Context) {
        trainingJob?.cancel()
        trainingJob = null
        val mode = _uiState.value.mode
        val stats = persistedStats[mode] ?: PersistedStats()
        BrainStorage.saveBrain(ctx.applicationContext, nets[mode]!!, stats)
        BrainStorage.saveDecisiveBuffer(ctx.applicationContext, mode, decisiveBuffers[mode]!!)
        _uiState.value = _uiState.value.copy(isTraining = false)
    }

    fun runManualBenchmark(ctx: Context) {
        scope.launch {
            val mode = _uiState.value.mode
            val nn = nets[mode]!!
            val report = Benchmarks.runFullBenchmark(nn, pastCheckpoints[mode], gamesPerLevel = 8)
            val cur = persistedStats[mode] ?: PersistedStats()
            val sHist = (cur.strengthHistory + report.strengthPercent).takeLast(100)
            val updatedStats = cur.copy(
                strengthPercent = report.strengthPercent,
                estimatedElo = report.estimatedElo,
                winRateVsRandom = report.vsRandom.winRate,
                winRateVsGreedy = report.vsGreedy.winRate,
                winRateVsTactical = report.vsTactical.winRate,
                winRateVsPast = report.vsPastSelf?.winRate,
                wdlRandom = report.vsRandom.shortSummary(),
                wdlGreedy = report.vsGreedy.shortSummary(),
                wdlTactical = report.vsTactical.shortSummary(),
                wdlPast = report.vsPastSelf?.shortSummary(),
                strengthHistory = sHist
            )
            persistedStats[mode] = updatedStats
            BrainStorage.saveBrain(ctx.applicationContext, nn, updatedStats)
            _uiState.value = _uiState.value.copy(
                strengthPercent = updatedStats.strengthPercent,
                estimatedElo = updatedStats.estimatedElo,
                winRateVsRandom = updatedStats.winRateVsRandom,
                winRateVsGreedy = updatedStats.winRateVsGreedy,
                winRateVsTactical = updatedStats.winRateVsTactical,
                winRateVsPast = updatedStats.winRateVsPast,
                wdlRandom = updatedStats.wdlRandom,
                wdlGreedy = updatedStats.wdlGreedy,
                wdlTactical = updatedStats.wdlTactical,
                wdlPast = updatedStats.wdlPast,
                strengthHistory = updatedStats.strengthHistory
            )
        }
    }

    fun resetBrain(ctx: Context) {
        stopTraining(ctx)
        val mode = _uiState.value.mode
        nets[mode]!!.reset()
        buffers[mode]!!.clear()
        decisiveBuffers[mode]!!.clear()
        pastCheckpoints[mode] = null
        persistedStats[mode] = PersistedStats()
        BrainStorage.clearBrain(ctx.applicationContext, mode)
        refreshUiFromMode(mode)
    }

    fun exportBrainJson(): String {
        val mode = _uiState.value.mode
        return nets[mode]!!.toJsonString()
    }

    fun buildTrainingReport(): String {
        val s = _uiState.value
        val matePct = if (s.totalGames > 0) (s.decisiveGames * 100f / s.totalGames) else 0f
        val vLoss = s.lastValLoss?.let { String.format("%.3f", it) } ?: "—"
        val pLoss = s.lastPolLoss?.let { String.format("%.3f", it) } ?: "—"
        val totLoss = if (s.lastValLoss != null && s.lastPolLoss != null) {
            String.format("%.3f", s.lastValLoss + s.lastPolLoss)
        } else "—"
        val pv = s.emergentPieceValues
        fun fPv(k: Int) = String.format("%+.2f", pv[k] ?: 0f)
        val recentStrength = s.strengthHistory.takeLast(5).joinToString(" → ") { "${it.toInt()}%" }
        val recentLoss = s.lossHistory.takeLast(5).joinToString(" → ") { String.format("%.2f", it) }

        val activeLr = when {
            s.trainingSteps < 40000 -> "0.0008"
            s.trainingSteps < 80000 -> "0.0004"
            else -> "0.0002"
        }

        return buildString {
            appendLine("📊 AlphaZero Chess Report Card")
            appendLine("Mode: ${s.mode.shortLabel} | MCTS Depth: ${s.mctsDepth} | LR: $activeLr")
            appendLine("Games: ${s.totalGames} | Checkmates: ${s.decisiveGames} (${String.format("%.1f", matePct)}%)")
            appendLine("NN Steps: ${s.trainingSteps} | Buffer: ${s.bufferSize}")
            appendLine("Strength: ${s.strengthPercent.toInt()}% (Est. Elo ~${s.estimatedElo})")
            appendLine("Benchmarks:")
            appendLine("  • vs Random: ${s.winRateVsRandom?.let { "${it.toInt()}%" } ?: "—"} (${s.wdlRandom ?: "—"})")
            appendLine("  • vs Greedy: ${s.winRateVsGreedy?.let { "${it.toInt()}%" } ?: "—"} (${s.wdlGreedy ?: "—"})")
            appendLine("  • vs Tactical (2-Ply): ${s.winRateVsTactical?.let { "${it.toInt()}%" } ?: "—"} (${s.wdlTactical ?: "—"})")
            appendLine("  • vs Past Self: ${s.winRateVsPast?.let { "${it.toInt()}%" } ?: "—"} (${s.wdlPast ?: "—"})")
            appendLine("Losses: Total=$totLoss (Value=$vLoss, Policy=$pLoss)")
            if (recentStrength.isNotEmpty()) appendLine("Strength Trend: $recentStrength")
            if (recentLoss.isNotEmpty()) appendLine("Loss Trend: $recentLoss")
            append("Emergent Values: Q=${fPv(5)} | R=${fPv(4)} | B=${fPv(3)} | N=${fPv(2)} | P=${fPv(1)}")
        }
    }

    fun importBrainJson(ctx: Context, json: String): Result<Unit> {
        return try {
            val mode = _uiState.value.mode
            val nn = nets[mode]!!
            nn.fromJsonString(json)
            val stats = persistedStats[mode] ?: PersistedStats()
            BrainStorage.saveBrain(ctx.applicationContext, nn, stats)
            refreshUiFromMode(mode)
            Result.success(Unit)
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    private data class PlyRecord(
        val active: IntArray,
        val legalActions: IntArray,
        val pi: FloatArray,
        val turn: Int,
        val bestQ: Float
    )

    private suspend fun playOneSelfPlayGame(
        nn: NeuralNet,
        buf: ArrayList<TrainingSample>,
        decBuf: ArrayList<TrainingSample>,
        maxBuf: Int,
        maxDecBuf: Int,
        onMove: (ChessState, Float) -> Unit
    ): Int {
        val endgameChance = 0.15f
        var state = if (rng.nextFloat() < endgameChance) {
            ChessEngine.createRandomEndgameState(nn.mode, rng)
        } else {
            ChessEngine.createInitialState(nn.mode)
        }
        val repMap = HashMap<Long, Int>()
        val history = ArrayList<PlyRecord>(64)
        var winner = 0

        while (true) {
            val h = state.positionHash()
            val rc = (repMap[h] ?: 0) + 1
            repMap[h] = rc
            val legal = ChessEngine.generateLegalMoves(state)
            val res = ChessEngine.getGameResult(state, rc, legal)
            if (res != null) {
                winner = res.outcome
                break
            }

            val depth = _uiState.value.mctsDepth
            val mctsRes = MCTS.search(nn, state, iterations = depth, addDirichletNoise = true)
            history.add(
                PlyRecord(
                    active = NeuralNet.encodeSparse(state),
                    legalActions = mctsRes.legalActions,
                    pi = mctsRes.pi,
                    turn = state.turn,
                    bestQ = mctsRes.bestQ
                )
            )

            val tempPlies = if (nn.mode == BoardMode.STANDARD_8X8) 26 else 12
            val chosenMove: ChessMove = if (state.ply < tempPlies) {
                val r = rng.nextFloat()
                var cum = 0f
                var picked = legal.last()
                for (i in mctsRes.pi.indices) {
                    cum += mctsRes.pi[i]
                    if (r <= cum) {
                        picked = legal[i]
                        break
                    }
                }
                picked
            } else {
                mctsRes.bestMove!!
            }

            val whiteEval = if (state.turn == 1) mctsRes.rootValue else -mctsRes.rootValue
            state = ChessEngine.applyMove(state, chosenMove)
            onMove(state, whiteEval)
            yield()
        }

        for (rec in history) {
            val outcomeZ = if (winner == 0) -0.15f else if (winner == rec.turn) 1f else -1f
            val bootstrappedZ = (0.60f * outcomeZ + 0.40f * rec.bestQ).coerceIn(-1f, 1f)
            val sample = TrainingSample(rec.active, rec.legalActions, rec.pi, bootstrappedZ)
            if (buf.size >= maxBuf) buf.removeAt(0)
            buf.add(sample)
            if (winner != 0) {
                if (decBuf.size >= maxDecBuf) decBuf.removeAt(0)
                decBuf.add(sample)
            }
        }
        return winner
    }

    private fun samplePrioritizedBatch(
        buf: List<TrainingSample>,
        decBuf: List<TrainingSample>,
        size: Int
    ): List<TrainingSample> {
        val out = ArrayList<TrainingSample>(size)
        val decCount = when {
            decBuf.size >= 24 -> (size * 3) / 4 // 75% decisive (24 of 32)
            decBuf.isNotEmpty() -> size / 2
            else -> 0
        }
        for (i in 0 until decCount) {
            out.add(decBuf[rng.nextInt(decBuf.size)])
        }
        for (i in decCount until size) {
            out.add(buf[rng.nextInt(buf.size)])
        }
        return out
    }
}

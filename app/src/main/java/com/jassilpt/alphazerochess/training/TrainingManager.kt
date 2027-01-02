package com.jassilpt.alphazerochess.training

import android.content.Context
import com.jassilpt.alphazerochess.ai.Benchmarks
import com.jassilpt.alphazerochess.ai.ChessNet
import com.jassilpt.alphazerochess.ai.MCTS
import com.jassilpt.alphazerochess.ai.NeuralNet
import com.jassilpt.alphazerochess.ai.ResNetChessNet
import com.jassilpt.alphazerochess.ai.SeResNetProNet
import com.jassilpt.alphazerochess.ai.SearchNode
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
    val isDistilling: Boolean = false,
    val mlpSteps: Int = 0,
    val resNetSteps: Int = 0,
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
    val lifetimeStrengthHistory: List<Float> = emptyList(),
    val lifetimeLossHistory: List<Float> = emptyList(),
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

    private fun appendLifetimePoint(existing: List<Float>, value: Float): List<Float> {
        val next = existing.toMutableList()
        next.add(value)
        if (next.size >= 160) {
            val compressed = ArrayList<Float>(80)
            var i = 0
            while (i + 1 < next.size) {
                compressed.add((next[i] + next[i + 1]) * 0.5f)
                i += 2
            }
            if (next.size % 2 == 1) compressed.add(next.last())
            return compressed
        }
        return next
    }

    private val nets: Map<BoardMode, ChessNet> = mapOf(
        BoardMode.MINI_5X5 to NeuralNet(BoardMode.MINI_5X5),
        BoardMode.STANDARD_8X8 to NeuralNet(BoardMode.STANDARD_8X8),
        BoardMode.STANDARD_8X8_RESNET to ResNetChessNet(BoardMode.STANDARD_8X8_RESNET),
        BoardMode.STANDARD_8X8_SE_PRO to SeResNetProNet(BoardMode.STANDARD_8X8_SE_PRO)
    )
    private val buffers = mapOf(
        BoardMode.MINI_5X5 to ArrayList<TrainingSample>(),
        BoardMode.STANDARD_8X8 to ArrayList<TrainingSample>(),
        BoardMode.STANDARD_8X8_RESNET to ArrayList<TrainingSample>(),
        BoardMode.STANDARD_8X8_SE_PRO to ArrayList<TrainingSample>()
    )
    // Separate prioritized buffer for decisive (checkmate) games so draws don't drown out +1/-1 signals
    private val decisiveBuffers = mapOf(
        BoardMode.MINI_5X5 to ArrayList<TrainingSample>(),
        BoardMode.STANDARD_8X8 to ArrayList<TrainingSample>(),
        BoardMode.STANDARD_8X8_RESNET to ArrayList<TrainingSample>(),
        BoardMode.STANDARD_8X8_SE_PRO to ArrayList<TrainingSample>()
    )
    private val pastCheckpoints = mutableMapOf<BoardMode, ChessNet?>()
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
            buffers[mode]!!.clear()
            buffers[mode]!!.addAll(BrainStorage.loadReplayBuffer(ctx, mode))
            decisiveBuffers[mode]!!.clear()
            decisiveBuffers[mode]!!.addAll(BrainStorage.loadDecisiveBuffer(ctx, mode))
        }
        initialized = true
        refreshUiFromMode(_uiState.value.mode)
    }

    fun getNet(mode: BoardMode): ChessNet = nets[mode]!!

    fun switchMode(mode: BoardMode) {
        if (_uiState.value.isTraining || _uiState.value.isDistilling) return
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
            mlpSteps = nets[BoardMode.STANDARD_8X8]?.stepCount ?: 0,
            resNetSteps = nets[BoardMode.STANDARD_8X8_RESNET]?.stepCount ?: 0,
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
            lifetimeStrengthHistory = stats.lifetimeStrengthHistory,
            lifetimeLossHistory = stats.lifetimeLossHistory,
            emergentPieceValues = pvs,
            liveState = ChessEngine.createInitialState(mode),
            liveEval = 0f,
            statusNote = ""
        )
    }

    fun startTraining(ctx: Context, onProgressUpdate: ((TrainerUiState) -> Unit)? = null) {
        if (trainingJob?.isActive == true || _uiState.value.isDistilling) return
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
                val warmupTarget = if (mode.isStandard8x8) 1000 else 400
                val activeLr = learningRateFor(mode, nn.stepCount)
                val note = if (buf.size < warmupTarget) {
                    "Warming up buffer (${buf.size}/$warmupTarget)..."
                } else {
                    "Training (LR=${formatLr(activeLr)})"
                }

                if (buf.size >= warmupTarget) {
                    var vSum = 0f
                    var pSum = 0f
                    val isResNet = (mode == BoardMode.STANDARD_8X8_RESNET)
                    val isSePro = (mode == BoardMode.STANDARD_8X8_SE_PRO)
                    val iters = 8
                    val batchSize = if (isResNet) 24 else 32
                    for (i in 0 until iters) {
                        if (isResNet || isSePro) {
                            val label = if (isSePro) "SE-Pro" else "ResNet"
                            _uiState.value = _uiState.value.copy(
                                statusNote = "Training $label (${i + 1}/$iters, LR=${formatLr(activeLr)})..."
                            )
                        }
                        val batch = samplePrioritizedBatch(buf, decBuf, batchSize, mode)
                        val loss = nn.trainBatch(batch, lr = activeLr)
                        vSum += loss.valLoss
                        pSum += loss.polLoss
                        yield()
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
                var lifeSHist = curStats.lifetimeStrengthHistory
                var lifeLHist = curStats.lifetimeLossHistory

                if (newTotalGames % benchmarkEvery == 0) {
                    _uiState.value = _uiState.value.copy(
                        statusNote = "Running benchmark at $newTotalGames games..."
                    )
                    yield()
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
                    lifeSHist = appendLifetimePoint(lifeSHist, strength)
                    if (vLoss != null && pLoss != null) {
                        val totL = vLoss + pLoss
                        lHist.add(totL)
                        if (lHist.size > 100) lHist.removeAt(0)
                        lifeLHist = appendLifetimePoint(lifeLHist, totL)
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
                    lossHistory = lHist,
                    lifetimeStrengthHistory = lifeSHist,
                    lifetimeLossHistory = lifeLHist
                )
                persistedStats[mode] = curStats

                if (newTotalGames % 5 == 0) {
                    BrainStorage.saveBrain(appCtx, nn, curStats)
                }
                if (newTotalGames % 10 == 0) {
                    if (buf.isNotEmpty()) BrainStorage.saveReplayBuffer(appCtx, mode, buf)
                    if (decBuf.isNotEmpty()) BrainStorage.saveDecisiveBuffer(appCtx, mode, decBuf)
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
                    lifetimeStrengthHistory = lifeSHist,
                    lifetimeLossHistory = lifeLHist,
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
        BrainStorage.saveReplayBuffer(ctx.applicationContext, mode, buffers[mode]!!)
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
            val lifeSHist = appendLifetimePoint(cur.lifetimeStrengthHistory, report.strengthPercent)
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
                strengthHistory = sHist,
                lifetimeStrengthHistory = lifeSHist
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
                strengthHistory = updatedStats.strengthHistory,
                lifetimeStrengthHistory = updatedStats.lifetimeStrengthHistory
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

    private fun learningRateFor(mode: BoardMode, steps: Int): Float = when (mode) {
        BoardMode.STANDARD_8X8_RESNET -> when {
            steps < 25000 -> 0.0005f
            steps < 60000 -> 0.00025f
            steps < 170000 -> 0.00020f
            steps < 250000 -> 0.00012f
            else -> 0.00006f // Branch C late-stage precision polish
        }
        BoardMode.STANDARD_8X8_SE_PRO -> when {
            steps < 600 -> 0.0008f
            steps < 15000 -> 0.00020f
            steps < 60000 -> 0.00012f
            else -> 0.00007f
        }
        else -> when {
            steps < 40000 -> 0.0008f
            steps < 80000 -> 0.0004f
            else -> 0.0002f
        }
    }

    private fun formatLr(lr: Float): String =
        String.format(java.util.Locale.US, "%.5f", lr).trimEnd('0').trimEnd('.')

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

        val activeLr = formatLr(learningRateFor(s.mode, s.trainingSteps))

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

    fun distillResNetFromMlp(ctx: Context) {
        if (_uiState.value.isTraining || _uiState.value.isDistilling) return
        val appCtx = ctx.applicationContext
        scope.launch {
            init(appCtx)
            val teacher = nets[BoardMode.STANDARD_8X8]!!
            val student = nets[BoardMode.STANDARD_8X8_RESNET]!!
            if (teacher.stepCount == 0) return@launch

            _uiState.value = _uiState.value.copy(
                isDistilling = true,
                statusNote = "Collecting 1024 positions from 8×8 MLP..."
            )

            val distillSamples = ArrayList<TrainingSample>(1200)
            // Reuse saved decisive samples from MLP if available
            val mlpDec = decisiveBuffers[BoardMode.STANDARD_8X8]!!
            if (mlpDec.isNotEmpty()) {
                val take = minOf(300, mlpDec.size)
                for (i in 0 until take) {
                    distillSamples.add(mlpDec[rng.nextInt(mlpDec.size)])
                }
            }

            // Generate diverse opening/middlegame/endgame states and query Teacher MLP
            while (distillSamples.size < 1024) {
                var st = if (rng.nextFloat() < 0.25f) {
                    ChessEngine.createRandomEndgameState(BoardMode.STANDARD_8X8_RESNET, rng)
                } else {
                    ChessEngine.createInitialState(BoardMode.STANDARD_8X8_RESNET)
                }
                for (ply in 0 until 28) {
                    val legal = ChessEngine.generateLegalMoves(st)
                    if (ChessEngine.getGameResult(st, 1, legal) != null) break
                    val actions = IntArray(legal.size) {
                        ChessEngine.moveToAction(legal[it], st.turn, st.mode)
                    }
                    val ev = teacher.evaluate(st, actions)
                    distillSamples.add(
                        TrainingSample(
                            activeIndices = NeuralNet.encodeSparse(st),
                            legalActions = actions,
                            targetPi = ev.priors,
                            targetZ = ev.value
                        )
                    )
                    if (distillSamples.size >= 1024) break

                    // Pick move using teacher priors + randomness so positions cover real play
                    val r = rng.nextFloat()
                    var cum = 0f
                    var nextMove = legal.last()
                    for (i in ev.priors.indices) {
                        cum += ev.priors[i]
                        if (r <= cum) { nextMove = legal[i]; break }
                    }
                    st = ChessEngine.applyMove(st, nextMove)
                }
                if (distillSamples.size % 128 == 0) {
                    _uiState.value = _uiState.value.copy(
                        statusNote = "Sampling teacher (${distillSamples.size}/1024)..."
                    )
                }
                yield()
            }

            // Add into ResNet's replay buffer too
            val resBuf = buffers[BoardMode.STANDARD_8X8_RESNET]!!
            for (s in distillSamples) {
                if (resBuf.size >= 15000) resBuf.removeAt(0)
                resBuf.add(s)
            }

            val totalSteps = 128
            var lastV = 0f
            var lastP = 0f
            for (step in 1..totalSteps) {
                val batch = ArrayList<TrainingSample>(24)
                for (j in 0 until 24) batch.add(distillSamples[rng.nextInt(distillSamples.size)])
                val loss = student.trainBatch(batch, lr = 0.001f)
                lastV = loss.valLoss
                lastP = loss.polLoss
                if (step % 4 == 0 || step == totalSteps) {
                    _uiState.value = _uiState.value.copy(
                        trainingSteps = student.stepCount,
                        bufferSize = resBuf.size,
                        lastValLoss = lastV,
                        lastPolLoss = lastP,
                        statusNote = "Distilling into ResNet ($step/$totalSteps)..."
                    )
                }
                yield()
            }

            _uiState.value = _uiState.value.copy(statusNote = "Running initial ResNet benchmark...")
            val report = Benchmarks.runFullBenchmark(student, null, gamesPerLevel = 6)
            val cur = persistedStats[BoardMode.STANDARD_8X8_RESNET] ?: PersistedStats()
            val updatedStats = cur.copy(
                strengthPercent = report.strengthPercent,
                estimatedElo = report.estimatedElo,
                winRateVsRandom = report.vsRandom.winRate,
                winRateVsGreedy = report.vsGreedy.winRate,
                winRateVsTactical = report.vsTactical.winRate,
                wdlRandom = report.vsRandom.shortSummary(),
                wdlGreedy = report.vsGreedy.shortSummary(),
                wdlTactical = report.vsTactical.shortSummary(),
                lastValLoss = lastV,
                lastPolLoss = lastP,
                strengthHistory = (cur.strengthHistory + report.strengthPercent).takeLast(100),
                lossHistory = (cur.lossHistory + (lastV + lastP)).takeLast(100),
                lifetimeStrengthHistory = appendLifetimePoint(cur.lifetimeStrengthHistory, report.strengthPercent),
                lifetimeLossHistory = appendLifetimePoint(cur.lifetimeLossHistory, lastV + lastP)
            )
            persistedStats[BoardMode.STANDARD_8X8_RESNET] = updatedStats
            BrainStorage.saveBrain(appCtx, student, updatedStats)
            BrainStorage.saveReplayBuffer(appCtx, BoardMode.STANDARD_8X8_RESNET, resBuf)
            refreshUiFromMode(BoardMode.STANDARD_8X8_RESNET)
            _uiState.value = _uiState.value.copy(
                isDistilling = false,
                statusNote = "Inherited 8×8 MLP knowledge! Ready to train."
            )
        }
    }

    fun distillSeProFromResNet(ctx: Context) {
        if (_uiState.value.isTraining || _uiState.value.isDistilling) return
        val appCtx = ctx.applicationContext
        scope.launch {
            init(appCtx)
            val teacher = nets[BoardMode.STANDARD_8X8_RESNET]!!
            val student = nets[BoardMode.STANDARD_8X8_SE_PRO]!!
            if (teacher.stepCount == 0) return@launch

            _uiState.value = _uiState.value.copy(
                isDistilling = true,
                statusNote = "Collecting 2048 positions from 8×8 ResNet..."
            )

            val distillSamples = ArrayList<TrainingSample>(2200)
            val resDec = decisiveBuffers[BoardMode.STANDARD_8X8_RESNET]!!
            val resBuf = buffers[BoardMode.STANDARD_8X8_RESNET]!!

            if (resDec.isNotEmpty()) {
                val takeDec = minOf(500, resDec.size)
                for (i in 0 until takeDec) {
                    distillSamples.add(resDec[rng.nextInt(resDec.size)])
                }
            }
            if (resBuf.isNotEmpty()) {
                val takeBuf = minOf(1000 - distillSamples.size, resBuf.size)
                for (i in 0 until takeBuf) {
                    distillSamples.add(resBuf[rng.nextInt(resBuf.size)])
                }
            }

            while (distillSamples.size < 2048) {
                var st = if (rng.nextFloat() < 0.25f) {
                    ChessEngine.createRandomEndgameState(BoardMode.STANDARD_8X8_SE_PRO, rng)
                } else {
                    ChessEngine.createInitialState(BoardMode.STANDARD_8X8_SE_PRO)
                }
                for (ply in 0 until 28) {
                    val legal = ChessEngine.generateLegalMoves(st)
                    if (ChessEngine.getGameResult(st, 1, legal) != null) break
                    val actions = IntArray(legal.size) {
                        ChessEngine.moveToAction(legal[it], st.turn, st.mode)
                    }
                    val ev = teacher.evaluate(st, actions)
                    distillSamples.add(
                        TrainingSample(
                            activeIndices = NeuralNet.encodeSparse(st),
                            legalActions = actions,
                            targetPi = ev.priors,
                            targetZ = ev.value
                        )
                    )
                    if (distillSamples.size >= 2048) break

                    val r = rng.nextFloat()
                    var cum = 0f
                    var nextMove = legal.last()
                    for (i in ev.priors.indices) {
                        cum += ev.priors[i]
                        if (r <= cum) { nextMove = legal[i]; break }
                    }
                    st = ChessEngine.applyMove(st, nextMove)
                }
                if (distillSamples.size % 128 == 0) {
                    _uiState.value = _uiState.value.copy(
                        statusNote = "Sampling ResNet teacher (${distillSamples.size}/2048)..."
                    )
                }
                yield()
            }

            val seBuf = buffers[BoardMode.STANDARD_8X8_SE_PRO]!!
            val seDecBuf = decisiveBuffers[BoardMode.STANDARD_8X8_SE_PRO]!!
            for (s in distillSamples) {
                if (seBuf.size >= 15000) seBuf.removeAt(0)
                seBuf.add(s)
                if (kotlin.math.abs(s.targetZ) >= 0.7f) {
                    if (seDecBuf.size >= 8000) seDecBuf.removeAt(0)
                    seDecBuf.add(s)
                }
            }

            val totalSteps = 600
            var lastV = 0f
            var lastP = 0f
            for (step in 1..totalSteps) {
                val batch = ArrayList<TrainingSample>(32)
                for (j in 0 until 32) batch.add(distillSamples[rng.nextInt(distillSamples.size)])
                val distillLr = if (step <= 400) 0.0010f else 0.0004f
                val loss = student.trainBatch(batch, lr = distillLr)
                lastV = loss.valLoss
                lastP = loss.polLoss
                if (step % 10 == 0 || step == totalSteps) {
                    _uiState.value = _uiState.value.copy(
                        trainingSteps = student.stepCount,
                        bufferSize = seBuf.size,
                        lastValLoss = lastV,
                        lastPolLoss = lastP,
                        statusNote = "Distilling 8×8 ResNet → SE-Pro ($step/$totalSteps)..."
                    )
                }
                yield()
            }

            _uiState.value = _uiState.value.copy(statusNote = "Running initial SE-Pro benchmark...")
            val report = Benchmarks.runFullBenchmark(student, null, gamesPerLevel = 6)
            val cur = persistedStats[BoardMode.STANDARD_8X8_SE_PRO] ?: PersistedStats()
            val updatedStats = cur.copy(
                strengthPercent = report.strengthPercent,
                estimatedElo = report.estimatedElo,
                winRateVsRandom = report.vsRandom.winRate,
                winRateVsGreedy = report.vsGreedy.winRate,
                winRateVsTactical = report.vsTactical.winRate,
                wdlRandom = report.vsRandom.shortSummary(),
                wdlGreedy = report.vsGreedy.shortSummary(),
                wdlTactical = report.vsTactical.shortSummary(),
                lastValLoss = lastV,
                lastPolLoss = lastP,
                strengthHistory = (cur.strengthHistory + report.strengthPercent).takeLast(100),
                lossHistory = (cur.lossHistory + (lastV + lastP)).takeLast(100),
                lifetimeStrengthHistory = appendLifetimePoint(cur.lifetimeStrengthHistory, report.strengthPercent),
                lifetimeLossHistory = appendLifetimePoint(cur.lifetimeLossHistory, lastV + lastP)
            )
            persistedStats[BoardMode.STANDARD_8X8_SE_PRO] = updatedStats
            BrainStorage.saveBrain(appCtx, student, updatedStats)
            BrainStorage.saveReplayBuffer(appCtx, BoardMode.STANDARD_8X8_SE_PRO, seBuf)
            refreshUiFromMode(BoardMode.STANDARD_8X8_SE_PRO)
            _uiState.value = _uiState.value.copy(
                isDistilling = false,
                statusNote = "Inherited 8×8 ResNet knowledge! Ready to train SE-Pro."
            )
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
        nn: ChessNet,
        buf: ArrayList<TrainingSample>,
        decBuf: ArrayList<TrainingSample>,
        maxBuf: Int,
        maxDecBuf: Int,
        onMove: (ChessState, Float) -> Unit
    ): Int {
        val endgameChance = if (nn.mode == BoardMode.STANDARD_8X8_RESNET || nn.mode == BoardMode.STANDARD_8X8_SE_PRO) 0.25f else 0.15f
        val isEndgameStart = rng.nextFloat() < endgameChance
        var state = if (isEndgameStart) {
            ChessEngine.createRandomEndgameState(nn.mode, rng)
        } else {
            ChessEngine.createInitialState(nn.mode)
        }
        val repMap = HashMap<Long, Int>()
        val history = ArrayList<PlyRecord>(64)
        var treeNode: SearchNode? = null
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
            val mctsRes = MCTS.search(
                nn = nn,
                rootState = state,
                iterations = depth,
                addDirichletNoise = true,
                reuseNode = treeNode,
                historyHashes = repMap
            )
            // Always record pure MCTS pi BEFORE exploration move selection
            history.add(
                PlyRecord(
                    active = NeuralNet.encodeSparse(state),
                    legalActions = mctsRes.legalActions,
                    pi = mctsRes.pi,
                    turn = state.turn,
                    bestQ = mctsRes.bestQ
                )
            )

            val chosenMove: ChessMove = if (nn.mode.isStandard8x8) {
                val openMix = when {
                    nn.mode == BoardMode.STANDARD_8X8_SE_PRO -> 0.08f
                    nn.mode == BoardMode.STANDARD_8X8_RESNET && nn.stepCount >= 250000 -> 0.05f
                    else -> 0.10f
                }
                when {
                    !isEndgameStart && state.ply < 6 && rng.nextFloat() < openMix -> {
                        legal[rng.nextInt(legal.size)]
                    }
                    state.ply < 12 -> {
                        val r = rng.nextFloat()
                        var cum = 0f
                        var picked = legal.last()
                        for (i in mctsRes.pi.indices) {
                            cum += mctsRes.pi[i]
                            if (r <= cum) { picked = legal[i]; break }
                        }
                        picked
                    }
                    state.ply < 22 -> {
                        var sumSq = 0.0
                        for (p in mctsRes.pi) sumSq += p.toDouble() * p.toDouble()
                        if (sumSq > 0.0) {
                            val r = rng.nextDouble() * sumSq
                            var cum = 0.0
                            var picked = legal.last()
                            for (i in mctsRes.pi.indices) {
                                cum += mctsRes.pi[i].toDouble() * mctsRes.pi[i].toDouble()
                                if (r <= cum) { picked = legal[i]; break }
                            }
                            picked
                        } else mctsRes.bestMove!!
                    }
                    else -> mctsRes.bestMove!!
                }
            } else if (state.ply < 12) {
                val r = rng.nextFloat()
                var cum = 0f
                var picked = legal.last()
                for (i in mctsRes.pi.indices) {
                    cum += mctsRes.pi[i]
                    if (r <= cum) { picked = legal[i]; break }
                }
                picked
            } else {
                mctsRes.bestMove!!
            }

            val whiteEval = if (state.turn == 1) mctsRes.rootValue else -mctsRes.rootValue
            treeNode = MCTS.advanceTree(mctsRes.rootNode, chosenMove)
            state = ChessEngine.applyMove(state, chosenMove)
            onMove(state, whiteEval)
            yield()
        }

        val outcomeWeight = if (nn.mode == BoardMode.STANDARD_8X8_RESNET || nn.mode == BoardMode.STANDARD_8X8_SE_PRO) 0.70f else 0.60f
        for (rec in history) {
            val outcomeZ = if (winner == 0) -0.15f else if (winner == rec.turn) 1f else -1f
            val bootstrappedZ = (outcomeWeight * outcomeZ + (1f - outcomeWeight) * rec.bestQ).coerceIn(-1f, 1f)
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
        size: Int,
        mode: BoardMode
    ): List<TrainingSample> {
        val out = ArrayList<TrainingSample>(size)
        val decCount = when (mode) {
            BoardMode.STANDARD_8X8_RESNET -> {
                val pct = if ((nets[mode]?.stepCount ?: 0) >= 250000) 70 else 65
                val targetDec = (size * pct + 50) / 100
                when {
                    decBuf.size >= targetDec -> targetDec
                    decBuf.isNotEmpty() -> decBuf.size
                    else -> 0
                }
            }
            BoardMode.STANDARD_8X8_SE_PRO -> {
                val targetDec = (size * 65 + 50) / 100 // 65% decisive / 35% general
                when {
                    decBuf.size >= targetDec -> targetDec
                    decBuf.isNotEmpty() -> decBuf.size
                    else -> 0
                }
            }
            else -> {
                when {
                    decBuf.size >= 24 -> (size * 3) / 4 // 75% decisive for MLP / Mini
                    decBuf.isNotEmpty() -> size / 2
                    else -> 0
                }
            }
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

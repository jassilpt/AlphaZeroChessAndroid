package com.jassilpt.alphazerochess.storage

import android.content.Context
import com.jassilpt.alphazerochess.ai.ChessNet
import com.jassilpt.alphazerochess.ai.MoveThought
import com.jassilpt.alphazerochess.engine.BoardMode
import com.jassilpt.alphazerochess.engine.ChessMove
import com.jassilpt.alphazerochess.engine.ChessState
import com.jassilpt.alphazerochess.ui.PlaySession
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File

data class PersistedStats(
    val totalGames: Int = 0,
    val decisiveGames: Int = 0,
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
    val lifetimeLossHistory: List<Float> = emptyList()
)

object BrainStorage {
    private fun brainBinFile(ctx: Context, mode: BoardMode) =
        File(ctx.filesDir, "brain_${mode.name.lowercase()}.bin")

    private fun brainJsonFile(ctx: Context, mode: BoardMode) =
        File(ctx.filesDir, "brain_${mode.name.lowercase()}.json")

    private fun statsFile(ctx: Context, mode: BoardMode) =
        File(ctx.filesDir, "stats_${mode.name.lowercase()}.json")

    fun saveBrain(ctx: Context, nn: ChessNet, stats: PersistedStats) {
        try {
            saveBinaryWeights(brainBinFile(ctx, nn.mode), nn)
            val obj = JSONObject().apply {
                put("totalGames", stats.totalGames)
                put("decisiveGames", stats.decisiveGames)
                put("strengthPercent", stats.strengthPercent.toDouble())
                put("estimatedElo", stats.estimatedElo)
                if (stats.winRateVsRandom != null) put("winRateVsRandom", stats.winRateVsRandom.toDouble())
                if (stats.winRateVsGreedy != null) put("winRateVsGreedy", stats.winRateVsGreedy.toDouble())
                if (stats.winRateVsTactical != null) put("winRateVsTactical", stats.winRateVsTactical.toDouble())
                if (stats.winRateVsPast != null) put("winRateVsPast", stats.winRateVsPast.toDouble())
                if (stats.wdlRandom != null) put("wdlRandom", stats.wdlRandom)
                if (stats.wdlGreedy != null) put("wdlGreedy", stats.wdlGreedy)
                if (stats.wdlTactical != null) put("wdlTactical", stats.wdlTactical)
                if (stats.wdlPast != null) put("wdlPast", stats.wdlPast)
                if (stats.lastValLoss != null) put("lastValLoss", stats.lastValLoss.toDouble())
                if (stats.lastPolLoss != null) put("lastPolLoss", stats.lastPolLoss.toDouble())
                put("strengthHistory", JSONArray(stats.strengthHistory.map { it.toDouble() }))
                put("lossHistory", JSONArray(stats.lossHistory.map { it.toDouble() }))
                put("lifetimeStrengthHistory", JSONArray(stats.lifetimeStrengthHistory.map { it.toDouble() }))
                put("lifetimeLossHistory", JSONArray(stats.lifetimeLossHistory.map { it.toDouble() }))
            }
            statsFile(ctx, nn.mode).writeText(obj.toString())
        } catch (_: Exception) {
        }
    }

    fun loadBrain(ctx: Context, nn: ChessNet): PersistedStats {
        try {
            val binFile = brainBinFile(ctx, nn.mode)
            val jsonFile = brainJsonFile(ctx, nn.mode)
            if (binFile.exists()) {
                loadBinaryWeights(binFile, nn)
            } else if (jsonFile.exists()) {
                // Migrate legacy JSON file to fast binary format
                nn.fromJsonString(jsonFile.readText())
                saveBinaryWeights(binFile, nn)
                jsonFile.delete()
            }

            val sf = statsFile(ctx, nn.mode)
            if (sf.exists()) {
                val obj = JSONObject(sf.readText())
                val sHist = mutableListOf<Float>()
                val lHist = mutableListOf<Float>()
                val lifeSHist = mutableListOf<Float>()
                val lifeLHist = mutableListOf<Float>()
                obj.optJSONArray("strengthHistory")?.let { arr ->
                    for (i in 0 until arr.length()) sHist.add(arr.getDouble(i).toFloat())
                }
                obj.optJSONArray("lossHistory")?.let { arr ->
                    for (i in 0 until arr.length()) lHist.add(arr.getDouble(i).toFloat())
                }
                obj.optJSONArray("lifetimeStrengthHistory")?.let { arr ->
                    for (i in 0 until arr.length()) lifeSHist.add(arr.getDouble(i).toFloat())
                }
                obj.optJSONArray("lifetimeLossHistory")?.let { arr ->
                    for (i in 0 until arr.length()) lifeLHist.add(arr.getDouble(i).toFloat())
                }
                if (lifeSHist.isEmpty() && sHist.isNotEmpty()) lifeSHist.addAll(sHist)
                if (lifeLHist.isEmpty() && lHist.isNotEmpty()) lifeLHist.addAll(lHist)
                return PersistedStats(
                    totalGames = obj.optInt("totalGames", 0),
                    decisiveGames = obj.optInt("decisiveGames", 0),
                    strengthPercent = obj.optDouble("strengthPercent", 0.0).toFloat(),
                    estimatedElo = obj.optInt("estimatedElo", 400),
                    winRateVsRandom = if (obj.has("winRateVsRandom")) obj.getDouble("winRateVsRandom").toFloat() else null,
                    winRateVsGreedy = if (obj.has("winRateVsGreedy")) obj.getDouble("winRateVsGreedy").toFloat() else null,
                    winRateVsTactical = if (obj.has("winRateVsTactical")) obj.getDouble("winRateVsTactical").toFloat() else null,
                    winRateVsPast = if (obj.has("winRateVsPast")) obj.getDouble("winRateVsPast").toFloat() else null,
                    wdlRandom = if (obj.has("wdlRandom")) obj.getString("wdlRandom") else null,
                    wdlGreedy = if (obj.has("wdlGreedy")) obj.getString("wdlGreedy") else null,
                    wdlTactical = if (obj.has("wdlTactical")) obj.getString("wdlTactical") else null,
                    wdlPast = if (obj.has("wdlPast")) obj.getString("wdlPast") else null,
                    lastValLoss = if (obj.has("lastValLoss")) obj.getDouble("lastValLoss").toFloat() else null,
                    lastPolLoss = if (obj.has("lastPolLoss")) obj.getDouble("lastPolLoss").toFloat() else null,
                    strengthHistory = sHist,
                    lossHistory = lHist,
                    lifetimeStrengthHistory = lifeSHist,
                    lifetimeLossHistory = lifeLHist
                )
            }
        } catch (_: Exception) {
        }
        return PersistedStats()
    }

    private fun saveBinaryWeights(file: File, nn: ChessNet) {
        DataOutputStream(BufferedOutputStream(file.outputStream(), 32768)).use { out ->
            out.writeInt(nn.stepCount)
            for (arr in nn.getWeightArrays()) {
                out.writeInt(arr.size)
                for (v in arr) out.writeFloat(v)
            }
        }
    }

    private fun loadBinaryWeights(file: File, nn: ChessNet) {
        DataInputStream(BufferedInputStream(file.inputStream(), 32768)).use { inp ->
            val steps = inp.readInt()
            nn.reset()
            for (arr in nn.getWeightArrays()) {
                val len = inp.readInt()
                if (len != arr.size) {
                    nn.reset()
                    throw IllegalStateException("Weight array size mismatch: expected ${arr.size}, got $len")
                }
                for (i in 0 until len) {
                    arr[i] = inp.readFloat()
                }
            }
            nn.setStepCountForLoad(steps)
        }
    }

    private fun decisiveFile(ctx: Context, mode: BoardMode) =
        File(ctx.filesDir, "decisive_${mode.name.lowercase()}.bin")

    private fun replayFile(ctx: Context, mode: BoardMode) =
        File(ctx.filesDir, "replay_${mode.name.lowercase()}.bin")

    fun saveDecisiveBuffer(ctx: Context, mode: BoardMode, samples: List<com.jassilpt.alphazerochess.ai.TrainingSample>) {
        saveSamplesToFile(decisiveFile(ctx, mode), samples, maxCount = 4000)
    }

    fun loadDecisiveBuffer(ctx: Context, mode: BoardMode): ArrayList<com.jassilpt.alphazerochess.ai.TrainingSample> {
        return loadSamplesFromFile(decisiveFile(ctx, mode))
    }

    fun saveReplayBuffer(ctx: Context, mode: BoardMode, samples: List<com.jassilpt.alphazerochess.ai.TrainingSample>) {
        saveSamplesToFile(replayFile(ctx, mode), samples, maxCount = 4000)
    }

    fun loadReplayBuffer(ctx: Context, mode: BoardMode): ArrayList<com.jassilpt.alphazerochess.ai.TrainingSample> {
        return loadSamplesFromFile(replayFile(ctx, mode))
    }

    private fun saveSamplesToFile(
        f: File,
        samples: List<com.jassilpt.alphazerochess.ai.TrainingSample>,
        maxCount: Int
    ) {
        try {
            val toSave = samples.takeLast(maxCount)
            DataOutputStream(BufferedOutputStream(f.outputStream(), 32768)).use { out ->
                out.writeInt(toSave.size)
                for (s in toSave) {
                    out.writeFloat(s.targetZ)
                    out.writeInt(s.activeIndices.size)
                    for (idx in s.activeIndices) out.writeShort(idx)
                    out.writeInt(s.legalActions.size)
                    for (i in s.legalActions.indices) {
                        out.writeShort(s.legalActions[i])
                        out.writeFloat(s.targetPi[i])
                    }
                }
            }
        } catch (_: Exception) {
        }
    }

    private fun loadSamplesFromFile(f: File): ArrayList<com.jassilpt.alphazerochess.ai.TrainingSample> {
        val out = ArrayList<com.jassilpt.alphazerochess.ai.TrainingSample>()
        try {
            if (!f.exists()) return out
            DataInputStream(BufferedInputStream(f.inputStream(), 32768)).use { inp ->
                val count = inp.readInt()
                for (c in 0 until count) {
                    val z = inp.readFloat()
                    val aLen = inp.readInt()
                    val active = IntArray(aLen) { inp.readUnsignedShort() }
                    val lLen = inp.readInt()
                    val legal = IntArray(lLen)
                    val pi = FloatArray(lLen)
                    for (i in 0 until lLen) {
                        legal[i] = inp.readUnsignedShort()
                        pi[i] = inp.readFloat()
                    }
                    out.add(com.jassilpt.alphazerochess.ai.TrainingSample(active, legal, pi, z))
                }
            }
        } catch (_: Exception) {
        }
        return out
    }

    private const val PLAY_SESSION_MAGIC = 0x504C5931 // "PLY1"

    private fun playSessionFile(ctx: Context, mode: BoardMode) =
        File(ctx.filesDir, "play_session_${mode.name.lowercase()}.bin")

    fun savePlaySession(ctx: Context, mode: BoardMode, session: PlaySession) {
        try {
            val target = playSessionFile(ctx, mode)
            val tmp = File(ctx.filesDir, "play_session_${mode.name.lowercase()}.tmp")
            DataOutputStream(BufferedOutputStream(tmp.outputStream(), 8192)).use { out ->
                writePlaySession(out, session)
            }
            if (!tmp.renameTo(target)) {
                DataOutputStream(BufferedOutputStream(target.outputStream(), 8192)).use { out ->
                    writePlaySession(out, session)
                }
                tmp.delete()
            }
        } catch (_: Exception) {
        }
    }

    fun loadPlaySession(ctx: Context, mode: BoardMode): PlaySession? {
        return try {
            val f = playSessionFile(ctx, mode)
            if (!f.exists()) return null
            DataInputStream(BufferedInputStream(f.inputStream(), 8192)).use { inp ->
                readPlaySession(inp, mode)
            }
        } catch (_: Exception) {
            null
        }
    }

    fun writePlaySession(out: DataOutputStream, session: PlaySession) {
        out.writeInt(PLAY_SESSION_MAGIC)
        out.writeInt(session.humanSide)
        out.writeBoolean(session.flipped)
        out.writeFloat(session.evalWhite)
        out.writeInt(session.aiDepth)
        writeChessState(out, session.state)
        val hist = session.history.takeLast(500)
        out.writeInt(hist.size)
        for (h in hist) {
            writeChessState(out, h)
        }
        val thoughts = session.thoughts.take(32)
        out.writeInt(thoughts.size)
        for (t in thoughts) {
            out.writeInt(t.move.from)
            out.writeInt(t.move.to)
            out.writeUTF(t.algebraic)
            out.writeInt(t.visits)
            out.writeFloat(t.prior)
            out.writeFloat(t.qValue)
        }
    }

    fun readPlaySession(inp: DataInputStream, expectedMode: BoardMode): PlaySession? {
        if (inp.readInt() != PLAY_SESSION_MAGIC) return null
        val humanSide = inp.readInt()
        if (humanSide != 1 && humanSide != -1) return null
        val flipped = inp.readBoolean()
        val evalWhite = inp.readFloat()
        val aiDepth = inp.readInt()
        val state = readChessState(inp, expectedMode) ?: return null
        val histCount = inp.readInt()
        if (histCount < 0 || histCount > 1000) return null
        val history = ArrayList<ChessState>(histCount)
        for (i in 0 until histCount) {
            val hs = readChessState(inp, expectedMode) ?: return null
            history.add(hs)
        }
        val thoughtCount = inp.readInt()
        if (thoughtCount < 0 || thoughtCount > 64) return null
        val thoughts = ArrayList<MoveThought>(thoughtCount)
        for (i in 0 until thoughtCount) {
            val from = inp.readInt()
            val to = inp.readInt()
            val alg = inp.readUTF()
            val visits = inp.readInt()
            val prior = inp.readFloat()
            val qVal = inp.readFloat()
            thoughts.add(MoveThought(ChessMove(from, to), alg, visits, prior, qVal))
        }
        return PlaySession(
            humanSide = humanSide,
            flipped = flipped,
            state = state,
            history = history,
            selectedSq = -1,
            thoughts = thoughts,
            evalWhite = if (evalWhite.isFinite()) evalWhite else 0f,
            aiDepth = if (aiDepth in listOf(10, 25, 50, 100)) aiDepth else 50
        )
    }

    private fun writeChessState(out: DataOutputStream, s: ChessState) {
        out.writeInt(s.mode.ordinal)
        out.writeInt(s.board.size)
        for (sq in s.board) out.writeByte(sq)
        out.writeInt(s.turn)
        out.writeInt(s.castlingRights)
        out.writeInt(s.enPassantSq)
        out.writeInt(s.halfMoveClock)
        out.writeInt(s.ply)
        out.writeInt(s.lastMove?.from ?: -1)
        out.writeInt(s.lastMove?.to ?: -1)
    }

    private fun readChessState(inp: DataInputStream, expectedMode: BoardMode): ChessState? {
        val modeOrd = inp.readInt()
        if (modeOrd != expectedMode.ordinal) return null
        val boardLen = inp.readInt()
        if (boardLen != expectedMode.numSquares) return null
        val board = IntArray(boardLen) { inp.readByte().toInt() }
        val turn = inp.readInt()
        if (turn != 1 && turn != -1) return null
        val castling = inp.readInt()
        val ep = inp.readInt()
        val halfMove = inp.readInt()
        val ply = inp.readInt()
        val lastFrom = inp.readInt()
        val lastTo = inp.readInt()
        val lastMove = if (lastFrom in 0 until boardLen && lastTo in 0 until boardLen) {
            ChessMove(lastFrom, lastTo)
        } else null
        return ChessState(
            mode = expectedMode,
            board = board,
            turn = turn,
            castlingRights = castling,
            enPassantSq = ep,
            halfMoveClock = halfMove,
            ply = ply,
            lastMove = lastMove
        )
    }

    fun clearBrain(ctx: Context, mode: BoardMode) {
        brainBinFile(ctx, mode).delete()
        brainJsonFile(ctx, mode).delete()
        decisiveFile(ctx, mode).delete()
        replayFile(ctx, mode).delete()
        statsFile(ctx, mode).delete()
    }
}

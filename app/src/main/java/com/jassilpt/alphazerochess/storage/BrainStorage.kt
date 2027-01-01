package com.jassilpt.alphazerochess.storage

import android.content.Context
import com.jassilpt.alphazerochess.ai.ChessNet
import com.jassilpt.alphazerochess.engine.BoardMode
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

    fun clearBrain(ctx: Context, mode: BoardMode) {
        brainBinFile(ctx, mode).delete()
        brainJsonFile(ctx, mode).delete()
        decisiveFile(ctx, mode).delete()
        replayFile(ctx, mode).delete()
        statsFile(ctx, mode).delete()
    }
}

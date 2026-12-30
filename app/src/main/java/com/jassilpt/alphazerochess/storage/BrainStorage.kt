package com.jassilpt.alphazerochess.storage

import android.content.Context
import com.jassilpt.alphazerochess.ai.NeuralNet
import com.jassilpt.alphazerochess.engine.BoardMode
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

data class PersistedStats(
    val totalGames: Int = 0,
    val decisiveGames: Int = 0,
    val strengthPercent: Float = 0f,
    val estimatedElo: Int = 400,
    val winRateVsRandom: Float? = null,
    val winRateVsGreedy: Float? = null,
    val winRateVsPast: Float? = null,
    val wdlRandom: String? = null,
    val wdlGreedy: String? = null,
    val wdlPast: String? = null,
    val lastValLoss: Float? = null,
    val lastPolLoss: Float? = null,
    val strengthHistory: List<Float> = emptyList(),
    val lossHistory: List<Float> = emptyList()
)

object BrainStorage {
    private fun brainFile(ctx: Context, mode: BoardMode) =
        File(ctx.filesDir, "brain_${mode.name.lowercase()}.json")

    private fun statsFile(ctx: Context, mode: BoardMode) =
        File(ctx.filesDir, "stats_${mode.name.lowercase()}.json")

    fun saveBrain(ctx: Context, nn: NeuralNet, stats: PersistedStats) {
        try {
            brainFile(ctx, nn.mode).writeText(nn.toJsonString())
            val obj = JSONObject().apply {
                put("totalGames", stats.totalGames)
                put("decisiveGames", stats.decisiveGames)
                put("strengthPercent", stats.strengthPercent.toDouble())
                put("estimatedElo", stats.estimatedElo)
                if (stats.winRateVsRandom != null) put("winRateVsRandom", stats.winRateVsRandom.toDouble())
                if (stats.winRateVsGreedy != null) put("winRateVsGreedy", stats.winRateVsGreedy.toDouble())
                if (stats.winRateVsPast != null) put("winRateVsPast", stats.winRateVsPast.toDouble())
                if (stats.wdlRandom != null) put("wdlRandom", stats.wdlRandom)
                if (stats.wdlGreedy != null) put("wdlGreedy", stats.wdlGreedy)
                if (stats.wdlPast != null) put("wdlPast", stats.wdlPast)
                if (stats.lastValLoss != null) put("lastValLoss", stats.lastValLoss.toDouble())
                if (stats.lastPolLoss != null) put("lastPolLoss", stats.lastPolLoss.toDouble())
                put("strengthHistory", JSONArray(stats.strengthHistory.map { it.toDouble() }))
                put("lossHistory", JSONArray(stats.lossHistory.map { it.toDouble() }))
            }
            statsFile(ctx, nn.mode).writeText(obj.toString())
        } catch (_: Exception) {
        }
    }

    fun loadBrain(ctx: Context, nn: NeuralNet): PersistedStats {
        try {
            val bf = brainFile(ctx, nn.mode)
            if (bf.exists()) {
                nn.fromJsonString(bf.readText())
            }
            val sf = statsFile(ctx, nn.mode)
            if (sf.exists()) {
                val obj = JSONObject(sf.readText())
                val sHist = mutableListOf<Float>()
                val lHist = mutableListOf<Float>()
                obj.optJSONArray("strengthHistory")?.let { arr ->
                    for (i in 0 until arr.length()) sHist.add(arr.getDouble(i).toFloat())
                }
                obj.optJSONArray("lossHistory")?.let { arr ->
                    for (i in 0 until arr.length()) lHist.add(arr.getDouble(i).toFloat())
                }
                return PersistedStats(
                    totalGames = obj.optInt("totalGames", 0),
                    decisiveGames = obj.optInt("decisiveGames", 0),
                    strengthPercent = obj.optDouble("strengthPercent", 0.0).toFloat(),
                    estimatedElo = obj.optInt("estimatedElo", 400),
                    winRateVsRandom = if (obj.has("winRateVsRandom")) obj.getDouble("winRateVsRandom").toFloat() else null,
                    winRateVsGreedy = if (obj.has("winRateVsGreedy")) obj.getDouble("winRateVsGreedy").toFloat() else null,
                    winRateVsPast = if (obj.has("winRateVsPast")) obj.getDouble("winRateVsPast").toFloat() else null,
                    wdlRandom = if (obj.has("wdlRandom")) obj.getString("wdlRandom") else null,
                    wdlGreedy = if (obj.has("wdlGreedy")) obj.getString("wdlGreedy") else null,
                    wdlPast = if (obj.has("wdlPast")) obj.getString("wdlPast") else null,
                    lastValLoss = if (obj.has("lastValLoss")) obj.getDouble("lastValLoss").toFloat() else null,
                    lastPolLoss = if (obj.has("lastPolLoss")) obj.getDouble("lastPolLoss").toFloat() else null,
                    strengthHistory = sHist,
                    lossHistory = lHist
                )
            }
        } catch (_: Exception) {
        }
        return PersistedStats()
    }

    fun clearBrain(ctx: Context, mode: BoardMode) {
        brainFile(ctx, mode).delete()
        statsFile(ctx, mode).delete()
    }
}

package com.jassilpt.alphazerochess.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import android.widget.Toast
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.jassilpt.alphazerochess.engine.BoardMode
import com.jassilpt.alphazerochess.training.TrainingManager
import com.jassilpt.alphazerochess.training.TrainingService
import kotlin.math.abs
import kotlin.math.max

@Composable
fun TrainerScreen(
    onExportJson: () -> Unit,
    onImportJson: () -> Unit
) {
    val ctx = LocalContext.current
    val clipboard = LocalClipboardManager.current
    val state by TrainingManager.uiState.collectAsState()

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // 1. Mode Switcher (5x5 Mini vs 8x8 MLP vs 8x8 ResNet)
        Card(
            colors = CardDefaults.cardColors(containerColor = Color(0xFF131A2A)),
            shape = RoundedCornerShape(12.dp)
        ) {
            Column(modifier = Modifier.padding(12.dp)) {
                Text("Board Mode (Separate Saved Brains)", color = Color(0xFF94A3B8), fontSize = 12.sp)
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(5.dp)) {
                    for (m in BoardMode.entries) {
                        val selected = state.mode == m
                        Button(
                            onClick = { TrainingManager.switchMode(m) },
                            enabled = !state.isTraining && !state.isDistilling,
                            contentPadding = PaddingValues(horizontal = 3.dp, vertical = 6.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = if (selected) Color(0xFF6366F1) else Color(0xFF1E293B),
                                contentColor = Color.White,
                                disabledContainerColor = if (selected) Color(0xFF4F46E5) else Color(0xFF1E293B),
                                disabledContentColor = Color(0xFFCBD5E1)
                            ),
                            modifier = Modifier.weight(1f)
                        ) {
                            Text(
                                m.shortLabel,
                                fontSize = 10.sp,
                                lineHeight = 12.sp,
                                fontWeight = FontWeight.Bold,
                                color = Color.White,
                                maxLines = 2
                            )
                        }
                    }
                }
                if (state.mode == BoardMode.STANDARD_8X8_RESNET) {
                    Spacer(Modifier.height(8.dp))
                    Button(
                        onClick = { TrainingManager.distillResNetFromMlp(ctx) },
                        enabled = !state.isTraining && !state.isDistilling && state.mlpSteps > 0,
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 8.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = Color(0xFF0EA5E9),
                            contentColor = Color(0xFF0B0F19),
                            disabledContainerColor = Color(0xFF1E293B),
                            disabledContentColor = Color(0xFF64748B)
                        ),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text(
                            if (state.isDistilling) "Distilling 8×8 MLP → ResNet..."
                            else "⚡ Inherit from 8×8 MLP (Distill)",
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1
                        )
                    }
                    Spacer(Modifier.height(4.dp))
                    Text(
                        if (state.mlpSteps > 0)
                            "Teacher 8×8 MLP brain ready (${state.mlpSteps} NN steps) — transfers knowledge without touching MLP weights."
                        else
                            "No trained 8×8 MLP brain found yet (switch to 8×8 MLP & train or import first).",
                        color = Color(0xFF94A3B8),
                        fontSize = 11.sp
                    )
                }
                if (state.mode == BoardMode.STANDARD_8X8_SE_PRO) {
                    Spacer(Modifier.height(8.dp))
                    Button(
                        onClick = { TrainingManager.distillSeProFromResNet(ctx) },
                        enabled = !state.isTraining && !state.isDistilling && state.resNetSteps > 0,
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 8.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = Color(0xFF10B981),
                            contentColor = Color(0xFF0B0F19),
                            disabledContainerColor = Color(0xFF1E293B),
                            disabledContentColor = Color(0xFF64748B)
                        ),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text(
                            if (state.isDistilling) "Distilling 8×8 ResNet → SE-Pro..."
                            else "⚡ Inherit from 8×8 ResNet (Distill)",
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1
                        )
                    }
                    Spacer(Modifier.height(4.dp))
                    Text(
                        if (state.resNetSteps > 0)
                            "Teacher 8×8 ResNet brain ready (${state.resNetSteps} NN steps) — transfers policy & WDL value without touching ResNet weights."
                        else
                            "No trained 8×8 ResNet brain found yet (switch to 8×8 ResNet & train or import first).",
                        color = Color(0xFF94A3B8),
                        fontSize = 11.sp
                    )
                }
            }
        }

        // 2. AI Strength & Development Progress %
        Card(
            colors = CardDefaults.cardColors(containerColor = Color(0xFF131A2A)),
            shape = RoundedCornerShape(12.dp)
        ) {
            Column(modifier = Modifier.padding(14.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text("AI Strength", color = Color.White, fontWeight = FontWeight.Bold, fontSize = 15.sp)
                    Text(
                        "${state.strengthPercent.toInt()}% (Elo ~${state.estimatedElo})",
                        color = Color(0xFF10B981),
                        fontWeight = FontWeight.ExtraBold,
                        fontSize = 14.sp
                    )
                }
                Spacer(Modifier.height(8.dp))
                LinearProgressIndicator(
                    progress = { (state.strengthPercent / 100f).coerceIn(0f, 1f) },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(10.dp)
                        .clip(RoundedCornerShape(99.dp)),
                    color = Color(0xFF10B981),
                    trackColor = Color(0xFF0B0F19)
                )
                Spacer(Modifier.height(10.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    StatMiniBox(
                        label = "vs Random (L1)",
                        value = state.winRateVsRandom?.let { "${it.toInt()}%" } ?: "—",
                        sub = state.wdlRandom,
                        modifier = Modifier.weight(1f)
                    )
                    StatMiniBox(
                        label = "vs Greedy (L2)",
                        value = state.winRateVsGreedy?.let { "${it.toInt()}%" } ?: "—",
                        sub = state.wdlGreedy,
                        modifier = Modifier.weight(1f)
                    )
                }
                Spacer(Modifier.height(8.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    StatMiniBox(
                        label = "vs Tactical (L3)",
                        value = state.winRateVsTactical?.let { "${it.toInt()}%" } ?: "—",
                        sub = state.wdlTactical,
                        modifier = Modifier.weight(1f)
                    )
                    StatMiniBox(
                        label = "vs Past Self",
                        value = state.winRateVsPast?.let { "${it.toInt()}%" } ?: "—",
                        sub = state.wdlPast,
                        modifier = Modifier.weight(1f)
                    )
                }
                Spacer(Modifier.height(10.dp))
                OutlinedButton(
                    onClick = {
                        val report = TrainingManager.buildTrainingReport()
                        clipboard.setText(AnnotatedString(report))
                        Toast.makeText(ctx, "Report Card copied! Paste in chat.", Toast.LENGTH_SHORT).show()
                    },
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text("📋 Copy Report Card (Share Progress)", fontSize = 13.sp, color = Color(0xFF38BDF8), fontWeight = FontWeight.Bold)
                }
            }
        }

        // 3. Controls & MCTS Depth
        Card(
            colors = CardDefaults.cardColors(containerColor = Color(0xFF131A2A)),
            shape = RoundedCornerShape(12.dp)
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(
                        onClick = {
                            if (state.isTraining) TrainingService.stop(ctx)
                            else TrainingService.start(ctx)
                        },
                        enabled = !state.isDistilling,
                        colors = ButtonDefaults.buttonColors(
                            containerColor = if (state.isTraining) Color(0xFFF59E0B) else Color(0xFF10B981)
                        ),
                        modifier = Modifier.weight(1.3f)
                    ) {
                        Text(
                            if (state.isTraining) "Pause Training" else "Start Training",
                            fontWeight = FontWeight.Bold,
                            color = Color(0xFF0B0F19),
                            maxLines = 1
                        )
                    }
                    OutlinedButton(
                        onClick = { TrainingManager.runManualBenchmark(ctx) },
                        enabled = !state.isDistilling,
                        modifier = Modifier.weight(0.9f)
                    ) {
                        Text("Benchmark", fontSize = 12.sp, color = Color.White, maxLines = 1)
                    }
                }

                Text("MCTS Iterations (Thinking Depth): ${state.mctsDepth}", color = Color(0xFF94A3B8), fontSize = 12.sp)
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf(10, 25, 50, 100).forEach { depth ->
                        val active = state.mctsDepth == depth
                        OutlinedButton(
                            onClick = { TrainingManager.setMctsDepth(depth) },
                            modifier = Modifier.weight(1f),
                            colors = ButtonDefaults.outlinedButtonColors(
                                containerColor = if (active) Color(0xFF6366F1) else Color.Transparent,
                                contentColor = Color.White
                            )
                        ) {
                            Text("$depth", fontSize = 12.sp, color = Color.White)
                        }
                    }
                }

                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    StatMiniBox("Games", "${state.totalGames}", "Mates: ${state.decisiveGames}", Modifier.weight(1f))
                    StatMiniBox("NN Steps", "${state.trainingSteps}", null, Modifier.weight(1f))
                    StatMiniBox(
                        "Loss (V+P)",
                        if (state.lastValLoss != null && state.lastPolLoss != null)
                            String.format("%.2f", state.lastValLoss!! + state.lastPolLoss!!)
                        else "—",
                        null,
                        Modifier.weight(1f)
                    )
                }
            }
        }

        // 4. Live Self-Play Board
        Card(
            colors = CardDefaults.cardColors(containerColor = Color(0xFF131A2A)),
            shape = RoundedCornerShape(12.dp)
        ) {
            Column(modifier = Modifier.padding(14.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text("Live Self-Play Board", color = Color.White, fontWeight = FontWeight.Bold)
                    Switch(
                        checked = state.showLiveBoard,
                        onCheckedChange = { TrainingManager.setShowLiveBoard(it) }
                    )
                }
                if (state.showLiveBoard) {
                    Spacer(Modifier.height(8.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        val whitePct = ((state.liveEval + 1f) / 2f).coerceIn(0.05f, 0.95f)
                        Box(
                            modifier = Modifier
                                .width(14.dp)
                                .height(220.dp)
                                .clip(RoundedCornerShape(6.dp))
                                .background(Color(0xFF1E293B))
                                .border(1.dp, Color(0xFF27324D), RoundedCornerShape(6.dp)),
                            contentAlignment = Alignment.BottomCenter
                        ) {
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .fillMaxHeight(whitePct)
                                    .background(Color.White)
                            )
                        }
                        Spacer(Modifier.width(10.dp))
                        ChessBoardView(
                            state = state.liveState,
                            showCoords = false,
                            modifier = Modifier.width(240.dp)
                        )
                    }
                    Spacer(Modifier.height(6.dp))
                    Text(
                        "NN Eval: ${if (state.liveEval >= 0) "+" else ""}${String.format("%.2f", state.liveEval)} • Buffer: ${state.bufferSize} pos",
                        color = Color(0xFF94A3B8),
                        fontSize = 12.sp,
                        modifier = Modifier.align(Alignment.CenterHorizontally)
                    )
                    if (state.statusNote.isNotEmpty()) {
                        Text(
                            state.statusNote,
                            color = Color(0xFF38BDF8),
                            fontSize = 12.sp,
                            fontWeight = FontWeight.SemiBold,
                            modifier = Modifier.align(Alignment.CenterHorizontally).padding(top = 2.dp)
                        )
                    }
                }
            }
        }

        // 5. Emergent Piece Values
        Card(
            colors = CardDefaults.cardColors(containerColor = Color(0xFF131A2A)),
            shape = RoundedCornerShape(12.dp)
        ) {
            Column(modifier = Modifier.padding(14.dp)) {
                Text("Emergent Piece Values (Zero-Hint Probe)", color = Color.White, fontWeight = FontWeight.Bold)
                Spacer(Modifier.height(8.dp))
                val names = listOf(5 to "♕ Queen", 4 to "♖ Rook", 3 to "♗ Bishop", 2 to "♘ Knight", 1 to "♙ Pawn")
                val maxAbs = max(0.25f, state.emergentPieceValues.values.maxOfOrNull { abs(it) } ?: 0.25f)
                for ((pType, label) in names) {
                    val v = state.emergentPieceValues[pType] ?: 0f
                    val frac = (v / maxAbs).coerceIn(0f, 1f)
                    Row(
                        modifier = Modifier.fillMaxWidth().padding(vertical = 3.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(label, color = Color(0xFFE2E8F0), fontSize = 13.sp, modifier = Modifier.width(82.dp))
                        LinearProgressIndicator(
                            progress = { frac },
                            modifier = Modifier.weight(1f).height(8.dp).clip(RoundedCornerShape(99.dp)),
                            color = Color(0xFF6366F1),
                            trackColor = Color(0xFF0B0F19)
                        )
                        Text(
                            String.format("%+.2f", v),
                            color = Color(0xFF10B981),
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Bold,
                            modifier = Modifier.width(52.dp).padding(start = 6.dp)
                        )
                    }
                }
            }
        }

        // 6. Progress Chart
        Card(
            colors = CardDefaults.cardColors(containerColor = Color(0xFF131A2A)),
            shape = RoundedCornerShape(12.dp)
        ) {
            var showAllTime by remember { mutableStateOf(true) }
            val displayStrength = if (showAllTime && state.lifetimeStrengthHistory.isNotEmpty()) {
                state.lifetimeStrengthHistory
            } else {
                state.strengthHistory
            }
            val displayLoss = if (showAllTime && state.lifetimeLossHistory.isNotEmpty()) {
                state.lifetimeLossHistory
            } else {
                state.lossHistory
            }
            Column(modifier = Modifier.padding(14.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text("Strength % & Loss Progress", color = Color.White, fontWeight = FontWeight.Bold)
                    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        listOf(true to "All-Time", false to "Recent").forEach { (allTimeOpt, label) ->
                            val active = showAllTime == allTimeOpt
                            OutlinedButton(
                                onClick = { showAllTime = allTimeOpt },
                                contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp),
                                colors = ButtonDefaults.outlinedButtonColors(
                                    containerColor = if (active) Color(0xFF6366F1) else Color.Transparent,
                                    contentColor = Color.White
                                ),
                                modifier = Modifier.height(28.dp)
                            ) {
                                Text(label, fontSize = 11.sp, color = Color.White, maxLines = 1)
                            }
                        }
                    }
                }
                Spacer(Modifier.height(4.dp))
                val summary = if (displayStrength.size >= 2) {
                    val startS = displayStrength.first().toInt()
                    val endS = displayStrength.last().toInt()
                    val peakS = (displayStrength.maxOrNull() ?: 0f).toInt()
                    "🟢 Strength: $startS% → $endS% (Peak $peakS%)   🟣 Loss"
                } else {
                    "🟢 Strength (0–100%)   🟣 Total Loss"
                }
                Text(summary, color = Color(0xFF94A3B8), fontSize = 11.sp)
                Spacer(Modifier.height(8.dp))
                ProgressChart(
                    strengthHist = displayStrength,
                    lossHist = displayLoss,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(130.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(Color(0xFF0B0F19))
                )
            }
        }

        // 7. Persistence & Reset
        Card(
            colors = CardDefaults.cardColors(containerColor = Color(0xFF131A2A)),
            shape = RoundedCornerShape(12.dp)
        ) {
            Row(
                modifier = Modifier.padding(12.dp).fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                OutlinedButton(
                    onClick = onExportJson,
                    enabled = !state.isDistilling,
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 8.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Export JSON", fontSize = 12.sp, color = Color.White, maxLines = 1)
                }
                OutlinedButton(
                    onClick = onImportJson,
                    enabled = !state.isDistilling,
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 8.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Import JSON", fontSize = 12.sp, color = Color.White, maxLines = 1)
                }
                OutlinedButton(
                    onClick = { TrainingManager.resetBrain(ctx) },
                    enabled = !state.isDistilling,
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 8.dp),
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = Color(0xFFF43F5E)),
                    modifier = Modifier.weight(0.8f)
                ) {
                    Text("Reset", fontSize = 12.sp, maxLines = 1)
                }
            }
        }
    }
}

@Composable
private fun StatMiniBox(label: String, value: String, sub: String? = null, modifier: Modifier = Modifier) {
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(8.dp))
            .background(Color(0xFF0B0F19))
            .border(1.dp, Color(0xFF27324D), RoundedCornerShape(8.dp))
            .padding(8.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(label, color = Color(0xFF94A3B8), fontSize = 11.sp, maxLines = 1)
        Text(value, color = Color.White, fontWeight = FontWeight.Bold, fontSize = 15.sp, maxLines = 1)
        if (!sub.isNullOrEmpty()) {
            Text(sub, color = Color(0xFF64748B), fontSize = 10.sp, maxLines = 1)
        }
    }
}

@Composable
private fun ProgressChart(
    strengthHist: List<Float>,
    lossHist: List<Float>,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.padding(8.dp)) {
        val w = size.width
        val h = size.height
        drawLine(Color(0xFF1E293B), Offset(0f, h * 0.25f), Offset(w, h * 0.25f), strokeWidth = 1f)
        drawLine(Color(0xFF334155), Offset(0f, h * 0.50f), Offset(w, h * 0.50f), strokeWidth = 1.5f)
        drawLine(Color(0xFF1E293B), Offset(0f, h * 0.75f), Offset(w, h * 0.75f), strokeWidth = 1f)
        if (strengthHist.size >= 2) {
            val path = Path()
            strengthHist.forEachIndexed { idx, v ->
                val x = idx.toFloat() / (strengthHist.size - 1) * w
                val y = h - (v.coerceIn(0f, 100f) / 100f) * h
                if (idx == 0) path.moveTo(x, y) else path.lineTo(x, y)
            }
            drawPath(path, color = Color(0xFF10B981), style = Stroke(width = 4f))
        }
        if (lossHist.size >= 2) {
            val maxL = max(4f, lossHist.maxOrNull() ?: 4f)
            val path = Path()
            lossHist.forEachIndexed { idx, v ->
                val x = idx.toFloat() / (lossHist.size - 1) * w
                val y = h - (v.coerceIn(0f, maxL) / maxL) * h
                if (idx == 0) path.moveTo(x, y) else path.lineTo(x, y)
            }
            drawPath(path, color = Color(0xFF6366F1), style = Stroke(width = 3f))
        }
    }
}

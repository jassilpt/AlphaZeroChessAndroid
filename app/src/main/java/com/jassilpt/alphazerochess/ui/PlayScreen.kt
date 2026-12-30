package com.jassilpt.alphazerochess.ui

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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.jassilpt.alphazerochess.ai.MCTS
import com.jassilpt.alphazerochess.ai.MoveThought
import com.jassilpt.alphazerochess.engine.ChessEngine
import com.jassilpt.alphazerochess.engine.ChessState
import com.jassilpt.alphazerochess.training.TrainingManager
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
fun PlayScreen() {
    val trainerState by TrainingManager.uiState.collectAsState()
    val mode = trainerState.mode
    val scope = rememberCoroutineScope()

    var humanSide by remember { mutableIntStateOf(1) }
    var flipped by remember { mutableStateOf(false) }
    var playState by remember(mode) { mutableStateOf(ChessEngine.createInitialState(mode)) }
    val history = remember(mode) { mutableStateListOf<ChessState>() }
    var selectedSq by remember(mode) { mutableIntStateOf(-1) }
    var aiThinking by remember { mutableStateOf(false) }
    var thoughts by remember(mode) { mutableStateOf<List<MoveThought>>(emptyList()) }
    var evalWhite by remember(mode) { mutableStateOf(0f) }
    var aiDepth by remember { mutableIntStateOf(50) }

    val legalMoves = remember(playState) { ChessEngine.generateLegalMoves(playState) }
    val gameResult = remember(playState, legalMoves) {
        ChessEngine.getGameResult(playState, legalMovesOpt = legalMoves)
    }

    fun triggerAi() {
        if (aiThinking || gameResult != null) return
        aiThinking = true
        scope.launch {
            val res = withContext(Dispatchers.Default) {
                val nn = TrainingManager.getNet(mode).cloneForInference()
                MCTS.search(nn, playState, iterations = aiDepth, addDirichletNoise = false)
            }
            if (res.bestMove != null) {
                history.add(playState)
                evalWhite = if (playState.turn == 1) res.rootValue else -res.rootValue
                thoughts = res.thoughts.take(6)
                playState = ChessEngine.applyMove(playState, res.bestMove)
            }
            aiThinking = false
        }
    }

    LaunchedEffect(playState.turn, humanSide, mode) {
        if (playState.turn != humanSide && gameResult == null) {
            triggerAi()
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 6.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        // Top Status + Horizontal Eval Bar (just like reference screenshot)
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 4.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            val statusText = when {
                gameResult != null -> gameResult.reason
                aiThinking -> "Mini-AlphaZero thinking ($aiDepth sims)..."
                playState.turn == humanSide -> "Your turn (${if (humanSide == 1) "White" else "Black"})"
                else -> "AI turn..."
            }
            Text(
                text = statusText,
                color = Color(0xFF10B981),
                fontWeight = FontWeight.Bold,
                fontSize = 14.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f)
            )
            OutlinedButton(
                onClick = { flipped = !flipped },
                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                modifier = Modifier.height(32.dp)
            ) {
                Text("⇅ Flip", fontSize = 12.sp, color = Color.White)
            }
        }

        // Horizontal Evaluation Bar
        val whitePct = ((evalWhite + 1f) / 2f).coerceIn(0.05f, 0.95f)
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 4.dp)
                .height(8.dp)
                .clip(RoundedCornerShape(4.dp))
                .background(Color(0xFF1E293B))
                .border(1.dp, Color(0xFF334155), RoundedCornerShape(4.dp))
        ) {
            Box(
                modifier = Modifier
                    .fillMaxHeight()
                    .fillMaxWidth(whitePct)
                    .background(Color.White)
            )
        }

        // Full-Width Large Chessboard
        ChessBoardView(
            state = playState,
            flipped = flipped,
            selectedSq = selectedSq,
            legalMoves = legalMoves,
            onSquareClick = { sq ->
                if (!aiThinking && gameResult == null && playState.turn == humanSide) {
                    val move = if (selectedSq >= 0) {
                        legalMoves.find { it.from == selectedSq && it.to == sq }
                    } else null
                    if (move != null) {
                        history.add(playState)
                        playState = ChessEngine.applyMove(playState, move)
                        selectedSq = -1
                    } else if (playState.board[sq] * humanSide > 0) {
                        selectedSq = sq
                    } else {
                        selectedSq = -1
                    }
                }
            },
            modifier = Modifier.fillMaxWidth()
        )

        // Action Buttons Row (like AI Move / Side / Undo / Reset)
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Button(
                onClick = { triggerAi() },
                enabled = !aiThinking && gameResult == null,
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF2563EB)),
                contentPadding = PaddingValues(horizontal = 6.dp, vertical = 8.dp),
                modifier = Modifier.weight(1f)
            ) {
                Text("AI Move", fontSize = 12.sp, maxLines = 1, color = Color.White)
            }
            Button(
                onClick = {
                    humanSide = if (humanSide == 1) -1 else 1
                    flipped = (humanSide == -1)
                    playState = ChessEngine.createInitialState(mode)
                    history.clear()
                    selectedSq = -1
                    thoughts = emptyList()
                    evalWhite = 0f
                },
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF7C3AED)),
                contentPadding = PaddingValues(horizontal = 6.dp, vertical = 8.dp),
                modifier = Modifier.weight(1f)
            ) {
                Text(if (humanSide == 1) "As White" else "As Black", fontSize = 12.sp, maxLines = 1, color = Color.White)
            }
            Button(
                onClick = {
                    if (!aiThinking && history.isNotEmpty()) {
                        while (history.isNotEmpty()) {
                            playState = history.removeAt(history.lastIndex)
                            if (playState.turn == humanSide) break
                        }
                        selectedSq = -1
                    }
                },
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF334155)),
                contentPadding = PaddingValues(horizontal = 6.dp, vertical = 8.dp),
                modifier = Modifier.weight(1f)
            ) {
                Text("Undo", fontSize = 12.sp, maxLines = 1, color = Color.White)
            }
            Button(
                onClick = {
                    playState = ChessEngine.createInitialState(mode)
                    history.clear()
                    selectedSq = -1
                    thoughts = emptyList()
                    evalWhite = 0f
                },
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFDC2626)),
                contentPadding = PaddingValues(horizontal = 6.dp, vertical = 8.dp),
                modifier = Modifier.weight(1f)
            ) {
                Text("Reset", fontSize = 12.sp, maxLines = 1, color = Color.White)
            }
        }

        // AI MCTS Depth
        Card(
            colors = CardDefaults.cardColors(containerColor = Color(0xFF131A2A)),
            shape = RoundedCornerShape(10.dp)
        ) {
            Column(modifier = Modifier.padding(10.dp)) {
                Text("AI MCTS Depth: $aiDepth sims", color = Color(0xFF94A3B8), fontSize = 12.sp)
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf(10, 25, 50, 100).forEach { d ->
                        val active = aiDepth == d
                        OutlinedButton(
                            onClick = { aiDepth = d },
                            modifier = Modifier.weight(1f),
                            colors = ButtonDefaults.outlinedButtonColors(
                                containerColor = if (active) Color(0xFF6366F1) else Color.Transparent,
                                contentColor = Color.White
                            )
                        ) {
                            Text("$d", fontSize = 12.sp, color = Color.White)
                        }
                    }
                }
            }
        }

        // Live MCTS Thought Panel
        Card(
            colors = CardDefaults.cardColors(containerColor = Color(0xFF131A2A)),
            shape = RoundedCornerShape(10.dp)
        ) {
            Column(modifier = Modifier.padding(12.dp)) {
                Text("Live MCTS Thought Panel", color = Color.White, fontWeight = FontWeight.Bold)
                Spacer(Modifier.height(8.dp))
                if (thoughts.isEmpty()) {
                    Text("Waiting for AI move...", color = Color(0xFF94A3B8), fontSize = 13.sp)
                } else {
                    Row(modifier = Modifier.fillMaxWidth().padding(bottom = 4.dp)) {
                        Text("Move", color = Color(0xFF94A3B8), fontSize = 12.sp, modifier = Modifier.weight(1f))
                        Text("Visits (N)", color = Color(0xFF94A3B8), fontSize = 12.sp, modifier = Modifier.weight(1f))
                        Text("Prior (P%)", color = Color(0xFF94A3B8), fontSize = 12.sp, modifier = Modifier.weight(1f))
                        Text("Value (Q)", color = Color(0xFF94A3B8), fontSize = 12.sp, modifier = Modifier.weight(1f))
                    }
                    for (t in thoughts) {
                        val qColor = when {
                            t.qValue > 0.1f -> Color(0xFF10B981)
                            t.qValue < -0.1f -> Color(0xFFF43F5E)
                            else -> Color.White
                        }
                        Row(modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
                            Text(t.algebraic, color = Color.White, fontWeight = FontWeight.Bold, fontSize = 13.sp, modifier = Modifier.weight(1f))
                            Text("${t.visits}", color = Color.White, fontSize = 13.sp, modifier = Modifier.weight(1f))
                            Text(String.format("%.1f%%", t.prior * 100f), color = Color.White, fontSize = 13.sp, modifier = Modifier.weight(1f))
                            Text(String.format("%+.2f", t.qValue), color = qColor, fontWeight = FontWeight.Bold, fontSize = 13.sp, modifier = Modifier.weight(1f))
                        }
                    }
                }
            }
        }
    }
}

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
import com.jassilpt.alphazerochess.engine.BoardMode
import com.jassilpt.alphazerochess.engine.ChessEngine
import com.jassilpt.alphazerochess.engine.ChessState
import com.jassilpt.alphazerochess.training.TrainingManager
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class PlaySession(
    val humanSide: Int = 1,
    val flipped: Boolean = false,
    val state: ChessState,
    val history: List<ChessState> = emptyList(),
    val selectedSq: Int = -1,
    val thoughts: List<MoveThought> = emptyList(),
    val evalWhite: Float = 0f,
    val aiDepth: Int = 50
)

object PlayStateHolder {
    private val sessions = mutableMapOf<BoardMode, MutableStateFlow<PlaySession>>()

    fun flowFor(mode: BoardMode): MutableStateFlow<PlaySession> {
        return sessions.getOrPut(mode) {
            MutableStateFlow(PlaySession(state = ChessEngine.createInitialState(mode)))
        }
    }
}

@Composable
fun PlayScreen() {
    val trainerState by TrainingManager.uiState.collectAsState()
    val mode = trainerState.mode
    val scope = rememberCoroutineScope()

    val sessionFlow = remember(mode) { PlayStateHolder.flowFor(mode) }
    val session by sessionFlow.collectAsState()
    var aiThinking by remember { mutableStateOf(false) }

    val playState = session.state
    val legalMoves = remember(playState) { ChessEngine.generateLegalMoves(playState) }
    val gameResult = remember(playState, legalMoves) {
        ChessEngine.getGameResult(playState, legalMovesOpt = legalMoves)
    }

    fun triggerAi() {
        if (aiThinking || gameResult != null) return
        aiThinking = true
        val currentState = sessionFlow.value.state
        val depth = sessionFlow.value.aiDepth
        scope.launch {
            val res = withContext(Dispatchers.Default) {
                val nn = TrainingManager.getNet(mode).cloneForInference()
                MCTS.search(nn, currentState, iterations = depth, addDirichletNoise = false)
            }
            if (res.bestMove != null) {
                val cur = sessionFlow.value
                val newWhiteEval = if (cur.state.turn == 1) res.rootValue else -res.rootValue
                sessionFlow.value = cur.copy(
                    history = cur.history + cur.state,
                    evalWhite = newWhiteEval,
                    thoughts = res.thoughts.take(6),
                    state = ChessEngine.applyMove(cur.state, res.bestMove)
                )
            }
            aiThinking = false
        }
    }

    LaunchedEffect(playState.turn, session.humanSide, mode) {
        if (playState.turn != session.humanSide && gameResult == null) {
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
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 4.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            val statusText = when {
                gameResult != null -> gameResult.reason
                aiThinking -> "Mini-AlphaZero thinking (${session.aiDepth} sims)..."
                playState.turn == session.humanSide -> "Your turn (${if (session.humanSide == 1) "White" else "Black"})"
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
                onClick = { sessionFlow.value = session.copy(flipped = !session.flipped) },
                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                modifier = Modifier.height(32.dp)
            ) {
                Text("⇅ Flip", fontSize = 12.sp, color = Color.White)
            }
        }

        val whitePct = ((session.evalWhite + 1f) / 2f).coerceIn(0.05f, 0.95f)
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

        ChessBoardView(
            state = playState,
            flipped = session.flipped,
            selectedSq = session.selectedSq,
            legalMoves = legalMoves,
            onSquareClick = { sq ->
                if (!aiThinking && gameResult == null && playState.turn == session.humanSide) {
                    val move = if (session.selectedSq >= 0) {
                        legalMoves.find { it.from == session.selectedSq && it.to == sq }
                    } else null
                    if (move != null) {
                        sessionFlow.value = session.copy(
                            history = session.history + playState,
                            state = ChessEngine.applyMove(playState, move),
                            selectedSq = -1
                        )
                    } else if (playState.board[sq] * session.humanSide > 0) {
                        sessionFlow.value = session.copy(selectedSq = sq)
                    } else {
                        sessionFlow.value = session.copy(selectedSq = -1)
                    }
                }
            },
            modifier = Modifier.fillMaxWidth()
        )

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
                    val newSide = if (session.humanSide == 1) -1 else 1
                    sessionFlow.value = PlaySession(
                        humanSide = newSide,
                        flipped = (newSide == -1),
                        state = ChessEngine.createInitialState(mode),
                        aiDepth = session.aiDepth
                    )
                },
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF7C3AED)),
                contentPadding = PaddingValues(horizontal = 6.dp, vertical = 8.dp),
                modifier = Modifier.weight(1f)
            ) {
                Text(if (session.humanSide == 1) "As White" else "As Black", fontSize = 12.sp, maxLines = 1, color = Color.White)
            }
            Button(
                onClick = {
                    if (!aiThinking && session.history.isNotEmpty()) {
                        val h = session.history.toMutableList()
                        var restored = session.state
                        while (h.isNotEmpty()) {
                            restored = h.removeAt(h.lastIndex)
                            if (restored.turn == session.humanSide) break
                        }
                        sessionFlow.value = session.copy(
                            state = restored,
                            history = h,
                            selectedSq = -1
                        )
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
                    sessionFlow.value = PlaySession(
                        humanSide = session.humanSide,
                        flipped = session.flipped,
                        state = ChessEngine.createInitialState(mode),
                        aiDepth = session.aiDepth
                    )
                },
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFDC2626)),
                contentPadding = PaddingValues(horizontal = 6.dp, vertical = 8.dp),
                modifier = Modifier.weight(1f)
            ) {
                Text("Reset", fontSize = 12.sp, maxLines = 1, color = Color.White)
            }
        }

        Card(
            colors = CardDefaults.cardColors(containerColor = Color(0xFF131A2A)),
            shape = RoundedCornerShape(10.dp)
        ) {
            Column(modifier = Modifier.padding(10.dp)) {
                Text("AI MCTS Depth: ${session.aiDepth} sims", color = Color(0xFF94A3B8), fontSize = 12.sp)
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf(10, 25, 50, 100).forEach { d ->
                        val active = session.aiDepth == d
                        OutlinedButton(
                            onClick = { sessionFlow.value = session.copy(aiDepth = d) },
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

        Card(
            colors = CardDefaults.cardColors(containerColor = Color(0xFF131A2A)),
            shape = RoundedCornerShape(10.dp)
        ) {
            Column(modifier = Modifier.padding(12.dp)) {
                Text("Live MCTS Thought Panel", color = Color.White, fontWeight = FontWeight.Bold)
                Spacer(Modifier.height(8.dp))
                if (session.thoughts.isEmpty()) {
                    Text("Waiting for AI move...", color = Color(0xFF94A3B8), fontSize = 13.sp)
                } else {
                    Row(modifier = Modifier.fillMaxWidth().padding(bottom = 4.dp)) {
                        Text("Move", color = Color(0xFF94A3B8), fontSize = 12.sp, modifier = Modifier.weight(1f))
                        Text("Visits (N)", color = Color(0xFF94A3B8), fontSize = 12.sp, modifier = Modifier.weight(1f))
                        Text("Prior (P%)", color = Color(0xFF94A3B8), fontSize = 12.sp, modifier = Modifier.weight(1f))
                        Text("Value (Q)", color = Color(0xFF94A3B8), fontSize = 12.sp, modifier = Modifier.weight(1f))
                    }
                    for (t in session.thoughts) {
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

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
import android.content.Context
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.jassilpt.alphazerochess.ai.MCTS
import com.jassilpt.alphazerochess.ai.MoveThought
import com.jassilpt.alphazerochess.ai.SearchNode
import com.jassilpt.alphazerochess.engine.BoardMode
import com.jassilpt.alphazerochess.engine.ChessEngine
import com.jassilpt.alphazerochess.engine.ChessMove
import com.jassilpt.alphazerochess.engine.ChessState
import com.jassilpt.alphazerochess.storage.BrainStorage
import com.jassilpt.alphazerochess.training.TrainingManager
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.Executors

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
    private val searchTrees = mutableMapOf<BoardMode, SearchNode?>()
    private val saveExecutor = Executors.newSingleThreadExecutor()

    fun flowFor(ctx: Context, mode: BoardMode): MutableStateFlow<PlaySession> {
        val appCtx = ctx.applicationContext
        synchronized(sessions) {
            return sessions.getOrPut(mode) {
                val restored = BrainStorage.loadPlaySession(appCtx, mode)
                MutableStateFlow(restored ?: PlaySession(state = ChessEngine.createInitialState(mode)))
            }
        }
    }

    fun getTree(mode: BoardMode): SearchNode? = synchronized(sessions) { searchTrees[mode] }

    fun setTree(mode: BoardMode, node: SearchNode?) {
        synchronized(sessions) { searchTrees[mode] = node }
    }

    fun advanceTree(mode: BoardMode, move: ChessMove?) {
        synchronized(sessions) {
            searchTrees[mode] = MCTS.advanceTree(searchTrees[mode], move)
        }
    }

    fun update(ctx: Context, mode: BoardMode, persist: Boolean = true, transform: (PlaySession) -> PlaySession) {
        val appCtx = ctx.applicationContext
        val flow = flowFor(appCtx, mode)
        synchronized(sessions) {
            flow.value = transform(flow.value)
        }
        if (persist) {
            saveExecutor.execute {
                val snapshot = flow.value
                BrainStorage.savePlaySession(appCtx, mode, snapshot)
            }
        }
    }
}

private fun buildHistoryHashes(state: ChessState, history: List<ChessState>): HashMap<Long, Int> {
    val map = HashMap<Long, Int>(history.size + 4)
    for (h in history) {
        val hash = h.positionHash()
        map[hash] = (map[hash] ?: 0) + 1
    }
    val curHash = state.positionHash()
    map[curHash] = (map[curHash] ?: 0) + 1
    return map
}

@Composable
fun PlayScreen() {
    val context = LocalContext.current
    val appCtx = remember(context) { context.applicationContext }
    val trainerState by TrainingManager.uiState.collectAsState()
    val mode = trainerState.mode
    val scope = rememberCoroutineScope()

    val sessionFlow = remember(mode) { PlayStateHolder.flowFor(appCtx, mode) }
    val session by sessionFlow.collectAsState()
    var aiThinking by remember { mutableStateOf(false) }

    val playState = session.state
    val legalMoves = remember(playState) { ChessEngine.generateLegalMoves(playState) }
    val historyHashes = remember(playState, session.history) { buildHistoryHashes(playState, session.history) }
    val gameResult = remember(playState, legalMoves, historyHashes) {
        val repCount = historyHashes[playState.positionHash()] ?: 1
        ChessEngine.getGameResult(playState, repetitionCount = repCount, legalMovesOpt = legalMoves)
    }

    fun triggerAi() {
        if (aiThinking || gameResult != null) return
        aiThinking = true
        val currentState = sessionFlow.value.state
        val depth = sessionFlow.value.aiDepth
        val repSnapshot = historyHashes
        val cachedTree = PlayStateHolder.getTree(mode)
        scope.launch {
            val res = withContext(Dispatchers.Default) {
                TrainingManager.init(appCtx)
                val nn = TrainingManager.getNet(mode).cloneForInference()
                MCTS.search(
                    nn = nn,
                    rootState = currentState,
                    iterations = depth,
                    addDirichletNoise = false,
                    reuseNode = cachedTree,
                    historyHashes = repSnapshot
                )
            }
            if (res.bestMove != null) {
                PlayStateHolder.update(appCtx, mode) { cur ->
                    if (cur.state !== currentState) cur
                    else {
                        PlayStateHolder.setTree(mode, MCTS.advanceTree(res.rootNode, res.bestMove))
                        val newWhiteEval = if (cur.state.turn == 1) res.rootValue else -res.rootValue
                        cur.copy(
                            history = cur.history + cur.state,
                            evalWhite = newWhiteEval,
                            thoughts = res.thoughts.take(6),
                            state = ChessEngine.applyMove(cur.state, res.bestMove)
                        )
                    }
                }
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
                onClick = { PlayStateHolder.update(appCtx, mode) { it.copy(flipped = !it.flipped) } },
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
                        PlayStateHolder.update(appCtx, mode, persist = true) { cur ->
                            PlayStateHolder.advanceTree(mode, move)
                            cur.copy(
                                history = cur.history + cur.state,
                                state = ChessEngine.applyMove(cur.state, move),
                                selectedSq = -1
                            )
                        }
                    } else if (playState.board[sq] * session.humanSide > 0) {
                        PlayStateHolder.update(appCtx, mode, persist = false) { it.copy(selectedSq = sq) }
                    } else {
                        PlayStateHolder.update(appCtx, mode, persist = false) { it.copy(selectedSq = -1) }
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
                    if (!aiThinking) {
                        PlayStateHolder.setTree(mode, null)
                        PlayStateHolder.update(appCtx, mode) { cur ->
                            val newSide = if (cur.humanSide == 1) -1 else 1
                            PlaySession(
                                humanSide = newSide,
                                flipped = (newSide == -1),
                                state = ChessEngine.createInitialState(mode),
                                aiDepth = cur.aiDepth
                            )
                        }
                    }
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
                        PlayStateHolder.setTree(mode, null)
                        PlayStateHolder.update(appCtx, mode) { cur ->
                            if (cur.history.isEmpty()) cur
                            else {
                                val h = cur.history.toMutableList()
                                var restored = cur.state
                                while (h.isNotEmpty()) {
                                    restored = h.removeAt(h.lastIndex)
                                    if (restored.turn == cur.humanSide) break
                                }
                                cur.copy(
                                    state = restored,
                                    history = h,
                                    selectedSq = -1
                                )
                            }
                        }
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
                    if (!aiThinking) {
                        PlayStateHolder.setTree(mode, null)
                        PlayStateHolder.update(appCtx, mode) { cur ->
                            PlaySession(
                                humanSide = cur.humanSide,
                                flipped = cur.flipped,
                                state = ChessEngine.createInitialState(mode),
                                aiDepth = cur.aiDepth
                            )
                        }
                    }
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
                            onClick = { PlayStateHolder.update(appCtx, mode) { it.copy(aiDepth = d) } },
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

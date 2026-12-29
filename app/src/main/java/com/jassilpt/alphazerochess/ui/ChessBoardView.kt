package com.jassilpt.alphazerochess.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.jassilpt.alphazerochess.engine.BoardMode
import com.jassilpt.alphazerochess.engine.ChessEngine
import com.jassilpt.alphazerochess.engine.ChessMove
import com.jassilpt.alphazerochess.engine.ChessState

@Composable
fun ChessBoardView(
    state: ChessState,
    flipped: Boolean = false,
    selectedSq: Int = -1,
    legalMoves: List<ChessMove> = emptyList(),
    onSquareClick: ((Int) -> Unit)? = null,
    modifier: Modifier = Modifier
) {
    val size = state.mode.size
    val legalTargets = if (selectedSq >= 0) {
        legalMoves.filter { it.from == selectedSq }.map { it.to }.toSet()
    } else emptySet()

    val checkKingSq = if (ChessEngine.isInCheck(state.board, state.sizeOrDefault(), state.turn)) {
        ChessEngine.findKing(state.board, state.turn)
    } else -1

    val pieceFontSize = if (state.mode == BoardMode.MINI_5X5) 30.sp else 21.sp

    Column(
        modifier = modifier
            .aspectRatio(1f)
            .clip(RoundedCornerShape(10.dp))
            .border(2.dp, Color(0xFF27324D), RoundedCornerShape(10.dp))
    ) {
        for (vr in 0 until size) {
            Row(modifier = Modifier.weight(1f).fillMaxWidth()) {
                for (vc in 0 until size) {
                    val r = if (flipped) size - 1 - vr else vr
                    val c = if (flipped) size - 1 - vc else vc
                    val sq = r * size + c
                    val isLight = (r + c) % 2 == 0
                    val isSelected = (sq == selectedSq)
                    val isLast = state.lastMove?.let { it.from == sq || it.to == sq } == true
                    val isCheck = (sq == checkKingSq)
                    val isTarget = legalTargets.contains(sq)
                    val p = state.board[sq]

                    val bgColor = when {
                        isCheck -> Color(0xFFE11D48)
                        isSelected -> Color(0xFF6366F1)
                        isLast -> if (isLight) Color(0xFFD9C382) else Color(0xFFA88E4A)
                        isLight -> Color(0xFFCBD5E1)
                        else -> Color(0xFF64748B)
                    }

                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxHeight()
                            .background(bgColor)
                            .then(
                                if (onSquareClick != null) Modifier.clickable { onSquareClick(sq) }
                                else Modifier
                            ),
                        contentAlignment = Alignment.Center
                    ) {
                        if (p != 0) {
                            Text(
                                text = ChessEngine.pieceUnicode(p),
                                fontSize = pieceFontSize,
                                fontWeight = FontWeight.Bold,
                                color = if (p > 0) Color.White else Color(0xFF0F172A)
                            )
                        }
                        if (isTarget) {
                            if (p != 0) {
                                Box(
                                    modifier = Modifier
                                        .fillMaxSize(0.85f)
                                        .border(3.dp, Color(0x990F172A), CircleShape)
                                )
                            } else {
                                Box(
                                    modifier = Modifier
                                        .size(if (size == 5) 14.dp else 10.dp)
                                        .clip(CircleShape)
                                        .background(Color(0x880F172A))
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

private fun ChessState.sizeOrDefault(): Int = mode.size

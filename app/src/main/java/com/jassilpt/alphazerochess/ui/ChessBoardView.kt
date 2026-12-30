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
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shadow
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.jassilpt.alphazerochess.engine.BoardMode
import com.jassilpt.alphazerochess.engine.ChessEngine
import com.jassilpt.alphazerochess.engine.ChessMove
import com.jassilpt.alphazerochess.engine.ChessState
import kotlin.math.abs

@Composable
fun ChessBoardView(
    state: ChessState,
    flipped: Boolean = false,
    selectedSq: Int = -1,
    legalMoves: List<ChessMove> = emptyList(),
    showCoords: Boolean = true,
    onSquareClick: ((Int) -> Unit)? = null,
    modifier: Modifier = Modifier
) {
    val size = state.mode.size
    val legalTargets = if (selectedSq >= 0) {
        legalMoves.filter { it.from == selectedSq }.map { it.to }.toSet()
    } else emptySet()

    val checkKingSq = if (ChessEngine.isInCheck(state.board, size, state.turn)) {
        ChessEngine.findKing(state.board, state.turn)
    } else -1

    val pieceFontSize = if (state.mode == BoardMode.MINI_5X5) 36.sp else 27.sp

    val lightWood = Color(0xFFF0D9B5)
    val darkWood = Color(0xFFB58863)
    val lightLast = Color(0xFFCDD26A)
    val darkLast = Color(0xFFAAA23A)
    val selectedColor = Color(0xFFF6F669)
    val checkColor = Color(0xFFE11D48)

    Column(
        modifier = modifier
            .aspectRatio(1f)
            .clip(RoundedCornerShape(6.dp))
            .border(2.dp, Color(0xFF3B2F2F), RoundedCornerShape(6.dp))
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
                        isCheck -> checkColor
                        isSelected -> selectedColor
                        isLast -> if (isLight) lightLast else darkLast
                        isLight -> lightWood
                        else -> darkWood
                    }

                    val coordColor = if (isLight) darkWood else lightWood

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
                        if (showCoords && vc == 0) {
                            Text(
                                text = "${size - r}",
                                fontSize = 9.sp,
                                fontWeight = FontWeight.Bold,
                                color = coordColor,
                                modifier = Modifier
                                    .align(Alignment.TopStart)
                                    .padding(start = 2.dp, top = 1.dp)
                            )
                        }
                        if (showCoords && vr == size - 1) {
                            Text(
                                text = "${'a' + c}",
                                fontSize = 9.sp,
                                fontWeight = FontWeight.Bold,
                                color = coordColor,
                                modifier = Modifier
                                    .align(Alignment.BottomEnd)
                                    .padding(end = 2.dp, bottom = 1.dp)
                            )
                        }

                        if (p != 0) {
                            // Use solid glyphs for both sides with crisp shadows so White pops on cream wood
                            val solidGlyph = when (abs(p)) {
                                1 -> "♟"
                                2 -> "♞"
                                3 -> "♝"
                                4 -> "♜"
                                5 -> "♛"
                                6 -> "♚"
                                else -> ""
                            }
                            val isWhitePiece = p > 0
                            Text(
                                text = solidGlyph,
                                style = TextStyle(
                                    fontSize = pieceFontSize,
                                    fontWeight = FontWeight.Bold,
                                    color = if (isWhitePiece) Color(0xFFFFFFFF) else Color(0xFF1A1A1A),
                                    shadow = if (isWhitePiece) {
                                        Shadow(
                                            color = Color(0xFF1A1A1A),
                                            offset = Offset(0f, 1.5f),
                                            blurRadius = 4f
                                        )
                                    } else {
                                        Shadow(
                                            color = Color(0x55FFFFFF),
                                            offset = Offset(0f, 1f),
                                            blurRadius = 1f
                                        )
                                    }
                                )
                            )
                        }

                        if (isTarget) {
                            if (p != 0) {
                                Box(
                                    modifier = Modifier
                                        .fillMaxSize(0.86f)
                                        .border(3.dp, Color(0x881A1A1A), CircleShape)
                                )
                            } else {
                                Box(
                                    modifier = Modifier
                                        .size(if (size == 5) 14.dp else 11.dp)
                                        .clip(CircleShape)
                                        .background(Color(0x551A1A1A))
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

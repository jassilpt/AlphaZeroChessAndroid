package com.jassilpt.alphazerochess.engine

import kotlin.math.abs

enum class BoardMode(val size: Int, val shortLabel: String) {
    MINI_5X5(5, "5×5 Mini"),
    STANDARD_8X8(8, "8×8 MLP"),
    STANDARD_8X8_RESNET(8, "8×8 ResNet"),
    STANDARD_8X8_SE_PRO(8, "8×8 SE-Pro");

    val isStandard8x8: Boolean get() = size == 8
    val numSquares: Int get() = size * size
    val numActions: Int get() = numSquares * numSquares
    val nnInputSize: Int get() = 12 * numSquares + (if (isStandard8x8) 4 else 0)
    val maxHalfMoves: Int get() = if (this == MINI_5X5) 50 else 100
    val maxPlies: Int get() = if (this == MINI_5X5) 100 else 220
}

data class ChessMove(val from: Int, val to: Int)

data class GameResult(val outcome: Int, val reason: String)

class ChessState(
    val mode: BoardMode,
    val board: IntArray,
    val turn: Int, // 1 = White, -1 = Black
    val castlingRights: Int = 0, // bit 0: WK, 1: WQ, 2: BK, 3: BQ
    val enPassantSq: Int = -1,
    val halfMoveClock: Int = 0,
    val ply: Int = 0,
    val lastMove: ChessMove? = null
) {
    fun copy(): ChessState = ChessState(
        mode = mode,
        board = board.copyOf(),
        turn = turn,
        castlingRights = castlingRights,
        enPassantSq = enPassantSq,
        halfMoveClock = halfMoveClock,
        ply = ply,
        lastMove = lastMove
    )

    fun positionHash(): Long {
        var h = 1125899906842597L
        for (i in board.indices) {
            h = h * 31L + (board[i] + 7)
        }
        h = h * 31L + turn
        h = h * 31L + castlingRights
        h = h * 31L + enPassantSq
        return h
    }
}

object ChessEngine {
    const val EMPTY = 0
    const val PAWN = 1
    const val KNIGHT = 2
    const val BISHOP = 3
    const val ROOK = 4
    const val QUEEN = 5
    const val KING = 6

    private val KNIGHT_DELTAS = arrayOf(
        intArrayOf(-2, -1), intArrayOf(-2, 1),
        intArrayOf(-1, -2), intArrayOf(-1, 2),
        intArrayOf(1, -2), intArrayOf(1, 2),
        intArrayOf(2, -1), intArrayOf(2, 1)
    )
    private val BISHOP_DIRS = arrayOf(
        intArrayOf(-1, -1), intArrayOf(-1, 1),
        intArrayOf(1, -1), intArrayOf(1, 1)
    )
    private val ROOK_DIRS = arrayOf(
        intArrayOf(-1, 0), intArrayOf(1, 0),
        intArrayOf(0, -1), intArrayOf(0, 1)
    )
    private val ALL_DIRS = BISHOP_DIRS + ROOK_DIRS

    fun createInitialState(mode: BoardMode): ChessState {
        return if (mode == BoardMode.MINI_5X5) {
            val b = intArrayOf(
                -4, -2, -3, -5, -6,
                -1, -1, -1, -1, -1,
                 0,  0,  0,  0,  0,
                 1,  1,  1,  1,  1,
                 4,  2,  3,  5,  6
            )
            ChessState(mode, b, turn = 1, castlingRights = 0)
        } else {
            val b = intArrayOf(
                -4, -2, -3, -5, -6, -3, -2, -4,
                -1, -1, -1, -1, -1, -1, -1, -1,
                 0,  0,  0,  0,  0,  0,  0,  0,
                 0,  0,  0,  0,  0,  0,  0,  0,
                 0,  0,  0,  0,  0,  0,  0,  0,
                 0,  0,  0,  0,  0,  0,  0,  0,
                 1,  1,  1,  1,  1,  1,  1,  1,
                 4,  2,  3,  5,  6,  3,  2,  4
            )
            ChessState(mode, b, turn = 1, castlingRights = 0b1111)
        }
    }

    fun createRandomEndgameState(mode: BoardMode, rng: java.util.Random = java.util.Random()): ChessState {
        val size = mode.size
        val numSq = mode.numSquares
        while (true) {
            val b = IntArray(numSq)
            val wk = rng.nextInt(numSq)
            var bk: Int
            do {
                bk = rng.nextInt(numSq)
            } while (bk == wk || (kotlin.math.abs(wk / size - bk / size) <= 1 && kotlin.math.abs(wk % size - bk % size) <= 1))
            b[wk] = KING
            b[bk] = -KING

            val wCount = 1 + rng.nextInt(5)
            val bCount = 1 + rng.nextInt(5)
            for (side in intArrayOf(1, -1)) {
                val cnt = if (side == 1) wCount else bCount
                for (i in 0 until cnt) {
                    val pType = 1 + rng.nextInt(5) // Uniformly random P..Q (zero piece-value bias)
                    var sq = rng.nextInt(numSq)
                    var tries = 0
                    while ((b[sq] != EMPTY || (pType == PAWN && (sq / size == 0 || sq / size == size - 1))) && tries < 20) {
                        sq = rng.nextInt(numSq)
                        tries++
                    }
                    if (b[sq] == EMPTY && !(pType == PAWN && (sq / size == 0 || sq / size == size - 1))) {
                        b[sq] = pType * side
                    }
                }
            }

            val turn = if (rng.nextBoolean()) 1 else -1
            if (!isInCheck(b, size, -turn) && !hasInsufficientMaterial(b)) {
                val st = ChessState(mode, b, turn = turn, castlingRights = 0)
                if (generateLegalMoves(st).isNotEmpty()) return st
            }
        }
    }

    fun flipSquare(sq: Int, size: Int): Int {
        val r = sq / size
        val c = sq % size
        return (size - 1 - r) * size + c
    }

    fun moveToAction(move: ChessMove, turn: Int, mode: BoardMode): Int {
        val n = mode.numSquares
        return if (turn == 1) {
            move.from * n + move.to
        } else {
            flipSquare(move.from, mode.size) * n + flipSquare(move.to, mode.size)
        }
    }

    fun squareToAlgebraic(sq: Int, size: Int): String {
        val r = sq / size
        val c = sq % size
        val file = ('a' + c)
        val rank = size - r
        return "$file$rank"
    }

    fun moveToAlgebraic(move: ChessMove, size: Int): String {
        return "${squareToAlgebraic(move.from, size)}→${squareToAlgebraic(move.to, size)}"
    }

    fun pieceUnicode(piece: Int): String = when (piece) {
        1 -> "♙"
        2 -> "♘"
        3 -> "♗"
        4 -> "♖"
        5 -> "♕"
        6 -> "♔"
        -1 -> "♟"
        -2 -> "♞"
        -3 -> "♝"
        -4 -> "♜"
        -5 -> "♛"
        -6 -> "♚"
        else -> ""
    }

    fun findKing(board: IntArray, side: Int): Int {
        val target = KING * side
        for (i in board.indices) {
            if (board[i] == target) return i
        }
        return -1
    }

    fun isSquareAttacked(board: IntArray, size: Int, sq: Int, bySide: Int): Boolean {
        val r = sq / size
        val c = sq % size

        // Pawn attacks: bySide=1 (White) moves up (-1), so attacks from r+1
        val pr = r + bySide
        if (pr in 0 until size) {
            if (c > 0 && board[pr * size + c - 1] == PAWN * bySide) return true
            if (c < size - 1 && board[pr * size + c + 1] == PAWN * bySide) return true
        }

        // Knight
        val nPiece = KNIGHT * bySide
        for (d in KNIGHT_DELTAS) {
            val nr = r + d[0]
            val nc = c + d[1]
            if (nr in 0 until size && nc in 0 until size && board[nr * size + nc] == nPiece) return true
        }

        // King
        val kPiece = KING * bySide
        for (dr in -1..1) {
            for (dc in -1..1) {
                if (dr == 0 && dc == 0) continue
                val nr = r + dr
                val nc = c + dc
                if (nr in 0 until size && nc in 0 until size && board[nr * size + nc] == kPiece) return true
            }
        }

        // Diagonal sliders
        val bPiece = BISHOP * bySide
        val qPiece = QUEEN * bySide
        for (d in BISHOP_DIRS) {
            var nr = r + d[0]
            var nc = c + d[1]
            while (nr in 0 until size && nc in 0 until size) {
                val p = board[nr * size + nc]
                if (p != 0) {
                    if (p == bPiece || p == qPiece) return true
                    break
                }
                nr += d[0]
                nc += d[1]
            }
        }

        // Orthogonal sliders
        val rPiece = ROOK * bySide
        for (d in ROOK_DIRS) {
            var nr = r + d[0]
            var nc = c + d[1]
            while (nr in 0 until size && nc in 0 until size) {
                val p = board[nr * size + nc]
                if (p != 0) {
                    if (p == rPiece || p == qPiece) return true
                    break
                }
                nr += d[0]
                nc += d[1]
            }
        }

        return false
    }

    fun isInCheck(board: IntArray, size: Int, side: Int): Boolean {
        val kSq = findKing(board, side)
        if (kSq < 0) return true
        return isSquareAttacked(board, size, kSq, -side)
    }

    fun generateLegalMoves(state: ChessState): List<ChessMove> {
        val board = state.board
        val size = state.mode.size
        val turn = state.turn
        val moves = ArrayList<ChessMove>(32)

        fun tryAdd(from: Int, to: Int, isEnPassant: Boolean = false) {
            val savedFrom = board[from]
            val savedTo = board[to]
            var epCapturedSq = -1
            var savedEp = 0

            board[to] = savedFrom
            board[from] = EMPTY

            // Promotion to Queen
            val toRow = to / size
            if (savedFrom == PAWN && toRow == 0) board[to] = QUEEN
            if (savedFrom == -PAWN && toRow == size - 1) board[to] = -QUEEN

            if (isEnPassant) {
                epCapturedSq = (from / size) * size + (to % size)
                savedEp = board[epCapturedSq]
                board[epCapturedSq] = EMPTY
            }

            if (!isInCheck(board, size, turn)) {
                moves.add(ChessMove(from, to))
            }

            board[from] = savedFrom
            board[to] = savedTo
            if (epCapturedSq >= 0) board[epCapturedSq] = savedEp
        }

        for (sq in board.indices) {
            val p = board[sq]
            if (p * turn <= 0) continue
            val type = abs(p)
            val r = sq / size
            val c = sq % size

            when (type) {
                PAWN -> {
                    val dr = -turn
                    val nr = r + dr
                    if (nr in 0 until size) {
                        val fwd = nr * size + c
                        if (board[fwd] == EMPTY) {
                            tryAdd(sq, fwd)
                            // 8x8 double push from start rank
                            if (state.mode.isStandard8x8) {
                                val startRank = if (turn == 1) 6 else 1
                                if (r == startRank) {
                                    val dbl = (r + 2 * dr) * size + c
                                    if (board[dbl] == EMPTY) tryAdd(sq, dbl)
                                }
                            }
                        }
                        if (c > 0) {
                            val capL = nr * size + c - 1
                            if (board[capL] * turn < 0) tryAdd(sq, capL)
                            else if (capL == state.enPassantSq) tryAdd(sq, capL, isEnPassant = true)
                        }
                        if (c < size - 1) {
                            val capR = nr * size + c + 1
                            if (board[capR] * turn < 0) tryAdd(sq, capR)
                            else if (capR == state.enPassantSq) tryAdd(sq, capR, isEnPassant = true)
                        }
                    }
                }
                KNIGHT -> {
                    for (d in KNIGHT_DELTAS) {
                        val nr = r + d[0]
                        val nc = c + d[1]
                        if (nr in 0 until size && nc in 0 until size) {
                            val to = nr * size + nc
                            if (board[to] * turn <= 0) tryAdd(sq, to)
                        }
                    }
                }
                KING -> {
                    for (dr in -1..1) {
                        for (dc in -1..1) {
                            if (dr == 0 && dc == 0) continue
                            val nr = r + dr
                            val nc = c + dc
                            if (nr in 0 until size && nc in 0 until size) {
                                val to = nr * size + nc
                                if (board[to] * turn <= 0) tryAdd(sq, to)
                            }
                        }
                    }
                    // Castling (8x8 only)
                    if (state.mode.isStandard8x8 && !isInCheck(board, size, turn)) {
                        if (turn == 1 && sq == 60) {
                            if ((state.castlingRights and 1) != 0 &&
                                board[61] == EMPTY && board[62] == EMPTY && board[63] == ROOK &&
                                !isSquareAttacked(board, size, 61, -1) &&
                                !isSquareAttacked(board, size, 62, -1)
                            ) {
                                moves.add(ChessMove(60, 62))
                            }
                            if ((state.castlingRights and 2) != 0 &&
                                board[59] == EMPTY && board[58] == EMPTY && board[57] == EMPTY && board[56] == ROOK &&
                                !isSquareAttacked(board, size, 59, -1) &&
                                !isSquareAttacked(board, size, 58, -1)
                            ) {
                                moves.add(ChessMove(60, 58))
                            }
                        } else if (turn == -1 && sq == 4) {
                            if ((state.castlingRights and 4) != 0 &&
                                board[5] == EMPTY && board[6] == EMPTY && board[7] == -ROOK &&
                                !isSquareAttacked(board, size, 5, 1) &&
                                !isSquareAttacked(board, size, 6, 1)
                            ) {
                                moves.add(ChessMove(4, 6))
                            }
                            if ((state.castlingRights and 8) != 0 &&
                                board[3] == EMPTY && board[2] == EMPTY && board[1] == EMPTY && board[0] == -ROOK &&
                                !isSquareAttacked(board, size, 3, 1) &&
                                !isSquareAttacked(board, size, 2, 1)
                            ) {
                                moves.add(ChessMove(4, 2))
                            }
                        }
                    }
                }
                else -> {
                    val dirs = when (type) {
                        BISHOP -> BISHOP_DIRS
                        ROOK -> ROOK_DIRS
                        else -> ALL_DIRS
                    }
                    for (d in dirs) {
                        var nr = r + d[0]
                        var nc = c + d[1]
                        while (nr in 0 until size && nc in 0 until size) {
                            val to = nr * size + nc
                            val target = board[to]
                            if (target == EMPTY) {
                                tryAdd(sq, to)
                            } else {
                                if (target * turn < 0) tryAdd(sq, to)
                                break
                            }
                            nr += d[0]
                            nc += d[1]
                        }
                    }
                }
            }
        }
        return moves
    }

    fun applyMove(state: ChessState, move: ChessMove): ChessState {
        val size = state.mode.size
        val nb = state.board.copyOf()
        val p = nb[move.from]
        val type = abs(p)
        val captured = nb[move.to]

        var nextEp = -1
        var nextCastling = state.castlingRights

        // En passant capture
        if (type == PAWN && move.to == state.enPassantSq) {
            val capSq = (move.from / size) * size + (move.to % size)
            nb[capSq] = EMPTY
        }

        // Move piece
        nb[move.to] = p
        nb[move.from] = EMPTY

        // Promotion
        val toRow = move.to / size
        if (p == PAWN && toRow == 0) nb[move.to] = QUEEN
        if (p == -PAWN && toRow == size - 1) nb[move.to] = -QUEEN

        // 8x8 special updates
        if (state.mode.isStandard8x8) {
            // Double pawn push sets enPassantSq
            if (type == PAWN && abs(move.to / size - move.from / size) == 2) {
                nextEp = ((move.from / size + move.to / size) / 2) * size + (move.from % size)
            }
            // Castling rook move
            if (type == KING && abs(move.to - move.from) == 2) {
                when (move.to) {
                    62 -> { nb[61] = nb[63]; nb[63] = EMPTY }
                    58 -> { nb[59] = nb[56]; nb[56] = EMPTY }
                    6 -> { nb[5] = nb[7]; nb[7] = EMPTY }
                    2 -> { nb[3] = nb[0]; nb[0] = EMPTY }
                }
            }
            // Update castling rights
            if (move.from == 60 || move.to == 60) nextCastling = nextCastling and (1 or 2).inv()
            if (move.from == 63 || move.to == 63) nextCastling = nextCastling and 1.inv()
            if (move.from == 56 || move.to == 56) nextCastling = nextCastling and 2.inv()
            if (move.from == 4 || move.to == 4) nextCastling = nextCastling and (4 or 8).inv()
            if (move.from == 7 || move.to == 7) nextCastling = nextCastling and 4.inv()
            if (move.from == 0 || move.to == 0) nextCastling = nextCastling and 8.inv()
        }

        val resetClock = (type == PAWN || captured != EMPTY)
        return ChessState(
            mode = state.mode,
            board = nb,
            turn = -state.turn,
            castlingRights = nextCastling,
            enPassantSq = nextEp,
            halfMoveClock = if (resetClock) 0 else state.halfMoveClock + 1,
            ply = state.ply + 1,
            lastMove = move
        )
    }

    fun hasInsufficientMaterial(board: IntArray): Boolean {
        var wMinor = 0
        var bMinor = 0
        for (p in board) {
            if (p == EMPTY || abs(p) == KING) continue
            val a = abs(p)
            if (a == PAWN || a == ROOK || a == QUEEN) return false
            if (p > 0) wMinor++ else bMinor++
            if (wMinor > 1 || bMinor > 1) return false
        }
        return (wMinor + bMinor) <= 1
    }

    fun getGameResult(
        state: ChessState,
        repetitionCount: Int = 1,
        legalMovesOpt: List<ChessMove>? = null
    ): GameResult? {
        if (hasInsufficientMaterial(state.board)) {
            return GameResult(0, "Draw (Insufficient Material)")
        }
        if (repetitionCount >= 3) {
            return GameResult(0, "Draw (Threefold Repetition)")
        }
        if (state.halfMoveClock >= state.mode.maxHalfMoves) {
            return GameResult(0, "Draw (50-Move Rule)")
        }
        if (state.ply >= state.mode.maxPlies) {
            return GameResult(0, "Draw (Max Plies)")
        }
        val moves = legalMovesOpt ?: generateLegalMoves(state)
        if (moves.isEmpty()) {
            return if (isInCheck(state.board, state.mode.size, state.turn)) {
                val winner = -state.turn
                GameResult(winner, if (winner == 1) "Checkmate! White wins" else "Checkmate! Black wins")
            } else {
                GameResult(0, "Draw (Stalemate)")
            }
        }
        return null
    }
}

import os
import time
import chess
import numpy as np

TIME_LIMIT = 0.7  # the limit is 1.0 s, so keep a margin
VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
          chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
MATE = 100000
NET_WEIGHT = 0.5  # share of the network correction that is used


# Network weights, loaded once at import
with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.npz"),
             allow_pickle=False) as _f:
    W1, B1, W2, B2, W3, B3 = (_f[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3"))
B3 = float(B3[0])


class TimeUp(Exception):
    pass


def center_distance(square):
    file, rank = chess.square_file(square), chess.square_rank(square)
    return abs(file - 3.5) + abs(rank - 3.5)


def piece_bonus(piece_type, square, endgame):
    """Bonus for where a piece stands. square is seen from White's side."""
    file, rank = chess.square_file(square), chess.square_rank(square)
    center = 7 - center_distance(square)  # 0 in a corner, 6 in the middle
    if piece_type == chess.PAWN:
        if endgame:
            return (rank - 1) * 12
        bonus = (rank - 1) * 5
        if file in (3, 4):
            bonus += (rank - 1) * 8 - (15 if rank == 1 else 0)
        return bonus
    if piece_type == chess.KNIGHT:
        return int(center * 10) - 30 - (20 if rank == 0 else 0)
    if piece_type == chess.BISHOP:
        return int(center * 6) - 15 - (20 if rank == 0 else 0)
    if piece_type == chess.ROOK:
        return 20 if rank == 6 else 0
    if piece_type == chess.QUEEN:
        return int(center * 3) - 8
    if endgame:
        return int(center * 10) - 30
    if rank == 0:
        return 30 if file in (1, 2, 6) else 0
    return -30 * min(rank, 3)


# For every White pawn square: the squares where a Black pawn could stop it
FRONT = {}
for sq in chess.SQUARES:
    f, r = chess.square_file(sq), chess.square_rank(sq)
    FRONT[sq] = sum(chess.BB_SQUARES[x] for x in chess.SQUARES
                    if abs(chess.square_file(x) - f) <= 1 and chess.square_rank(x) > r)


def handwritten(board):
    """Positive score means the side to move is better."""
    minors_majors = board.occupied & ~board.pawns & ~board.kings
    endgame = chess.popcount(minors_majors) <= 4 or not board.queens
    score = 0
    material = [0, 0]
    for color in chess.COLORS:
        sign = 1 if color == chess.WHITE else -1
        flip = 0 if color == chess.WHITE else 56
        enemy_pawns = chess.flip_vertical(board.pawns & board.occupied_co[not color]) \
            if color == chess.BLACK else board.pawns & board.occupied_co[not color]
        own_pawns = board.pawns & board.occupied_co[color]
        total = 0
        for piece_type in chess.PIECE_TYPES:
            for square in chess.scan_forward(board.pieces_mask(piece_type, color)):
                white_square = square ^ flip
                file_mask = chess.BB_FILES[chess.square_file(square)]
                total += VALUES[piece_type]
                score += sign * piece_bonus(piece_type, white_square, endgame)
                if piece_type == chess.PAWN:
                    if not FRONT[white_square] & enemy_pawns:  # passed pawn
                        score += sign * (chess.square_rank(white_square) ** 2) * (6 if endgame else 3)
                    if chess.popcount(own_pawns & file_mask) > 1:  # doubled
                        score -= sign * 12
                elif piece_type == chess.ROOK and not own_pawns & file_mask:
                    score += sign * 25
                if piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
                    score += sign * 3 * chess.popcount(
                        board.attacks_mask(square) & ~board.occupied_co[color])
        if chess.popcount(board.bishops & board.occupied_co[color]) >= 2:
            score += sign * 30
        material[color] = total
        score += sign * total

    # When clearly winning an endgame, drive the enemy king to the edge
    lead = material[chess.WHITE] - material[chess.BLACK]
    if endgame and abs(lead) >= 300:
        winner = chess.WHITE if lead > 0 else chess.BLACK
        loser_king = board.king(not winner)
        push = 20 * center_distance(loser_king) - 10 * chess.square_distance(board.king(winner), loser_king)
        score += int(push) if winner == chess.WHITE else -int(push)

    return score if board.turn == chess.WHITE else -score


def correction(board):
    """What the network adds to the hand-written score, for the side to move."""
    us, them = [], []  # active network inputs from each side's point of view
    turn = board.turn
    masks = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    for color in chess.COLORS:
        own = color == turn
        for kind, mask in enumerate(masks):
            for square in chess.scan_forward(mask & board.occupied_co[color]):
                us.append((0 if own else 384) + kind * 64 + (square if turn else square ^ 56))
                them.append((384 if own else 0) + kind * 64 + (square ^ 56 if turn else square))
    hidden = np.concatenate((W1[us].sum(0) + B1, W1[them].sum(0) + B1))
    hidden.clip(0, 1, out=hidden)
    second = hidden @ W2 + B2
    second.clip(0, 1, out=second)
    return int(400 * (float(second @ W3) + B3))


def evaluate(board):
    return handwritten(board) + int(NET_WEIGHT * correction(board))


def move_order(board, move):
    """Try promotions and good captures first, so alpha-beta prunes more."""
    score = 0
    if board.is_capture(move):
        victim = board.piece_type_at(move.to_square) or chess.PAWN  # en passant
        attacker = board.piece_type_at(move.from_square)
        score += 10 * VALUES[victim] - VALUES[attacker] + 10000
    if move.promotion:
        score += VALUES[move.promotion] + 10000
    return score


KILLERS = {}  # ply -> quiet moves that caused a cut-off there


def ordered(board, moves, ply=None):
    killers = KILLERS.get(ply, [])
    return sorted(moves, key=lambda m: move_order(board, m) or (5000 if m in killers else 0),
                  reverse=True)


def check_time(deadline):
    if time.perf_counter() > deadline:
        raise TimeUp


def quiescence(board, alpha, beta, deadline):
    """Finish all captures before evaluating."""
    check_time(deadline)
    best = evaluate(board)
    if best >= beta:
        return best
    alpha = max(alpha, best)
    for move in ordered(board, board.generate_legal_captures()):
        board.push(move)
        score = -quiescence(board, -beta, -alpha, deadline)
        board.pop()
        if score >= beta:
            return score
        best = max(best, score)
        alpha = max(alpha, score)
    return best


def negamax(board, depth, alpha, beta, ply, deadline, can_pass=True):
    check_time(deadline)
    moves = list(board.legal_moves)
    in_check = board.is_check()
    if not moves:
        return -MATE + ply if in_check else 0  # checkmate or stalemate
    if board.is_insufficient_material() or board.halfmove_clock >= 100 or board.is_repetition(2):
        return 0
    if in_check:
        depth += 1  # look further when in check
    if depth <= 0:
        return quiescence(board, alpha, beta, deadline)

    # Null move: if passing is still good enough, skip this branch
    has_pieces = board.occupied_co[board.turn] & ~board.pawns & ~board.kings
    if can_pass and not in_check and depth >= 3 and has_pieces and abs(beta) < MATE - 100:
        board.push(chess.Move.null())
        score = -negamax(board, depth - 3, -beta, -beta + 1, ply + 1, deadline, False)
        board.pop()
        if score >= beta:
            return score

    best = -MATE
    for number, move in enumerate(ordered(board, moves, ply)):
        quiet = not board.is_capture(move) and not move.promotion
        board.push(move)
        # Late quiet moves get a shallower search first
        if number >= 4 and depth >= 3 and quiet and not in_check and not board.is_check():
            score = -negamax(board, depth - 2, -alpha - 1, -alpha, ply + 1, deadline)
            if score > alpha:
                score = -negamax(board, depth - 1, -beta, -alpha, ply + 1, deadline)
        else:
            score = -negamax(board, depth - 1, -beta, -alpha, ply + 1, deadline)
        board.pop()
        best = max(best, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            if quiet:
                KILLERS[ply] = [move] + KILLERS.get(ply, [])[:1]
            break
    return best


def get_move(fen: str) -> str:
    deadline = time.perf_counter() + TIME_LIMIT
    board = chess.Board(fen)
    KILLERS.clear()
    moves = ordered(board, board.legal_moves)
    best_move = moves[0]

    # Search 1 move deep, then 2, then 3... until time runs out
    try:
        for depth in range(1, 30):
            alpha = -MATE - 1
            current = moves[0]
            for move in moves:
                board.push(move)
                score = -negamax(board, depth - 1, -MATE - 1, -alpha, 1, deadline)
                board.pop()
                if score > alpha:
                    alpha, current = score, move
            best_move = current
            moves.remove(current)
            moves.insert(0, current)  # search the best move first next time
            if abs(alpha) > MATE - 100:
                break
    except TimeUp:
        pass  # keep the move from the last completed depth

    return best_move.uci()

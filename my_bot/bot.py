"""Chess960 bot: iterative-deepening PVS with SEE, razoring, improving LMR, and tapered bitboard eval."""
import gc
from itertools import islice
import math
import time

import chess

P, N, B, R, Q, K = range(1, 7)
INF = 10**9
MATE = 100_000
MATE_BOUND = 90_000
EXACT, LOWER, UPPER = 0, 1, 2
MAX_PLY = 64
TT_LIMIT = 150_000
EVAL_CACHE_LIMIT = 80_000
HISTORY_LIMIT = 30_000
LAST_STATS = {}

# Pre-bind hot bitboard constants to avoid module attribute lookups in inner loops
BB_SQUARES = tuple(chess.BB_SQUARES)
BB_FILES = tuple(chess.BB_FILES)
BB_RANKS = tuple(chess.BB_RANKS)
BB_KING_ATTACKS = tuple(chess.BB_KING_ATTACKS)
BB_FILE_A = chess.BB_FILE_A
BB_FILE_H = chess.BB_FILE_H
SQ_DIST = tuple(tuple(chess.square_distance(a, b) for b in range(64)) for a in range(64))

# ------------------------------------------------------------------ evaluation tables
VAL_MG = (0, 88, 335, 355, 485, 990, 0)
VAL_EG = (0, 118, 305, 325, 545, 970, 0)
PASSED_MG = (0, 5, 10, 16, 34, 65, 105, 0)
PASSED_EG = (0, 14, 22, 42, 72, 125, 195, 0)
ADJ = tuple((BB_FILES[f - 1] if f else 0) | (BB_FILES[f + 1] if f < 7 else 0) for f in range(8))


def _square_bonus(pt, f, r):
    """(middlegame, endgame) piece-square bonus for White on file f, rank r."""
    c = 6 - (abs(2 * f - 7) + abs(2 * r - 7)) // 2
    cf = 3 - abs(2 * f - 7) // 2
    if pt == P:
        mg = (0, 0, 3, 7, 16, 28, 50, 0)[r] + (cf * (r - 1) * 3 if 1 <= r <= 4 else 0)
        return mg, (0, 0, 2, 7, 14, 28, 45, 0)[r]
    if pt == N:
        return 12 * c - 32 - (15 if r == 0 else 0), 9 * c - 24
    if pt == B:
        return 7 * c - 14 - (12 if r == 0 else 0), 5 * c - 12
    if pt == R:
        return 5 * cf - 4 + (20 if r == 6 else 0), (12 if r == 6 else 0)
    if pt == Q:
        return 2 * c - 5, 7 * c - 18
    mg = (32, 6, -26, -48, -62, -72, -82, -92)[r] + (0, 22, 26, -6, -22, 0, 32, 16)[f]
    return mg, 13 * c - 32


MG = [[None] * 7, [None] * 7]
EG = [[None] * 7, [None] * 7]
for _pt in range(1, 7):
    for _color in (0, 1):
        _flip = 0 if _color else 56
        _pairs = [_square_bonus(_pt, (s ^ _flip) & 7, (s ^ _flip) >> 3) for s in range(64)]
        MG[_color][_pt] = tuple(VAL_MG[_pt] + a for a, _ in _pairs)
        EG[_color][_pt] = tuple(VAL_EG[_pt] + b for _, b in _pairs)

FRONT = [[0] * 64, [0] * 64]
for _s in range(64):
    _f, _r = _s & 7, _s >> 3
    _span = BB_FILES[_f] | ADJ[_f]
    for _x in range(8):
        if _x > _r:
            FRONT[1][_s] |= BB_RANKS[_x] & _span
        if _x < _r:
            FRONT[0][_s] |= BB_RANKS[_x] & _span


EVAL_CACHE = {}
PAWN_CACHE = {}


def _pawn_terms(color, my_pawns, opp_pawns):
    key = (color, my_pawns, opp_pawns)
    cached = PAWN_CACHE.get(key)
    if cached is not None:
        return cached

    if len(PAWN_CACHE) >= 30_000:
        PAWN_CACHE.clear()

    m = e = 0
    passers = []

    tm, te = MG[color][P], EG[color][P]
    bb = my_pawns
    file_counts = [
        (my_pawns & BB_FILES[f]).bit_count()
        for f in range(8)
    ]
    if color:
        opp_hits = ((opp_pawns >> 7) & ~BB_FILE_A) | (
            (opp_pawns >> 9) & ~BB_FILE_H
        )
    else:
        opp_hits = ((opp_pawns << 9) & ~BB_FILE_A) | (
            (opp_pawns << 7) & ~BB_FILE_H
        )

    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb

        f = sq & 7
        r = sq >> 3

        m += tm[sq]
        e += te[sq]

        adjacent = my_pawns & ADJ[f]

        # Isolated pawns
        if not adjacent:
            m -= 15
            e -= 19

        # Doubled pawns
        if file_counts[f] > 1:
            m -= 9
            e -= 14

        # Connected pawns
        connected = adjacent & (
            BB_RANKS[r]
            | (BB_RANKS[r - 1] if r > 0 else 0)
            | (BB_RANKS[r + 1] if r < 7 else 0)
        )

        if connected:
            m += 11
            e += 15

        # Passed pawns
        if not (opp_pawns & FRONT[color][sq]):
            rank = r if color else 7 - r

            m += PASSED_MG[rank]
            e += PASSED_EG[rank]

            if rank >= 3:
                stop = sq + 8 if color else sq - 8

                if 0 <= stop < 64:
                    bonus = rank - 2

                    # Blocked passed pawn
                    if (my_pawns | opp_pawns) & BB_SQUARES[stop]:
                        bonus = max(0, bonus - 2)

                    passers.append((stop, bonus))

        else:
            # Backward pawn:
            # No supporting pawn behind on adjacent files,
            # while the advance square is controlled by enemy pawns.
            advance = sq + 8 if color else sq - 8

            if 0 <= advance < 64:
                behind = (
                    BB_RANKS[r - 1] if color and r > 0
                    else BB_RANKS[r + 1] if not color and r < 7
                    else 0
                )

                supported = adjacent & behind
                blocked_by_enemy = opp_hits & BB_SQUARES[advance]

                if not supported and blocked_by_enemy:
                    m -= 13
                    e -= 10

    cached = PAWN_CACHE[key] = (m, e, tuple(passers))
    return cached


KING_CACHE = {}


def _king_safety(color, own_k, my_pawns, opp_pawns, enemy_pawn_hits=None):
    if own_k is None:
        return 0

    f = own_k & 7
    r = own_k >> 3
    relative_rank = r if color else 7 - r

    if relative_rank >= 2:
        return 0

    ck = (color, own_k, my_pawns, opp_pawns)
    hit = KING_CACHE.get(ck)
    if hit is not None:
        return hit
    if len(KING_CACHE) >= 40_000:
        KING_CACHE.clear()

    mg = 0

    if enemy_pawn_hits is None:
        if color:
            enemy_pawn_hits = (
                ((opp_pawns >> 7) & ~BB_FILE_A)
                | ((opp_pawns >> 9) & ~BB_FILE_H)
            )
        else:
            enemy_pawn_hits = (
                ((opp_pawns << 9) & ~BB_FILE_A)
                | ((opp_pawns << 7) & ~BB_FILE_H)
            )

    if color:
        farther = ~((1 << ((r + 1) * 8)) - 1) if r < 7 else 0
    else:
        farther = (1 << (r * 8)) - 1

    for file_idx in range(max(0, f - 1), min(7, f + 1) + 1):
        file_bb = BB_FILES[file_idx]

        friendly = my_pawns & file_bb
        enemy = opp_pawns & file_bb

        if not friendly:
            mg -= 22 if not enemy else 11

        shield = friendly & farther

        if shield:
            if color:
                nearest = (shield & -shield).bit_length() - 1
            else:
                nearest = shield.bit_length() - 1

            distance = abs((nearest >> 3) - r)

            if distance == 1:
                mg += 13
            elif distance == 2:
                mg += 6
        else:
            mg -= 12

        if enemy:
            mg -= 5

    attacked = (BB_KING_ATTACKS[own_k] & enemy_pawn_hits).bit_count()
    mg -= attacked * 13

    KING_CACHE[ck] = mg
    return mg


def evaluate(board):
    key = (
        board.pawns,
        board.knights,
        board.bishops,
        board.rooks,
        board.queens,
        board.kings,
        board.occupied_co[True],
        board.castling_rights,
        board.turn,
    )
    score = EVAL_CACHE.get(key)
    if score is None:
        if len(EVAL_CACHE) >= EVAL_CACHE_LIMIT:
            for old_k in tuple(EVAL_CACHE)[: EVAL_CACHE_LIMIT // 4]:
                del EVAL_CACHE[old_k]
        score = EVAL_CACHE[key] = _evaluate(board)
    return score


def _evaluate(board):
    """Tapered bitboard evaluation in centipawns from the side to move's perspective."""
    mg = eg = phase = 0
    attacks = board.attacks_mask
    pawns = board.pawns
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    kings = board.kings
    occupied_co = board.occupied_co

    w_king_bb = kings & occupied_co[True]
    b_king_bb = kings & occupied_co[False]
    w_ksq = w_king_bb.bit_length() - 1 if w_king_bb else None
    b_ksq = b_king_bb.bit_length() - 1 if b_king_bb else None

    for color in (True, False):
        own = occupied_co[color]
        opp = occupied_co[not color]
        my_pawns = pawns & own
        opp_pawns = pawns & opp
        if color:
            my_hits = (
                ((my_pawns << 9) & ~BB_FILE_A)
                | ((my_pawns << 7) & ~BB_FILE_H)
            )
            opp_pawn_hits = ((opp_pawns >> 7) & ~BB_FILE_A) | ((opp_pawns >> 9) & ~BB_FILE_H)
            own_k, opp_k = w_ksq, b_ksq
        else:
            my_hits = (
                ((my_pawns >> 7) & ~BB_FILE_A)
                | ((my_pawns >> 9) & ~BB_FILE_H)
            )
            opp_pawn_hits = ((opp_pawns << 9) & ~BB_FILE_A) | ((opp_pawns << 7) & ~BB_FILE_H)
            own_k, opp_k = b_ksq, w_ksq

        safe = ~(own | opp_pawn_hits)
        zone = (BB_KING_ATTACKS[opp_k] | BB_SQUARES[opp_k]) if opp_k is not None else 0
        m = e = attackers = weight = tropism = 0

        pm, pe, passers = _pawn_terms(color, my_pawns, opp_pawns)
        m += _king_safety(color, own_k, my_pawns, opp_pawns, opp_pawn_hits)
        m += pm
        e += pe
        if passers and opp_k is not None and own_k is not None:
            for stop, w in passers:
                e += w * (5 * SQ_DIST[opp_k][stop] - 2 * SQ_DIST[own_k][stop])

        # Knights
        bb = knights & own
        tm, te = MG[color][N], EG[color][N]
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            m += tm[sq]
            e += te[sq]
            phase += 1
            a = attacks(sq)
            mob = (a & safe).bit_count()
            # Knight outposts
            relative_rank = (sq >> 3) if color else 7 - (sq >> 3)

            if relative_rank >= 3:
                supported = bool(my_hits & BB_SQUARES[sq])

                if supported and not (opp_pawn_hits & BB_SQUARES[sq]):
                    m += 22
                    e += 12

            # Trapped knight
            if mob <= 1:
                m -= 20
                e -= 10
            m += 4 * (mob - 4)
            e += 4 * (mob - 4)
            if opp_k is not None:
                tropism += max(0, 6 - SQ_DIST[sq][opp_k]) * 2
            if a & zone:
                attackers += 1
                weight += (a & zone).bit_count()

        # Bishops
        bb = bishops & own
        tm, te = MG[color][B], EG[color][B]
        b_count = 0
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            b_count += 1
            m += tm[sq]
            e += te[sq]
            phase += 1
            a = attacks(sq)
            mob = (a & safe).bit_count()
            if mob <= 1:
                m -= 17
                e -= 9
            m += 4 * (mob - 6)
            e += 5 * (mob - 6)
            if a & zone:
                attackers += 1
                weight += (a & zone).bit_count()
        if b_count >= 2:
            m += 32
            e += 52

        # Rooks
        bb = rooks & own
        tm, te = MG[color][R], EG[color][R]
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            m += tm[sq]
            e += te[sq]
            phase += 2
            a = attacks(sq)
            mob = (a & safe).bit_count()
            m += 2 * (mob - 6)
            e += 4 * (mob - 6)
            file_bb = BB_FILES[sq & 7]
            if not (my_pawns & file_bb):
                m += 16 if (opp_pawns & file_bb) else 30
            if a & zone:
                attackers += 1
                weight += (a & zone).bit_count() * 2

        # Queens
        bb = queens & own
        tm, te = MG[color][Q], EG[color][Q]
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            m += tm[sq]
            e += te[sq]
            phase += 4
            a = attacks(sq)
            mob = (a & safe).bit_count()
            m += mob - 12
            e += 2 * (mob - 12)
            if opp_k is not None:
                tropism += max(0, 7 - SQ_DIST[sq][opp_k]) * 3
            if a & zone:
                attackers += 1
                weight += (a & zone).bit_count() * 3

        if attackers >= 2:
            m += min(260, weight * attackers * 5 + tropism)
        else:
            m += tropism // 2

        threats = (my_hits & opp & ~(pawns | kings)).bit_count()
        m += 36 * threats
        e += 30 * threats

        if own_k is not None:
            m += MG[color][K][own_k]
            e += EG[color][K][own_k]
            if board.has_castling_rights(color):
                m += 6
        if color:
            mg += m
            eg += e
        else:
            mg -= m
            eg -= e

    if phase > 24:
        phase = 24
    score = (mg * phase + eg * (24 - phase)) // 24
    return (score if board.turn else -score) + 14


# ------------------------------------------------------------------ search
class TimeUp(Exception):
    pass


TT = {}
_TT_KIND = [None]
HISTORY = {}
COUNTERMOVE = {}
KILLERS = [[None, None] for _ in range(MAX_PLY + 2)]
LMR = [
    [int(0.55 + math.log(d) * math.log(m) / 2.2) if d and m else 0 for m in range(64)]
    for d in range(64)
]


def _cap_eval(board, move, victim):
    """(ordering score, loses_material) for a capture; SEE runs once."""
    attacker = board.piece_type_at(move.from_square)
    if attacker is None:
        return 1_000_000 + victim * 10 - P, False
    if attacker == K:
        return 1_000_000 + victim, False
    if loses_material(board, move, victim):
        return 500_000 + victim - attacker, True
    return 2_000_000 + victim * 10 - attacker, False


def _store_tt(key, entry):
    old = TT.get(key)

    if old is not None:
        old_depth, old_score, old_flag, old_move = old
        new_depth, new_score, new_flag, new_move = entry

        if old_depth > new_depth + 2:
            if old_flag == EXACT or new_flag != EXACT:
                return

        if (
            old_flag == EXACT
            and new_flag != EXACT
            and old_depth >= new_depth
        ):
            return

    elif len(TT) >= TT_LIMIT:
        # Evict the oldest 1/8 of the table in one batch.
        for old_key in list(islice(TT, TT_LIMIT // 8)):
            del TT[old_key]

    TT[key] = entry


def _record_history(h_key, delta):
    if len(HISTORY) >= HISTORY_LIMIT and h_key not in HISTORY:
        for old_key in tuple(HISTORY.keys())[: HISTORY_LIMIT // 4]:
            del HISTORY[old_key]
    val = HISTORY.get(h_key, 0) + delta
    HISTORY[h_key] = 500_000 if val > 500_000 else (-500_000 if val < -500_000 else val)


def _move_id(move):
    return move.from_square | (move.to_square << 6) | ((move.promotion or 0) << 12) | ((move.drop or 0) << 16)


def pseudo_value(board, move):
    """Value of the captured piece (0 for a quiet move; 960 castling is not a capture)."""
    to_sq = move.to_square
    victim = board.piece_type_at(to_sq)
    if victim:
        return VAL_MG[victim] if (board.occupied_co[not board.turn] & BB_SQUARES[to_sq]) else 0
    if to_sq == board.ep_square and (board.pawns & BB_SQUARES[move.from_square]):
        return VAL_MG[P]
    return 0


def loses_material(board, move, victim_value):
    """Static exchange evaluation: does this capture lose material after all recaptures?"""
    from_sq, to_sq = move.from_square, move.to_square
    attacker = board.piece_type_at(from_sq)
    if attacker == K or VAL_MG[attacker] <= victim_value + 60:
        return False
    side = not board.turn
    occupied = board.occupied & ~BB_SQUARES[from_sq]
    if board.is_en_passant(move):
        captured_sq = to_sq - 8 if board.turn else to_sq + 8
        if 0 <= captured_sq < 64:
            occupied &= ~BB_SQUARES[captured_sq]
    gains = [victim_value]
    on_square = VAL_MG[attacker]
    attackers_mask = board.attackers_mask
    pawns_b, knights_b, bishops_b = board.pawns, board.knights, board.bishops
    rooks_b, queens_b = board.rooks, board.queens
    while True:
        attackers = attackers_mask(side, to_sq, occupied) & occupied
        if not attackers:
            break
        pick = attackers & pawns_b
        if pick:
            kind = P
        else:
            pick = attackers & knights_b
            if pick:
                kind = N
            else:
                pick = attackers & bishops_b
                if pick:
                    kind = B
                else:
                    pick = attackers & rooks_b
                    if pick:
                        kind = R
                    else:
                        pick = attackers & queens_b
                        if pick:
                            kind = Q
                        else:
                            pick = attackers & board.kings
                            kind = K
        if kind == K and (attackers_mask(not side, to_sq, occupied) & occupied):
            break
        gains.append(on_square - gains[-1])
        on_square = VAL_MG[kind]
        occupied ^= pick & -pick
        side = not side
    for i in range(len(gains) - 1, 0, -1):
        gains[i - 1] = -max(-gains[i - 1], gains[i])
    return gains[0] < 0


class Searcher:
    def __init__(self, board, deadline):
        self.board = board.copy(stack=False)
        self.deadline = deadline
        self.nodes = 0
        self.chess960 = bool(getattr(board, "chess960", False))
        self.custom_variant = type(board) is not chess.Board and not self.chess960
        self.variant = self.chess960 or self.custom_variant
        self.eval_stack = [0] * (MAX_PLY + 2)
        self.prev_move = [None] * (MAX_PLY + 2)

        # Populate repetition history from irreversible moves since last halfmove reset
        self.seen = {}
        self.game_repetitions = {}

        hist = board.copy()
        try:
            while hist.move_stack and hist.halfmove_clock:
                hist.pop()
                key = hist._transposition_key()
                self.game_repetitions[key] = (
                    self.game_repetitions.get(key, 0) + 1
                )
        except Exception:
            pass

        self.root_best = None

    def tick(self):
        self.nodes += 1
        if not (self.nodes & 31) and time.perf_counter() >= self.deadline:
            raise TimeUp

    def terminal(self, ply):
        board = self.board
        if board.is_variant_win():
            return MATE - ply
        if board.is_variant_loss():
            return -MATE + ply
        return 0 if board.is_variant_draw() else None

    def order(self, moves, tt_move, ply):
        board = self.board
        turn = board.turn
        k1, k2 = KILLERS[ply]

        prev = self.prev_move[ply - 1] if ply > 0 else None
        cm = (
            COUNTERMOVE.get((not turn, prev.from_square, prev.to_square))
            if prev is not None
            else None
        )

        piece_type_at = board.piece_type_at
        opp_occ = board.occupied_co[not turn]
        ep_sq = board.ep_square
        pawns_bb = board.pawns
        hist_get = HISTORY.get

        tt_id = _move_id(tt_move) if tt_move is not None else -1
        k1_id = _move_id(k1) if k1 is not None else -1
        k2_id = _move_id(k2) if k2 is not None else -1
        cm_id = _move_id(cm) if cm is not None else -1

        scored = []

        for i, move in enumerate(moves):
            to_sq = move.to_square
            fr_sq = move.from_square
            promo = move.promotion

            mid = (
                fr_sq | (to_sq << 6)
                | ((promo or 0) << 12)
                | ((move.drop or 0) << 16)
            )

            if mid == tt_id:
                s = 10_000_000
            else:
                if opp_occ & BB_SQUARES[to_sq]:
                    victim = VAL_MG[piece_type_at(to_sq)]
                elif to_sq == ep_sq and (pawns_bb & BB_SQUARES[fr_sq]):
                    victim = VAL_MG[P]
                else:
                    victim = 0

                if victim:
                    s = _cap_eval(board, move, victim)[0]
                    if promo:
                        s += 900_000 + promo
                elif promo:
                    s = 900_000 + promo
                elif mid == k1_id:
                    s = 800_000
                elif mid == k2_id:
                    s = 700_000
                elif mid == cm_id:
                    s = 650_000
                else:
                    s = hist_get((turn, fr_sq, to_sq), 0)

            scored.append((-s, i, move))

        scored.sort()
        return [t[2] for t in scored]

    def order_q(self, moves, ply):
        board = self.board
        turn = board.turn

        piece_type_at = board.piece_type_at
        opp_occ = board.occupied_co[not turn]
        ep_sq = board.ep_square
        pawns_bb = board.pawns

        scored = []

        for i, move in enumerate(moves):
            to_sq = move.to_square
            fr_sq = move.from_square

            if opp_occ & BB_SQUARES[to_sq]:
                victim = VAL_MG[piece_type_at(to_sq)]
            elif to_sq == ep_sq and (pawns_bb & BB_SQUARES[fr_sq]):
                victim = VAL_MG[P]
            else:
                victim = 0

            bad = False
            if victim:
                s, bad = _cap_eval(board, move, victim)
                if move.promotion:
                    s += 900_000 + move.promotion
            elif move.promotion:
                s = 900_000 + move.promotion
            else:
                s = 0

            scored.append((-s, i, move, victim, bad))

        scored.sort()

        return [(t[2], t[3], t[4]) for t in scored]

    def staged(self, first, moves, ply):
        yield first
        for move in self.order(moves, None, ply):
            if move != first:
                yield move

    def quiesce(self, alpha, beta, ply, in_check=None):
        self.tick()
        board = self.board
        if self.custom_variant:
            result = self.terminal(ply)
            if result is not None:
                return result
        if ply >= MAX_PLY:
            return evaluate(board)
        if not (board.pawns | board.rooks | board.queens) and board.is_insufficient_material():
            return 0
        if in_check is None:
            in_check = board.is_check()
        if in_check:
            best = -MATE + ply
            moves = list(board.legal_moves)
        else:
            best = stand = evaluate(board)
            if best >= beta:
                return best
            if best > alpha:
                alpha = best
            if self.variant:
                moves = list(board.generate_legal_captures())
            else:
                moves = [m for m in board.generate_pseudo_legal_captures() if board.is_legal(m)]
        for move, victim, bad in self.order_q(moves, ply):
            if not in_check:
                if not move.promotion and victim:
                    if stand + victim + 165 < alpha:
                        continue
                    if bad:
                        continue
            board.push(move)
            try:
                score = -self.quiesce(-beta, -alpha, ply + 1)
            finally:
                board.pop()
            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                    if score >= beta:
                        break
        return best

    def search(self, depth, alpha, beta, ply, can_null=True, in_check=None, null_path=False):
        board = self.board
        if self.custom_variant:
            result = self.terminal(ply)
            if result is not None:
                return result

        # Mate distance pruning
        if ply:
            if alpha < -MATE + ply:
                alpha = -MATE + ply
            if beta > MATE - ply - 1:
                beta = MATE - ply - 1
            if alpha >= beta:
                return alpha

        position_key = board._transposition_key()

        hm = board.halfmove_clock
        key = position_key if hm < 80 else (position_key, hm)
        if ply and not null_path:
            prior_count = (
                self.game_repetitions.get(position_key, 0)
                + self.seen.get(position_key, 0)
            )
            if prior_count >= 2:
                return 0
            if not (board.pawns | board.rooks | board.queens) and board.is_insufficient_material():
                return 0
            if board.halfmove_clock >= 100 and not board.is_checkmate():
                return 0

        if in_check is None:
            in_check = board.is_check()
        if in_check:
            depth += 1
        if depth <= 0 or ply >= MAX_PLY:
            return self.quiesce(alpha, beta, ply, in_check)
        self.tick()

        pv = beta - alpha > 1
        tt_move = None
        entry = TT.get(key)
        if entry:
            e_depth, e_score, e_flag, tt_move = entry
            if ply and not pv and e_depth >= depth:
                if e_score >= MATE_BOUND:
                    e_score -= ply
                elif e_score <= -MATE_BOUND:
                    e_score += ply
                if (
                    e_flag == EXACT
                    or (e_flag == LOWER and e_score >= beta)
                    or (e_flag == UPPER and e_score <= alpha)
                ):
                    return e_score

        # Internal Iterative Reduction when no TT move is present
        if tt_move is None and depth >= 4:
            depth -= 1

        static = None
        improving = False
        if not in_check and not self.custom_variant and abs(beta) < MATE_BOUND:
            static = evaluate(board)
            self.eval_stack[ply] = static
            improving = ply >= 2 and static > self.eval_stack[ply - 2]

            if not pv:
                # Reverse Futility Pruning (tighter when not improving)
                rfp_margin = (110 if improving else 85) * depth
                if depth <= 3 and static - rfp_margin >= beta:
                    return static

                # Razoring at depth 1
                if depth == 1 and static + 280 <= alpha:
                    return self.quiesce(alpha, beta, ply, in_check)

                # Null Move Pruning
                if (
                    can_null
                    and depth >= 3
                    and static >= beta
                    and (board.occupied_co[board.turn] & ~(board.pawns | board.kings))
                ):
                    self.prev_move[ply] = None
                    board.push(chess.Move.null())
                    try:
                        r = 3 + depth // 4 + (1 if static - beta > 220 else 0)
                        score = -self.search(depth - r, -beta, -beta + 1, ply + 1, False, False, True)
                    finally:
                        board.pop()
                    if score >= beta:
                        return beta
        else:
            self.eval_stack[ply] = -INF

        staged = tt_move is not None and not self.custom_variant and board.is_legal(tt_move)
        moves = [tt_move] if staged else list(board.legal_moves)

        if not moves:
            if self.custom_variant:
                outcome = board.outcome()
                if outcome and outcome.winner is not None:
                    return MATE - ply if outcome.winner == board.turn else -MATE + ply
                return 0

            return -MATE + ply if in_check else 0

        if not staged:
            moves = self.order(moves, tt_move, ply)

        if not null_path:
            self.seen[position_key] = self.seen.get(position_key, 0) + 1
        best, best_move, original_alpha = -INF, None, alpha
        quiets = []
        turn = board.turn
        opp_occ = board.occupied_co[not turn]
        ep_sq = board.ep_square
        pawns_bb = board.pawns

        move_iter = (
            self.staged(moves[0], list(board.legal_moves), ply)
            if staged else moves
        )
        for i, move in enumerate(move_iter):
            to_sq = move.to_square
            quiet = not move.promotion and not (
                (opp_occ & BB_SQUARES[to_sq])
                or (to_sq == ep_sq and (pawns_bb & BB_SQUARES[move.from_square]))
            )
            self.prev_move[ply] = move
            board.push(move)
            try:
                gives_check = board.is_check()

                # Late Move & Futility Pruning on non-PV quiet non-checking moves
                if (
                    not pv
                    and static is not None
                    and quiet
                    and not gives_check
                    and best > -MATE_BOUND
                    and depth <= 3
                ):
                    lmp_limit = (4 if improving else 3) + 2 * depth * depth
                    futility_margin = (105 if improving else 80) * depth + 95
                    if len(quiets) >= lmp_limit or (best_move is not None and static + futility_margin <= alpha):
                        continue

                if i == 0:
                    score = -self.search(depth - 1, -beta, -alpha, ply + 1, True, gives_check, null_path)
                else:
                    reduction = 0
                    if depth >= 3 and i >= 3 and quiet and not in_check and not gives_check:
                        reduction = LMR[min(depth, 63)][min(i, 63)] - pv + (0 if improving else 1)
                        reduction = min(depth - 2, max(0, reduction))
                    score = -self.search(depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, True, gives_check, null_path)
                    if reduction and score > alpha:
                        score = -self.search(depth - 1, -alpha - 1, -alpha, ply + 1, True, gives_check, null_path)
                    if alpha < score < beta:
                        score = -self.search(depth - 1, -beta, -alpha, ply + 1, True, gives_check, null_path)
            finally:
                board.pop()

            if quiet:
                quiets.append(move)

            if score > best:
                best, best_move = score, move
                if score > alpha:
                    alpha = score
                    if not ply:
                        self.root_best = move
                    if score >= beta:
                        if quiet:
                            if KILLERS[ply][0] != move:
                                KILLERS[ply][1], KILLERS[ply][0] = KILLERS[ply][0], move
                            if ply > 0 and self.prev_move[ply - 1] is not None:
                                pm = self.prev_move[ply - 1]
                                COUNTERMOVE[(not turn, pm.from_square, pm.to_square)] = move
                            bonus = depth * depth
                            for other in quiets[:-1]:
                                _record_history((turn, other.from_square, other.to_square), -bonus)
                            _record_history((turn, move.from_square, move.to_square), bonus)
                        break

        if not null_path:
            if self.seen[position_key] == 1:
                del self.seen[position_key]
            else:
                self.seen[position_key] -= 1

        flag = LOWER if best >= beta else (UPPER if best <= original_alpha else EXACT)
        stored = best + ply if best >= MATE_BOUND else (best - ply if best <= -MATE_BOUND else best)
        _store_tt(key, (depth, stored, flag, best_move if flag != UPPER else tt_move))
        return best


completed_depth = 0


def get_move(board, time_limit):
    global LAST_STATS, completed_depth

    start = time.perf_counter()
    moves = list(board.legal_moves)

    if not moves:
        return None

    if len(moves) == 1:
        completed_depth = 0
        LAST_STATS = {
            "depth": 0,
            "nodes": 0,
            "time": 0.0,
            "nps": 0.0,
        }
        return moves[0]

    kind = (type(board), bool(getattr(board, "chess960", False)))
    if kind != _TT_KIND[0]:
        TT.clear()
        _TT_KIND[0] = kind

    gc.disable()

    best = moves[0]
    completed_best = best
    completed_depth = 0
    searcher = None

    try:
        budget = max(0.005, min(time_limit * 0.80, time_limit - 0.03))

        searcher = Searcher(board, start + budget)

        for key in list(HISTORY.keys()):
            HISTORY[key] //= 4

        if len(COUNTERMOVE) > 10_000:
            COUNTERMOVE.clear()

        best = completed_best = searcher.order(moves, None, 0)[0]

        score = 0

        for depth in range(1, MAX_PLY):
            window = 35

            alpha, beta = (
                (score - window, score + window)
                if depth >= 4
                else (-INF, INF)
            )

            while True:
                searcher.root_best = None

                value = searcher.search(depth, alpha, beta, 0)

                if searcher.root_best:
                    best = searcher.root_best

                if alpha < value < beta:
                    completed_best = best
                    break

                window *= 4

                alpha = (
                    value - window
                    if value <= alpha and window < 700
                    else (-INF if value <= alpha else alpha)
                )

                beta = (
                    value + window
                    if value >= beta and window < 700
                    else (INF if value >= beta else beta)
                )

            score = value
            completed_depth = depth

            if abs(score) >= MATE_BOUND and depth >= 6:
                break

            if time.perf_counter() - start > budget * 0.75:
                break

    except TimeUp:
        # A root move that already beat the previous best inside the unfinished search was fully
        # searched (the score is set only after any re-search), so it is safe to play it.
        partial = searcher.root_best if searcher is not None else None
        best = partial if partial is not None else completed_best

    finally:
        gc.enable()

    elapsed = time.perf_counter() - start
    nodes = searcher.nodes if searcher is not None else 0

    LAST_STATS = {
        "depth": completed_depth,
        "nodes": nodes,
        "time": elapsed,
        "nps": nodes / max(0.001, elapsed),
    }

    return best

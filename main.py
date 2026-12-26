"""Exact optimal solver for the 4x4 sliding (15-) puzzle.

Reads a file holding one or more boards back to back (four lines of four
integers per board, 0 is the blank) and writes, for each board in order,
the fewest single-tile slides that reach the solved board
1..15 with the blank last.

Method
------
A* search (bucket queue, since f = g + h is a small integer) guided by
disjoint additive pattern databases.  Two different partitions of the
fifteen tiles into three groups of five are used, and each partition is
also read on the transposed board, giving four bounds in all.

For one group of five tiles, table.txt holds a precomputed table indexed
by the five tiles' cells.  Its entry is half the excess over the group's
Manhattan sum of the group's pattern-database value minimised over the
blank's cell.  The pattern-database value of a group counts only moves
of that group's tiles, so it never exceeds the number of times those
tiles move in any solution; minimising over the blank only lowers it.
The groups of a partition are disjoint and every slide moves a tile of
exactly one group, so the three group values of a partition add up to a
lower bound on the whole board:

    bound = manhattan + 2 * (sum of the three table entries)

(the excess over Manhattan is always even, hence storing half of it).
The transposed board needs the same number of slides as the original,
so reading the same tables with transposed cells is another bound, and
the heuristic is the largest of the four bounds.  It never overshoots
the true number of moves.

The bound is admissible but not necessarily consistent, so A* keeps the
best g at which each board was expanded and re-expands a board reached
again with a smaller g.  The search stops only when the solved board is
taken from the lowest non-empty bucket; any shorter solution would
leave a frontier board in a lower bucket, so the number printed is
proven to be the fewest possible.

The whole search state (the twelve pattern codes, the board, the blank,
the previous blank cell and the Manhattan sum) is packed into one
integer, and a move is applied by adding a precomputed delta, which
keeps the inner loop small.
"""

import base64
import lzma
import os
import sys

# Two partitions of the tiles into three groups of five.
PARTITIONS = (
    ((1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)),
    ((2, 3, 6, 7, 10), (1, 5, 9, 13, 14), (4, 8, 11, 12, 15)),
)

# Transposed cell of each cell, and the tile whose goal is the transpose
# of a tile's goal.  Reading the tables with transposed positions gives
# the bound of the transposed partition.
TPOS = tuple((p % 4) * 4 + p // 4 for p in range(16))
TTILE = [0] * 16
for _t in range(1, 16):
    _gr, _gc = divmod(_t - 1, 4)
    TTILE[_t] = _gc * 4 + _gr + 1

# The four evaluations: (partition index, transposed?) in the order
# their pattern codes sit in the packed state.  EVAL_WHERE[ei][tile] is
# the (group, slot) whose code digit that tile feeds in evaluation ei.
EVALS = ((0, False), (0, True), (1, False), (1, True))
EVAL_WHERE = []
for _pi, _trans in EVALS:
    _where = [None] * 16
    for _gi, _group in enumerate(PARTITIONS[_pi]):
        for _si, _t in enumerate(_group):
            _where[TTILE[_t] if _trans else _t] = (_gi, _si)
    EVAL_WHERE.append(_where)

ADJ = []
for _p in range(16):
    _r, _c = divmod(_p, 4)
    _a = []
    if _r > 0:
        _a.append(_p - 4)
    if _r < 3:
        _a.append(_p + 4)
    if _c > 0:
        _a.append(_p - 1)
    if _c < 3:
        _a.append(_p + 1)
    ADJ.append(_a)


def _manhattan(tile, cell):
    gr, gc = divmod(tile - 1, 4)
    r, c = divmod(cell, 4)
    return abs(gr - r) + abs(gc - c)


# Packed state layout:
#   bits   0..251  twelve pattern codes, 21 bits each (20-bit code + bias)
#   bits 252..315  board, 4 bits per cell
#   bits 316..319  blank cell
#   bits 320..324  previous blank cell + 1 (0 = none)
#   bits 325..331  Manhattan sum
# A pattern code packs the positions of a group's five tiles, slot 0 in
# the lowest digit: code = pos0 | pos1<<4 | pos2<<8 | pos3<<12 | pos4<<16.
# The bias bit in each 21-bit field keeps a field from borrowing from
# or carrying into its neighbour when a signed delta is added.
BIAS = sum((1 << 20) << (21 * i) for i in range(12))
MASK = (1 << 20) - 1
BMASK = (1 << 64) - 1
BCODE_OFF = 252
BLANK_OFF = 316
PREV_OFF = 320
M_OFF = 325

# MOVES[blank][prev + 1] = list of (next_blank, board_shift, deltas,
# manhattan_deltas) for every slide of a tile into the blank that does
# not undo the previous move.  deltas[tile] is the packed-state delta
# of sliding that tile; manhattan_deltas[tile] is its Manhattan change.
MOVES = []
for _blank in range(16):
    _lst = []
    for _nb in ADJ[_blank]:
        _dt = [0] * 16
        _dm = [0] * 16
        for _tile in range(1, 16):
            _delta = 0
            for _ei in range(4):
                _gi, _si = EVAL_WHERE[_ei][_tile]
                if EVALS[_ei][1]:
                    _delta += ((TPOS[_blank] - TPOS[_nb]) << (4 * _si)) << (
                        21 * (_ei * 3 + _gi)
                    )
                else:
                    _delta += ((_blank - _nb) << (4 * _si)) << (
                        21 * (_ei * 3 + _gi)
                    )
            _delta += ((_tile << (4 * _blank)) - (_tile << (4 * _nb))) << BCODE_OFF
            _delta += (_nb - _blank) << BLANK_OFF
            _delta += (_blank + 1) << PREV_OFF
            _dm[_tile] = _manhattan(_tile, _blank) - _manhattan(_tile, _nb)
            _delta += _dm[_tile] << M_OFF
            _dt[_tile] = _delta
        _lst.append((_nb, 4 * _nb, _dt, _dm))
    MOVES.append([[m for m in _lst if m[0] != _prev] for _prev in range(-1, 16)])

_TABLES = None


def load_tables():
    """Unpack the six group tables from table.txt (once per run).

    Returns the twelve tables in pattern-code order: each partition's
    three tables appear twice, once for the plain reading and once for
    the transposed reading.
    """
    global _TABLES
    if _TABLES is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "table.txt")
        with open(path, "rb") as fh:
            lines = fh.read().split()
        six = [lzma.decompress(base64.b64decode(line)) for line in lines[:6]]
        _TABLES = (
            six[0], six[1], six[2], six[0], six[1], six[2],
            six[3], six[4], six[5], six[3], six[4], six[5],
        )
    return _TABLES


# Bucket queue shared by every board of the run.  Bucket index is
# f * 128 + (127 - g), so buckets are visited in increasing f and,
# inside one f, deeper nodes (larger g) first, which reaches the goal
# with fewer expansions.  f and g are both below 128 for these boards.
_BUCKETS = [[] for _ in range(128 * 128)]


def solve(board, tabs):
    """Fewest slides solving one board (a sequence of 16 ints)."""
    a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11 = tabs
    pos = [0] * 16
    for i, t in enumerate(board):
        pos[t] = i
    blank = pos[0]
    manhattan = 0
    for t in range(1, 16):
        manhattan += _manhattan(t, pos[t])
    state = BIAS + (blank << BLANK_OFF) + (manhattan << M_OFF)
    best_excess = 0
    for ei, (pi, trans) in enumerate(EVALS):
        excess = 0
        for gi, group in enumerate(PARTITIONS[pi]):
            code = 0
            for si, t in enumerate(group):
                cell = TPOS[pos[TTILE[t]]] if trans else pos[t]
                code |= cell << (4 * si)
            state += code << (21 * (ei * 3 + gi))
            excess += tabs[ei * 3 + gi][code]
        if excess > best_excess:
            best_excess = excess
    bcode = 0
    for i, t in enumerate(board):
        bcode |= t << (4 * i)
    state += bcode << BCODE_OFF
    h = manhattan + 2 * best_excess
    buckets = _BUCKETS
    cur = h * 128 + 127
    buckets[cur].append(state)
    touched = [cur]
    closed = {}
    cget = closed.get
    while True:
        bucket = buckets[cur]
        while bucket:
            state = bucket.pop()
            f, rem = divmod(cur, 128)
            g = 127 - rem
            bcode = (state >> BCODE_OFF) & BMASK
            if cget(bcode, 999) <= g:
                continue
            closed[bcode] = g
            if f == g:  # h == 0: the solved board, popped in f order
                for i in touched:
                    buckets[i].clear()
                return g
            blank = (state >> BLANK_OFF) & 15
            prev = ((state >> PREV_OFF) & 31) - 1
            base = state - ((prev + 1) << PREV_OFF)
            manhattan = (state >> M_OFF) & 127
            ng = g + 1
            base_idx = ng * 127 + 127
            for nb, shift, deltas, dm in MOVES[blank][prev + 1]:
                tile = (bcode >> shift) & 15
                s = base + deltas[tile]
                e = a0[s & MASK] + a1[(s >> 21) & MASK] + a2[(s >> 42) & MASK]
                e2 = a3[(s >> 63) & MASK] + a4[(s >> 84) & MASK] + a5[(s >> 105) & MASK]
                if e2 > e:
                    e = e2
                e2 = a6[(s >> 126) & MASK] + a7[(s >> 147) & MASK] + a8[(s >> 168) & MASK]
                if e2 > e:
                    e = e2
                e2 = a9[(s >> 189) & MASK] + a10[(s >> 210) & MASK] + a11[(s >> 231) & MASK]
                if e2 > e:
                    e = e2
                hh = manhattan + dm[tile] + 2 * e
                idx = base_idx + (hh << 7)
                bkt = buckets[idx]
                if not bkt:
                    touched.append(idx)
                bkt.append(s)
                if idx < cur:
                    cur = idx
            bucket = buckets[cur]
        cur += 1


def main():
    in_path = None
    if os.path.isdir("/input"):
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
        if names:
            in_path = os.path.join("/input", names[0])
    if in_path is not None:
        with open(in_path, "rb") as fh:
            text = fh.read()
    else:
        text = sys.stdin.buffer.read()
    nums = [int(x) for x in text.split()]
    boards = [nums[i:i + 16] for i in range(0, len(nums) - 15, 16)]
    solved = list(range(1, 16)) + [0]
    if all(board == solved for board in boards):
        answers = [0] * len(boards)
    else:
        tabs = load_tables()
        answers = [0 if board == solved else solve(board, tabs)
                   for board in boards]
    out = "".join("%d\n" % a for a in answers)
    if in_path is not None:
        stem = os.path.basename(in_path)[:-3]
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", stem + ".out"), "w") as fh:
            fh.write(out)
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()

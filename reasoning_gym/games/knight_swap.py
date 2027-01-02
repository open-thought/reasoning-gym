import collections
import json
from dataclasses import dataclass
from random import Random
from typing import Optional

from ..coaching import BaseCurriculum, RangeAttributeDefinition
from ..factory import ProceduralDataset, register_dataset

QUESTION_TEMPLATE = """Knight Swap Challenge:

```
{board}
```

Legend:
- 'w' = White Knight
- 'B' = Black Knight
- Empty squares are marked with '.'

Objective:
Swap the positions of all white knights with all black knights through valid moves.

Rules:
1. Knights move in L-shape (2 squares + 1 square perpendicular)
2. Knights can only move to empty squares
3. {start_turn} moves first, then players alternate
4. All knights must reach their target positions (white ↔ black)

Question:
Is it possible to swap all knights' positions? If yes, list the moves.

Answer Format:
- For impossible puzzles: "No"
- For possible puzzles: List moves as ["color,from,to", ...]
  Example: ["w,A1,B3"] means white knight moves A1→B3
"""

DATASET_NAME = "knight_swap"


@dataclass
class KnightSwapConfig:
    """Configuration for Knight Swap puzzle generation.

    A Knight Swap puzzle involves moving white and black knights on a chess-like board
    where each move must be a valid knight's move. The goal is to swap the positions
    of white and black knights.
    """

    min_nodes: int = 6  # Minimum number of squares on the board
    max_nodes: int = 9  # Maximum number of squares on the board
    min_pieces: int = 2  # Minimum number of pieces per color
    max_pieces: int = 2  # Maximum number of pieces per color
    min_steps: int = 4  # Minimum solution length
    max_steps: int = 20  # Maximum solution length
    max_attempts: int = 100  # Maximum attempts for board generation and puzzle creation
    seed: Optional[int] = None
    size: int = 5  # Virtual dataset size
    impossible_ratio: float = 0.2  # Ratio of puzzles that should be impossible

    def validate(self):
        """Validate configuration parameters"""
        assert self.min_nodes >= 6, "min_nodes must be >= 6"
        assert self.max_nodes >= self.min_nodes, "max_nodes must be >= min_nodes"
        assert self.min_pieces >= 1, "min_pieces must be >= 1"
        assert self.max_pieces >= self.min_pieces, "max_pieces must be >= min_pieces"
        assert self.min_steps >= 1, "min_steps must be >= 1"
        assert self.max_steps >= self.min_steps, "max_steps must be >= min_steps"
        assert self.max_attempts >= 1, "max_attempts must be >= 1"
        assert 0 <= self.impossible_ratio <= 1, "impossible_ratio must be between 0 and 1"


_CANDIDATE_SQUARES = ("A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3", "D1", "D2", "D3")


def _build_candidate_knight_graph() -> tuple[tuple[int, ...], tuple[tuple[str, ...], ...]]:
    adj_masks: list[int] = []
    adj_names: list[tuple[str, ...]] = []
    for i, a in enumerate(_CANDIDATE_SQUARES):
        a_col = ord(a[0]) - ord("A") + 1
        a_row = int(a[1:])
        mask = 0
        nbrs: list[str] = []
        for j, b in enumerate(_CANDIDATE_SQUARES):
            if i == j:
                continue
            b_col = ord(b[0]) - ord("A") + 1
            b_row = int(b[1:])
            dc = abs(a_col - b_col)
            dr = abs(a_row - b_row)
            if (dc == 1 and dr == 2) or (dc == 2 and dr == 1):
                mask |= 1 << j
                nbrs.append(b)
        adj_masks.append(mask)
        adj_names.append(tuple(nbrs))
    return tuple(adj_masks), tuple(adj_names)


_CANDIDATE_ADJ_MASKS, _CANDIDATE_ADJ_NAMES = _build_candidate_knight_graph()
_CANDIDATE_RANGE = range(len(_CANDIDATE_SQUARES))
_BIT_IDX = {1 << i: i for i in range(32)}


def _compile_board(board: dict[str, list[str]]):
    """Precompute indexed adjacency, connected components, bipartiteness, and path order for a board."""
    nodes = tuple(board.keys())
    n = len(nodes)
    node_to_idx = {pos: i for i, pos in enumerate(nodes)}
    adj: list[tuple[tuple[int, int], ...]] = []
    adj_masks: list[int] = []
    for pos in nodes:
        nbrs: list[tuple[int, int]] = []
        mask = 0
        for nbr in board[pos]:
            j = node_to_idx[nbr]
            nbrs.append((j, 1 << j))
            mask |= 1 << j
        adj.append(tuple(nbrs))
        adj_masks.append(mask)

    comps: list[tuple[int, int, int, int, bool]] = []
    is_bipartite = True
    unvisited = (1 << n) - 1
    while unvisited:
        start_bit = unvisited & -unvisited
        comp = start_bit
        color0 = start_bit
        color1 = 0
        frontier = start_bit
        cur_color = 0
        comp_bip = True
        while frontier:
            nxt = 0
            f = frontier
            while f:
                bit = f & -f
                f ^= bit
                nbrs = adj_masks[_BIT_IDX[bit]] & ~comp
                if nbrs:
                    comp |= nbrs
                    nxt |= nbrs
            if nxt:
                if cur_color == 0:
                    if color1 & nxt:
                        comp_bip = False
                    color1 |= nxt
                else:
                    if color0 & nxt:
                        comp_bip = False
                    color0 |= nxt
            frontier = nxt
            cur_color ^= 1
        unvisited ^= comp

        # Check if component is a simple path (max degree <= 2, acyclic) to enable O(V) token-order invariant
        is_path = False
        path_order: tuple[int, ...] = ()
        if comp_bip and n <= 30:
            comp_sz = comp.bit_count()
            deg_sum = 0
            max_deg = 0
            endpoints = 0
            start_v = -1
            cm = comp
            while cm:
                b = cm & -cm
                cm ^= b
                v = _BIT_IDX[b]
                d = (adj_masks[v] & comp).bit_count()
                deg_sum += d
                if d > max_deg:
                    max_deg = d
                if d == 1:
                    endpoints += 1
                    start_v = v
            if comp_sz >= 2 and max_deg <= 2 and endpoints == 2 and deg_sum == 2 * (comp_sz - 1):
                is_path = True
                order = [start_v]
                prev = -1
                cur = start_v
                while len(order) < comp_sz:
                    nb = adj_masks[cur] & comp
                    if prev != -1:
                        nb &= ~(1 << prev)
                    nxt_v = _BIT_IDX[nb]
                    order.append(nxt_v)
                    prev, cur = cur, nxt_v
                path_order = tuple(order)

        comps.append((comp, comp.bit_count(), color0, color1, is_path, path_order))
        if not comp_bip:
            is_bipartite = False

    return nodes, n, node_to_idx, tuple(adj), tuple(adj_masks), tuple(comps), is_bipartite


def _reconstruct_bidir_moves(
    meet_state: int,
    fwd_parent: dict[int, int],
    bwd_parent: dict[int, int],
    nodes: tuple[str, ...],
) -> list[tuple[str, str, str]]:
    moves: list[tuple[str, str, str]] = []
    cur = meet_state
    while True:
        enc = fwd_parent[cur]
        if enc == -1:
            break
        cur = enc >> 10
        moves.append(("w" if (cur & 1) == 0 else "B", nodes[(enc >> 5) & 31], nodes[enc & 31]))
    moves.reverse()
    cur = meet_state
    while True:
        enc = bwd_parent[cur]
        if enc == -1:
            break
        nxt_s = enc >> 10
        moves.append(("w" if (cur & 1) == 0 else "B", nodes[(enc >> 5) & 31], nodes[enc & 31]))
        cur = nxt_s
    return moves


def _solve_swap_masks(
    initial_white: int,
    initial_black: int,
    start_turn: str,
    compiled,
    max_steps: Optional[int] = None,
) -> Optional[list[tuple[str, str, str]]]:
    """Bidirectional bitmask BFS for Knight Swap with connected-component, bipartite, and path pruning."""
    nodes, n, _, adj, adj_masks, comps, is_bipartite = compiled
    target_white = initial_black
    target_black = initial_white
    if initial_white == target_white and initial_black == target_black:
        return []

    for comp, comp_sz, c0, _, is_path, path_order in comps:
        wc = (initial_white & comp).bit_count()
        bc = (initial_black & comp).bit_count()
        if wc != bc:
            return None
        if wc > 0 and comp_sz == wc + bc and (initial_white & comp) != (initial_black & comp):
            return None
        if is_bipartite and wc > 0:
            d0 = (initial_white & c0).bit_count() - (initial_black & c0).bit_count()
            if max_steps is not None and 2 * abs(d0) > max_steps:
                return None
            if is_path:
                # Tokens on a path can never cross; initial color sequence must be its own color-swapped reverse
                seq_mask = initial_white | initial_black
                lo = 0
                hi = comp_sz - 1
                while lo < hi:
                    b_lo = 1 << path_order[lo]
                    while lo < hi and not (seq_mask & b_lo):
                        lo += 1
                        b_lo = 1 << path_order[lo]
                    b_hi = 1 << path_order[hi]
                    while lo < hi and not (seq_mask & b_hi):
                        hi -= 1
                        b_hi = 1 << path_order[hi]
                    if lo < hi:
                        if bool(initial_white & b_lo) != bool(initial_black & b_hi):
                            return None
                        lo += 1
                        hi -= 1

    if n > 30:
        return None  # callers with n > 30 dispatch to _solve_swap_large

    bit_idx = _BIT_IDX
    shift_b = n + 1
    shift_w = 2 * n + 1
    b_mask_all = (1 << n) - 1
    start_bit = 0 if start_turn == "w" else 1
    start_state = (initial_white << shift_w) | (initial_black << shift_b) | start_bit
    goal_same = (target_white << shift_w) | (target_black << shift_b) | start_bit

    fwd_parent: dict[int, int] = {start_state: -1}
    fwd_layer: list[int] = [start_state]
    fwd_depth = 0

    if is_bipartite:
        # Every move flips bipartition parity, so any swap takes an even number of moves and ends on start_turn
        bwd_parent: dict[int, int] = {goal_same: -1}
        bwd_layer: list[int] = [goal_same]
    else:
        goal_other = goal_same ^ 1
        bwd_parent = {goal_same: -1, goal_other: -1}
        bwd_layer = [goal_same, goal_other]
    bwd_depth = 0

    while fwd_layer and bwd_layer:
        if max_steps is not None and fwd_depth + bwd_depth > max_steps:
            return None

        if len(fwd_layer) <= len(bwd_layer):
            next_layer: list[int] = []
            for state in fwd_layer:
                turn = state & 1
                w = state >> shift_w
                b = (state >> shift_b) & b_mask_all
                empty = b_mask_all ^ (w | b)
                if turn == 0:
                    rem = w
                    w_only = w
                    b_shifted = b << shift_b
                    base_shift = shift_w
                    next_turn = 1
                else:
                    rem = b
                    b_only = b
                    w_shifted = w << shift_w
                    base_shift = shift_b
                    next_turn = 0

                if turn == 0:
                    while rem:
                        pos_bit = rem & -rem
                        rem ^= pos_bit
                        pos = bit_idx[pos_bit]
                        if not (adj_masks[pos] & empty):
                            continue
                        base_ns = ((w_only ^ pos_bit) << shift_w) | b_shifted | next_turn
                        for nbr, nbr_bit in adj[pos]:
                            if not (empty & nbr_bit):
                                continue
                            ns = base_ns | (nbr_bit << base_shift)
                            if ns not in fwd_parent:
                                fwd_parent[ns] = (state << 10) | (pos << 5) | nbr
                                if ns in bwd_parent:
                                    return _reconstruct_bidir_moves(ns, fwd_parent, bwd_parent, nodes)
                                next_layer.append(ns)
                else:
                    while rem:
                        pos_bit = rem & -rem
                        rem ^= pos_bit
                        pos = bit_idx[pos_bit]
                        if not (adj_masks[pos] & empty):
                            continue
                        base_ns = w_shifted | ((b_only ^ pos_bit) << shift_b) | next_turn
                        for nbr, nbr_bit in adj[pos]:
                            if not (empty & nbr_bit):
                                continue
                            ns = base_ns | (nbr_bit << base_shift)
                            if ns not in fwd_parent:
                                fwd_parent[ns] = (state << 10) | (pos << 5) | nbr
                                if ns in bwd_parent:
                                    return _reconstruct_bidir_moves(ns, fwd_parent, bwd_parent, nodes)
                                next_layer.append(ns)
            fwd_layer = next_layer
            fwd_depth += 1
        else:
            next_layer = []
            for state in bwd_layer:
                prev_turn = 1 - (state & 1)
                w = state >> shift_w
                b = (state >> shift_b) & b_mask_all
                empty = b_mask_all ^ (w | b)
                if prev_turn == 0:
                    rem = w
                    w_only = w
                    b_shifted = b << shift_b
                    base_shift = shift_w
                else:
                    rem = b
                    b_only = b
                    w_shifted = w << shift_w
                    base_shift = shift_b

                if prev_turn == 0:
                    while rem:
                        pos_bit = rem & -rem
                        rem ^= pos_bit
                        pos = bit_idx[pos_bit]
                        if not (adj_masks[pos] & empty):
                            continue
                        base_ps = ((w_only ^ pos_bit) << shift_w) | b_shifted | prev_turn
                        for nbr, nbr_bit in adj[pos]:
                            if not (empty & nbr_bit):
                                continue
                            ps = base_ps | (nbr_bit << base_shift)
                            if ps not in bwd_parent:
                                bwd_parent[ps] = (state << 10) | (nbr << 5) | pos
                                if ps in fwd_parent:
                                    return _reconstruct_bidir_moves(ps, fwd_parent, bwd_parent, nodes)
                                next_layer.append(ps)
                else:
                    while rem:
                        pos_bit = rem & -rem
                        rem ^= pos_bit
                        pos = bit_idx[pos_bit]
                        if not (adj_masks[pos] & empty):
                            continue
                        base_ps = w_shifted | ((b_only ^ pos_bit) << shift_b) | prev_turn
                        for nbr, nbr_bit in adj[pos]:
                            if not (empty & nbr_bit):
                                continue
                            ps = base_ps | (nbr_bit << base_shift)
                            if ps not in bwd_parent:
                                bwd_parent[ps] = (state << 10) | (nbr << 5) | pos
                                if ps in fwd_parent:
                                    return _reconstruct_bidir_moves(ps, fwd_parent, bwd_parent, nodes)
                                next_layer.append(ps)
            bwd_layer = next_layer
            bwd_depth += 1

    return None


class KnightSwapLogic:
    """Core game logic for Knight Swap puzzles."""

    @staticmethod
    def is_knight_move(a: str, b: str) -> bool:
        """Check if moving from square 'a' to square 'b' is a legal knight move."""
        a_col = ord(a[0].upper()) - ord("A") + 1
        a_row = int(a[1:])
        b_col = ord(b[0].upper()) - ord("A") + 1
        b_row = int(b[1:])
        dc = abs(a_col - b_col)
        dr = abs(a_row - b_row)
        return (dc == 1 and dr == 2) or (dc == 2 and dr == 1)

    @staticmethod
    def is_connected(graph: dict[str, list[str]]) -> bool:
        """Check if a graph is connected (all nodes reachable from any starting node)."""
        n = len(graph)
        if n <= 1:
            return True
        nodes = list(graph)
        idx = {pos: i for i, pos in enumerate(nodes)}
        adj = [tuple(idx[nbr] for nbr in graph[pos] if nbr in idx) for pos in nodes]
        visited = 1
        frontier = 1
        while frontier:
            nxt = 0
            f = frontier
            while f:
                bit = f & -f
                f ^= bit
                for nbr in adj[bit.bit_length() - 1]:
                    nbr_bit = 1 << nbr
                    if not (visited & nbr_bit):
                        visited |= nbr_bit
                        nxt |= nbr_bit
            frontier = nxt
        return visited == (1 << n) - 1

    @staticmethod
    def generate_board(num_nodes: int, rng: Random, max_attempts: int = 1000) -> dict[str, list[str]]:
        """Generate a random connected board where edges represent valid knight moves."""
        adj_masks = _CANDIDATE_ADJ_MASKS
        squares = _CANDIDATE_SQUARES
        attempts = 0
        while True:
            attempts += 1
            picked = rng.sample(_CANDIDATE_RANGE, num_nodes)
            picked_mask = 0
            for idx in picked:
                picked_mask |= 1 << idx

            if num_nodes > 1:
                start_bit = 1 << picked[0]
                visited = start_bit
                frontier = start_bit
                while frontier:
                    bit = frontier & -frontier
                    frontier ^= bit
                    nbrs = adj_masks[bit.bit_length() - 1] & picked_mask & ~visited
                    if nbrs:
                        visited |= nbrs
                        frontier |= nbrs
                if visited != picked_mask:
                    if attempts > max_attempts:
                        raise Exception(f"Failed to generate connected board after {max_attempts} attempts")
                    continue

            graph: dict[str, list[str]] = {}
            for idx in picked:
                am = adj_masks[idx]
                nbrs = [squares[j] for j in picked if am & (1 << j)]
                nbrs.sort()
                graph[squares[idx]] = nbrs
            return graph

    @staticmethod
    def solve_swap(
        board: dict[str, list[str]], pieces: dict[str, str], start_turn: str = "w"
    ) -> Optional[list[tuple[str, str, str]]]:
        """Find a sequence of moves to swap white and black pieces positions."""
        compiled = _compile_board(board)
        node_to_idx = compiled[2]
        initial_white = 0
        initial_black = 0
        for pos, piece in pieces.items():
            if piece == "w":
                initial_white |= 1 << node_to_idx[pos]
            elif piece == "B":
                initial_black |= 1 << node_to_idx[pos]

        if compiled[1] <= 30:
            return _solve_swap_masks(initial_white, initial_black, start_turn, compiled)

        initial_white_set = frozenset(pos for pos, piece in pieces.items() if piece == "w")
        initial_black_set = frozenset(pos for pos, piece in pieces.items() if piece == "B")
        initial_state_t = (initial_white_set, initial_black_set, start_turn)
        queue_t = collections.deque([initial_state_t])
        parent_t: dict[
            tuple[frozenset[str], frozenset[str], str],
            Optional[tuple[tuple[frozenset[str], frozenset[str], str], tuple[str, str, str]]],
        ] = {initial_state_t: None}
        while queue_t:
            w_set, b_set, turn_s = queue_t.popleft()
            occ_set = w_set | b_set
            cur_set = w_set if turn_s == "w" else b_set
            next_turn_s = "B" if turn_s == "w" else "w"
            for pos in cur_set:
                for nbr in board[pos]:
                    if nbr in occ_set:
                        continue
                    if turn_s == "w":
                        nw_set = (w_set - {pos}) | {nbr}
                        nb_set = b_set
                    else:
                        nw_set = w_set
                        nb_set = (b_set - {pos}) | {nbr}
                    ns_t = (nw_set, nb_set, next_turn_s)
                    if ns_t not in parent_t:
                        parent_t[ns_t] = ((w_set, b_set, turn_s), (turn_s, pos, nbr))
                        if nw_set == initial_black_set and nb_set == initial_white_set:
                            moves: list[tuple[str, str, str]] = []
                            cur_t = ns_t
                            while parent_t[cur_t] is not None:
                                prev_t, mv = parent_t[cur_t]  # type: ignore[misc]
                                moves.append(mv)
                                cur_t = prev_t
                            moves.reverse()
                            return moves
                        queue_t.append(ns_t)
        return None


class KnightSwapDataset(ProceduralDataset):
    """Generates Knight Swap puzzles with configurable parameters."""

    def __init__(self, config: KnightSwapConfig):
        super().__init__(config=config, seed=config.seed, size=config.size)
        self.game_logic = KnightSwapLogic()

    def _format_board(self, board: dict[str, list[str]], pieces: dict[str, str]) -> str:
        """Format the board state as a string."""
        positions = list(board.keys())
        if not positions:
            return ""

        columns = sorted(set(pos[0] for pos in positions))
        rows = sorted(set(int(pos[1:]) for pos in positions), reverse=True)

        lines = []
        # Header
        lines.append("    " + "   ".join(columns))
        lines.append("   " + "----" * len(columns))

        # Board rows
        for row in rows:
            line = f"{row} |"
            for col in columns:
                pos = col + str(row)
                if pos in pieces:
                    piece = pieces[pos] if pieces[pos] is not None else "."
                    line += f" {piece} |"
                else:
                    line += "   |"
            lines.append(line)
            lines.append("   " + "----" * len(columns))

        return "\n".join(lines)

    def _format_moves(self, moves: list[tuple[str, str, str]]) -> str:
        """Format the solution moves as a string."""
        if not moves:
            return "No"
        return json.dumps([f"{color},{start},{end}" for color, start, end in moves])

    def __getitem__(self, idx: int) -> dict:
        """Generate a single Knight Swap puzzle."""
        rng = Random(self.seed + idx)

        # Decide if this should be an impossible puzzle (fixed per item, not per attempt)
        make_impossible = rng.random() < self.config.impossible_ratio

        # Keep trying with new boards until we succeed
        board_attempts = 0
        min_steps = self.config.min_steps
        max_steps = self.config.max_steps
        num_pieces = self.config.min_pieces
        while board_attempts < self.config.max_attempts:
            try:
                # Generate a new board
                num_nodes = rng.randint(self.config.min_nodes, self.config.max_nodes)
                board = self.game_logic.generate_board(num_nodes, rng, max_attempts=self.config.max_attempts)
                compiled = _compile_board(board)
                n_nodes = compiled[1]
                positions = list(board.keys())
                pos_indices = tuple(range(n_nodes))
                step_limit = None if make_impossible else max_steps

                # Try different piece placements on this board
                for _ in range(50):  # Reduced attempts per board since we try multiple boards
                    # Use fixed number of pieces for more reliable generation
                    white_positions = rng.sample(pos_indices, num_pieces)
                    white_set = set(white_positions)
                    remaining = [i for i in pos_indices if i not in white_set]
                    black_positions = rng.sample(remaining, num_pieces)

                    initial_white = 0
                    for p_idx in white_positions:
                        initial_white |= 1 << p_idx
                    initial_black = 0
                    for p_idx in black_positions:
                        initial_black |= 1 << p_idx

                    pieces: Optional[dict[str, Optional[str]]] = None

                    # Try both starting turns
                    for start_turn in ("w", "B"):
                        if n_nodes <= 30:
                            solution = _solve_swap_masks(
                                initial_white, initial_black, start_turn, compiled, max_steps=step_limit
                            )
                        else:
                            pieces = {pos: None for pos in positions}
                            for pos in white_positions:
                                pieces[positions[pos]] = "w"
                            for pos in black_positions:
                                pieces[positions[pos]] = "B"
                            solution = self.game_logic.solve_swap(board, pieces, start_turn)

                        # Accept solutions with more flexible length requirements
                        if (make_impossible and solution is None) or (
                            not make_impossible and solution is not None and min_steps <= len(solution) <= max_steps
                        ):
                            if pieces is None:
                                pieces = {pos: None for pos in positions}
                                for pos in white_positions:
                                    pieces[positions[pos]] = "w"
                                for pos in black_positions:
                                    pieces[positions[pos]] = "B"

                            board_str = self._format_board(board, pieces)
                            solution_str = self._format_moves(solution) if solution else "No"

                            # Generate board states for solvable puzzles
                            board_states = []
                            if solution is not None:
                                current_pieces = dict(pieces)
                                board_states.append(dict(current_pieces))  # Initial state

                                for color, start, end in solution:
                                    current_pieces[end] = current_pieces[start]
                                    current_pieces[start] = None
                                    board_states.append(dict(current_pieces))

                            return {
                                "question": QUESTION_TEMPLATE.format(board=board_str, start_turn=start_turn),
                                "answer": solution_str,
                                "metadata": {
                                    "source_dataset": DATASET_NAME,
                                    "source_index": idx,
                                    "board": board,
                                    "pieces": pieces,
                                    "start_turn": start_turn,
                                    "solution": solution,
                                    "is_possible": solution is not None,
                                    "num_steps": len(solution) if solution else 0,
                                    "board_states": board_states if solution is not None else None,
                                    "difficulty": {
                                        "nodes": (self.config.min_nodes, self.config.max_nodes),
                                        "pieces": (self.config.min_pieces, self.config.max_pieces),
                                        "steps": (self.config.min_steps, self.config.max_steps),
                                    },
                                },
                            }

            except Exception:
                pass  # If board generation fails, we'll try again with a new board

            board_attempts += 1

        raise ValueError(f"Failed to generate valid puzzle after trying {self.config.max_attempts} different boards")

    def score_answer(self, answer: Optional[str], entry: dict) -> float:
        """Score the user's solution for the Knight Swap puzzle.

        The answer should be either:
        - "No" if the puzzle is impossible
        - A JSON list of moves in format ["color,start,end", ...] where color is 'w' or 'B'

        Returns:
        - 1.0 for correct answer (either "No" for impossible puzzles or valid solution of optimal length)
        - A proportional score for correct but longer solutions
        - 0.05 for valid moves that don't solve the puzzle
        - 0.0 for invalid format or None
        """
        if not isinstance(answer, str):
            return 0.0

        answer = answer.strip()
        if len(answer) == 0:
            return 0.0

        # Handle impossible puzzles
        if not entry["metadata"]["is_possible"]:
            return 1.0 if answer.lower() == "no" else 0.0

        # Handle "No" answer for possible puzzles
        if answer.lower() == "no":
            return 0.0

        try:
            # Parse moves from JSON list
            move_list = json.loads(answer)
            if not isinstance(move_list, list):
                return 0.0

            # Parse moves
            moves = []
            for move_str in move_list:
                color, start, end = move_str.split(",")
                if color not in ("w", "B"):
                    return 0.0
                moves.append((color, start, end))

            # Validate and apply moves
            board = entry["metadata"]["board"]
            pieces = dict(entry["metadata"]["pieces"])
            current_turn = entry["metadata"]["start_turn"]

            # Track board states after each move
            board_states = []
            board_states.append(dict(pieces))  # Initial state

            for color, start, end in moves:
                if color != current_turn:
                    return 0.0
                if start not in pieces or pieces[start] != color:
                    return 0.0
                if end not in board[start]:
                    return 0.0
                if end in pieces and pieces[end] is not None:
                    return 0.0

                # Apply move
                pieces[end] = pieces[start]
                pieces[start] = None
                current_turn = "B" if current_turn == "w" else "w"

                # Store board state after this move
                board_states.append(dict(pieces))

            # Check if solved
            white_positions = {pos for pos, piece in pieces.items() if piece == "w"}
            black_positions = {pos for pos, piece in pieces.items() if piece == "B"}
            initial_white = {pos for pos, piece in entry["metadata"]["pieces"].items() if piece == "w"}
            initial_black = {pos for pos, piece in entry["metadata"]["pieces"].items() if piece == "B"}

            if white_positions == initial_black and black_positions == initial_white:
                optimal_moves = len(entry["metadata"]["solution"])
                # Add board states to metadata if solution is valid
                entry["metadata"]["board_states"] = board_states
                if len(moves) <= optimal_moves:
                    return 1.0
                else:
                    return optimal_moves / len(moves)
            return 0.05

        except Exception:
            return 0.0


class KnightSwapCurriculum(BaseCurriculum):
    def __init__(self):
        super().__init__(KnightSwapCurriculum.__name__, KnightSwapConfig)

        self._define_attributes(
            RangeAttributeDefinition(
                name="nodes",
                levels=[4, 6, 8, 10, 12],
                description="Number of nodes (board size)",
                lower_field_name="min_nodes",
                upper_field_name="max_nodes",
            ),
            RangeAttributeDefinition(
                name="pieces",
                levels=[2, 3, 4, 5, 6],
                description="Number of pieces per color",
                lower_field_name="min_pieces",
                upper_field_name="max_pieces",
            ),
            RangeAttributeDefinition(
                name="steps",
                levels=[1, 10, 20, 30],
                description="Number of steps in the solution",
                lower_field_name="min_steps",
                upper_field_name="max_steps",
                ensure_interval=True,
            ),
        )


register_dataset(DATASET_NAME, KnightSwapDataset, KnightSwapConfig, KnightSwapCurriculum)

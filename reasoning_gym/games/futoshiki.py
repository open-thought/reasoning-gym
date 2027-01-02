"""Futoshiki puzzle generator"""

import copy
import itertools
from dataclasses import dataclass
from random import Random
from typing import Any, Optional

from ..coaching import BaseCurriculum, RangeAttributeDefinition
from ..factory import ProceduralDataset, register_dataset

DATASET_NAME = "futoshiki"

# Precomputed bitmask lookup tables (bit i represents value i + 1)
_POPCOUNT = tuple(bin(m).count("1") for m in range(512))
_LSB_VAL = tuple((m & -m).bit_length() if m else 0 for m in range(512))
_MSB_VAL = tuple(m.bit_length() if m else 0 for m in range(512))
_BIT_TO_VAL = {1 << i: i + 1 for i in range(16)}
_MIN_MASK = tuple(((1 << 16) - 1) if k <= 1 else (((1 << 16) - 1) ^ ((1 << (k - 1)) - 1)) for k in range(18))
_MAX_MASK = tuple(0 if k <= 0 else ((1 << k) - 1 if k < 16 else ((1 << 16) - 1)) for k in range(18))


def _build_board_tables(
    size: int,
) -> tuple[
    tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], tuple[tuple[int, int], ...]
]:
    n2 = size * size
    peers: list[tuple[int, ...]] = []
    cell_rc: list[tuple[int, int]] = []
    for idx in range(n2):
        r, c = divmod(idx, size)
        cell_rc.append((r, c))
        row_base = r * size
        p = [row_base + cc for cc in range(size) if cc != c]
        p.extend(rr * size + c for rr in range(size) if rr != r)
        peers.append(tuple(p))
    rows = tuple(tuple(r * size + c for c in range(size)) for r in range(size))
    cols = tuple(tuple(r * size + c for r in range(size)) for c in range(size))
    return tuple(peers), rows, cols, tuple(cell_rc)


_BOARD_TABLES: dict[
    int,
    tuple[
        tuple[tuple[int, ...], ...],
        tuple[tuple[int, ...], ...],
        tuple[tuple[int, ...], ...],
        tuple[tuple[int, int], ...],
    ],
] = {n: _build_board_tables(n) for n in range(4, 10)}


def _get_board_tables(
    size: int,
) -> tuple[
    tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], tuple[tuple[int, int], ...]
]:
    tables = _BOARD_TABLES.get(size)
    if tables is None:
        tables = _build_board_tables(size)
        _BOARD_TABLES[size] = tables
    return tables


def _compile_constraints(
    size: int, constraints: dict[tuple[tuple[int, int], tuple[int, int]], str]
) -> tuple[list[list[int]], list[list[int]], list[tuple[int, int]]]:
    n2 = size * size
    less_adj: list[list[int]] = [[] for _ in range(n2)]
    greater_adj: list[list[int]] = [[] for _ in range(n2)]
    edges: list[tuple[int, int]] = []
    for ((r1, c1), (r2, c2)), rel in constraints.items():
        u = r1 * size + c1
        v = r2 * size + c2
        if rel == "<":
            less_adj[u].append(v)
            greater_adj[v].append(u)
            edges.append((u, v))
        elif rel == ">":
            less_adj[v].append(u)
            greater_adj[u].append(v)
            edges.append((v, u))
    return less_adj, greater_adj, edges


def _propagate(
    st: list[int],
    q: list[int],
    dr: int,
    dc: int,
    peers: tuple[tuple[int, ...], ...],
    rows: tuple[tuple[int, ...], ...],
    cols: tuple[tuple[int, ...], ...],
    cell_rc: tuple[tuple[int, int], ...],
    less_adj: list[list[int]],
    greater_adj: list[list[int]],
    edges: list[tuple[int, int]],
    all_mask: int,
) -> tuple[int, int] | None:
    lsb_val = _LSB_VAL
    msb_val = _MSB_VAL
    min_mask = _MIN_MASK
    max_mask = _MAX_MASK
    while True:
        while q:
            u = q.pop()
            bit = st[u]
            if bit == 0:
                return None
            ur, uc = cell_rc[u]
            dr |= 1 << ur
            dc |= 1 << uc
            for p in peers[u]:
                m = st[p]
                if m & bit:
                    m ^= bit
                    if m == 0:
                        return None
                    st[p] = m
                    if (m & (m - 1)) == 0:
                        q.append(p)
                    else:
                        pr, pc = cell_rc[p]
                        dr |= 1 << pr
                        dc |= 1 << pc
            if less_adj[u]:
                mn = min_mask[lsb_val[bit] + 1]
                for v in less_adj[u]:
                    m = st[v]
                    nm = m & mn
                    if nm != m:
                        if nm == 0:
                            return None
                        st[v] = nm
                        vr, vc = cell_rc[v]
                        dr |= 1 << vr
                        dc |= 1 << vc
                        if (nm & (nm - 1)) == 0:
                            q.append(v)
            if greater_adj[u]:
                mx = max_mask[msb_val[bit] - 1]
                for v in greater_adj[u]:
                    m = st[v]
                    nm = m & mx
                    if nm != m:
                        if nm == 0:
                            return None
                        st[v] = nm
                        vr, vc = cell_rc[v]
                        dr |= 1 << vr
                        dc |= 1 << vc
                        if (nm & (nm - 1)) == 0:
                            q.append(v)

        if not edges:
            new_q = False
            while dr:
                rb_bit = dr & -dr
                dr ^= rb_bit
                unit = rows[rb_bit.bit_length() - 1]
                once = 0
                twice = 0
                for c_idx in unit:
                    m = st[c_idx]
                    twice |= once & m
                    once |= m
                if once != all_mask:
                    return None
                unique = once ^ twice
                if unique:
                    for c_idx in unit:
                        u = st[c_idx] & unique
                        if u:
                            if u & (u - 1):
                                return None
                            if st[c_idx] != u:
                                st[c_idx] = u
                                q.append(c_idx)
                                new_q = True
            while dc:
                cb_bit = dc & -dc
                dc ^= cb_bit
                unit = cols[cb_bit.bit_length() - 1]
                once = 0
                twice = 0
                for c_idx in unit:
                    m = st[c_idx]
                    twice |= once & m
                    once |= m
                if once != all_mask:
                    return None
                unique = once ^ twice
                if unique:
                    for c_idx in unit:
                        u = st[c_idx] & unique
                        if u:
                            if u & (u - 1):
                                return None
                            if st[c_idx] != u:
                                st[c_idx] = u
                                q.append(c_idx)
                                new_q = True
            if not new_q:
                return (dr, dc)
        else:
            changed = False
            for lo, hi in edges:
                mlo = st[lo]
                mhi = st[hi]
                mn = min_mask[lsb_val[mlo] + 1]
                nm = mhi & mn
                if nm != mhi:
                    if nm == 0:
                        return None
                    st[hi] = nm
                    changed = True
                    vr, vc = cell_rc[hi]
                    dr |= 1 << vr
                    dc |= 1 << vc
                    if (nm & (nm - 1)) == 0:
                        q.append(hi)
                    mhi = nm
                mx = max_mask[msb_val[mhi] - 1]
                nm = mlo & mx
                if nm != mlo:
                    if nm == 0:
                        return None
                    st[lo] = nm
                    changed = True
                    vr, vc = cell_rc[lo]
                    dr |= 1 << vr
                    dc |= 1 << vc
                    if (nm & (nm - 1)) == 0:
                        q.append(lo)
            if q:
                continue
            while dr:
                rb_bit = dr & -dr
                dr ^= rb_bit
                unit = rows[rb_bit.bit_length() - 1]
                once = 0
                twice = 0
                for c_idx in unit:
                    m = st[c_idx]
                    twice |= once & m
                    once |= m
                if once != all_mask:
                    return None
                unique = once ^ twice
                if unique:
                    for c_idx in unit:
                        u = st[c_idx] & unique
                        if u:
                            if u & (u - 1):
                                return None
                            if st[c_idx] != u:
                                st[c_idx] = u
                                q.append(c_idx)
                                changed = True
            while dc:
                cb_bit = dc & -dc
                dc ^= cb_bit
                unit = cols[cb_bit.bit_length() - 1]
                once = 0
                twice = 0
                for c_idx in unit:
                    m = st[c_idx]
                    twice |= once & m
                    once |= m
                if once != all_mask:
                    return None
                unique = once ^ twice
                if unique:
                    for c_idx in unit:
                        u = st[c_idx] & unique
                        if u:
                            if u & (u - 1):
                                return None
                            if st[c_idx] != u:
                                st[c_idx] = u
                                q.append(c_idx)
                                changed = True
            if not changed and not q:
                return (dr, dc)


@dataclass
class FutoshikiConfig:
    """Configuration for Futoshiki puzzle generation"""

    min_board_size: int = 4  # Board will be NxN where N is this value
    max_board_size: int = 9
    min_difficulty: int = 0
    max_difficulty: int = 3
    seed: Optional[int] = None
    size: int = 500  # Virtual dataset size

    def validate(self):
        """Validate configuration parameters"""
        assert 4 <= self.min_board_size <= self.max_board_size, "board_size must be between 4 and 9"
        assert 0 <= self.min_difficulty <= self.max_difficulty, "difficulty must be between 0 and 3"


class FutoshikiDataset(ProceduralDataset):
    """Generates Futoshiki puzzles with configurable board size and difficulty"""

    def __init__(self, config: FutoshikiConfig):
        super().__init__(config=config, seed=config.seed, size=config.size)

    def __len__(self) -> int:
        return self.config.size

    def __iter__(self):
        self._current_idx = 0
        return self

    def __next__(self):
        if self._current_idx >= self.config.size:
            raise StopIteration
        item = self[self._current_idx]
        self._current_idx += 1
        return item

    def __getitem__(self, idx: int) -> dict:
        """
        Generate a single Futoshiki puzzle with blanks, represented by 0s, and constraints.
        Clues are pre-filled numbers in the grid.
        Constraints are adjacent cell pairs which may have '<' or '>' relations.
        Difficulty in [0..3] affects number of clues and constraints.
        """
        rng = Random(self.seed + idx)
        board_size = rng.randint(self.config.min_board_size, self.config.max_board_size)
        difficulty = rng.randint(self.config.min_difficulty, self.config.max_difficulty)

        # Generate random "solved" Futoshiki grid
        solution = self._generate_random_solution(board_size, rng)
        # Add random adjacency constraints consistent with generated solved grid
        constraints = self._generate_random_constraints(solution, difficulty, rng)
        # Starting with full solution, remove clues to desired difficulty
        puzzle = self._remove_clues(copy.deepcopy(solution), constraints, rng)

        # Format as strings
        puzzle_str = self._puzzle_to_string(puzzle, constraints)
        solution_str = self._puzzle_to_string(solution, constraints)

        question = (
            f"Solve the following {board_size}x{board_size} Futoshiki puzzle:\n\n"
            f"{puzzle_str}\n\n"
            "Ensure your answer follows the same format as the puzzle above, just replace blanks (_) with the correct value for the cell.\n"
            "Use < and > for horizontal constraints. Use \u2227 and \u2228 for vertical constraints.\n"
            f"Remember, in Futoshiki each row and column must contain each number from 1 to {board_size} exactly once."
        )

        constraints_meta = [(r1, c1, r2, c2, sign) for ((r1, c1), (r2, c2)), sign in constraints.items()]

        return {
            "question": question,
            "answer": solution_str,
            "metadata": {
                "source_dataset": DATASET_NAME,
                "source_index": idx,
                "puzzle": puzzle,
                "constraints": constraints_meta,
                "solution": solution,
                "board_size": board_size,
                "difficulty_rating": difficulty,
                "difficulty": {
                    "board_size": (self.config.min_board_size, self.config.max_board_size),
                    "difficulty": (self.config.min_difficulty, self.config.max_difficulty),
                },
            },
        }

    def _puzzle_to_string(
        self, puzzle_grid: list[list[int]], constraints: dict[tuple[tuple[int, int], tuple[int, int]], str]
    ) -> str:
        """
        Formats a Futoshiki puzzle grid as a string with constraints.
        Constraints are represented as '<', '>', '\u2227', or '\u2228' between adjacent cells.
        """
        n = len(puzzle_grid)

        def cell_str(val: int) -> str:
            return str(val) if val != 0 else "_"

        # Helper to look up constraints between two adjacent cells
        def get_constraint(r1: int, c1: int, r2: int, c2: int) -> Optional[str]:
            sign = constraints.get(((r1, c1), (r2, c2)))
            if sign is not None:
                if r1 == r2:
                    return sign
                return "\u2228" if sign == ">" else "\u2227"
            sign = constraints.get(((r2, c2), (r1, c1)))
            if sign is not None:
                if r1 == r2:
                    return ">" if sign == "<" else "<"
                return "\u2227" if sign == ">" else "\u2228"
            return None

        lines = []

        for r in range(n):
            # Build the row string with horizontal constraints
            row_cells = []
            for c in range(n):
                row_cells.append(cell_str(puzzle_grid[r][c]))
                if c < n - 1:
                    hc = get_constraint(r, c, r, c + 1)
                    row_cells.append(hc if hc else " ")
            lines.append(" ".join(row_cells))

            # If not the last row, build the line of vertical constraints
            if r < n - 1:
                vert_cells = []
                for c in range(n):
                    vc = get_constraint(r, c, r + 1, c)
                    if vc:
                        vert_cells.append(vc)
                    else:
                        vert_cells.append(" ")
                    # Space out columns so vertical symbols line up under the correct spot
                    if c < n - 1:
                        vert_cells.append(" ")
                lines.append(" ".join(vert_cells))

        return "\n".join(lines)

    def _solve_logical(
        self,
        grid: list[list[int]],
        constraints: dict[tuple[tuple[int, int], tuple[int, int]], str],
    ) -> tuple[list[list[int]], list[list[set[int]]]]:
        """
        Apply logical rules to progress solution.
        Returns current state if logical rules can't progress further.
        Logical rules are implemented based on the descriptions here: https://futoshiki.uk/
        """
        size, working_grid = len(grid), copy.deepcopy(grid)

        # Starting point all numbers are candidates for all unfilled squares
        candidates: list[list[set[int]]] = [
            [set(range(1, len(grid) + 1)) if grid[r][c] == 0 else {grid[r][c]} for c in range(len(grid))]
            for r in range(len(grid))
        ]

        # Any cells > another cannot be 1, and any cells < another cannot be `size`
        # This is separated from the repeated function below to avoid redundant checks
        for ((r1, c1), (_, _)), rel in constraints.items():
            if rel == ">":
                candidates[r1][c1].discard(1)
            elif rel == "<":
                candidates[r1][c1].discard(size)

        def _update_grid():
            """Update solution wherever a cell's candidates set is reduced to a single element."""
            for r in range(len(working_grid)):
                for c in range(len(working_grid)):
                    if working_grid[r][c] == 0 and len(candidates[r][c]) == 1:
                        working_grid[r][c] = next(iter(candidates[r][c]))

        def _try_solve_logical() -> bool:
            progress = False

            # Eliminate candidates based on numbers already placed
            # If a number is placed in a cell, it cannot be a candidate for any other cell in the same row or column
            for r in range(len(working_grid)):
                for c in range(len(working_grid)):
                    if working_grid[r][c] == 0:
                        continue
                    for cc in range(len(working_grid)):
                        if cc != c and working_grid[r][c] in candidates[r][cc]:
                            candidates[r][cc].discard(working_grid[r][c])
                            progress = True
                    for rr in range(len(working_grid)):
                        if rr != r and working_grid[r][c] in candidates[rr][c]:
                            candidates[rr][c].discard(working_grid[r][c])
                            progress = True

            _update_grid()

            # Eliminate candidates based on constraints
            # Based on currently filled values, eliminate candidates that violate constraints
            def _eliminate_by_constraint(rc_less: tuple[int, int], rc_greater: tuple[int, int]) -> bool:
                r_less, c_less = rc_less
                r_greater, c_greater = rc_greater
                progress = False

                if working_grid[r_less][c_less] != 0:
                    # greater must only have candidates > less
                    for v in candidates[r_greater][c_greater].copy():
                        if v <= working_grid[r_less][c_less] and v in candidates[r_greater][c_greater]:
                            candidates[r_greater][c_greater].discard(v)
                            progress = True

                if working_grid[r_greater][c_greater] != 0:
                    # less must only have candidates < greater
                    for v in candidates[r_less][c_less].copy():
                        if v >= working_grid[r_greater][c_greater] and v in candidates[r_less][c_less]:
                            candidates[r_less][c_less].discard(v)
                            progress = True

                return progress

            for ((r1, c1), (r2, c2)), rel in constraints.items():
                v1, v2 = working_grid[r1][c1], working_grid[r2][c2]
                if v1 != 0 and v2 != 0:  # both already filled, skip
                    continue
                if rel == "<":
                    progress |= _eliminate_by_constraint((r1, c1), (r2, c2))
                elif rel == ">":
                    progress |= _eliminate_by_constraint((r2, c2), (r1, c1))

            _update_grid()

            # Seek "hidden singles" - cells where a candidate is unique in the row or column
            for r in range(len(working_grid)):
                for c in range(len(working_grid)):
                    if working_grid[r][c] != 0:
                        continue
                    for v in candidates[r][c]:
                        if sum(v in candidates[r][cc] for cc in range(len(working_grid))) == 1:
                            candidates[r][c] = {v}  # candidate unique in row
                            break
                        if sum(v in candidates[rr][c] for rr in range(len(working_grid))) == 1:
                            candidates[r][c] = {v}  # candidate unique in column
                            break

            _update_grid()

            # Seek "naked pairs" if same pair of candidates twice in a row or col, with nothing else in those two cells
            # Remove them from other cells in row/col
            for r in range(len(working_grid)):
                for c in range(len(working_grid)):
                    if working_grid[r][c] != 0 or len(candidates[r][c]) != 2:
                        continue
                    for cc in range(len(working_grid)):
                        if cc != c and candidates[r][cc] == candidates[r][c]:
                            for ccc in range(len(working_grid)):
                                if ccc != c and ccc != cc and candidates[r][c].intersection(candidates[r][ccc]):
                                    candidates[r][ccc] -= candidates[r][c]
                                    progress = True
                    for rr in range(len(working_grid)):
                        if rr != r and candidates[rr][c] == candidates[r][c]:
                            for rrr in range(len(working_grid)):
                                if rrr != r and rrr != rr and candidates[r][c].intersection(candidates[rrr][c]):
                                    candidates[rrr][c] -= candidates[r][c]
                                    progress = True

            _update_grid()

            # Seek "hidden pairs" - same pair of candidates occurs in two cells in a line, but nowhere else in the line
            # alongside other candidates (hence hidden). All other candidates can be removed from those two cells
            for r in range(len(working_grid)):
                for c in range(len(working_grid)):
                    if working_grid[r][c] != 0:
                        continue
                    for cc in range(c + 1, len(working_grid)):
                        if working_grid[r][cc] != 0:
                            continue
                        cand_rc = candidates[r][c]
                        cand_rcc = candidates[r][cc]
                        if len(cand_rc) < 2 or len(cand_rcc) < 2:
                            continue
                        r_c_pairs = tuple(itertools.permutations(cand_rc, 2))
                        r_cc_pairs = set(itertools.permutations(cand_rcc, 2))
                        for pair in r_c_pairs:
                            if pair not in r_cc_pairs:
                                continue
                            otherwise_unique = True
                            for ccc in range(len(working_grid)):
                                if ccc in (c, cc):
                                    continue
                                other = candidates[r][ccc]
                                if pair[0] in other and pair[1] in other:
                                    otherwise_unique = False
                                    break
                            if not otherwise_unique:
                                continue
                            new_set = set(pair)
                            if candidates[r][c] != new_set or candidates[r][cc] != new_set:
                                candidates[r][c] = set(new_set)
                                candidates[r][cc] = new_set
                                progress = True
                            break

                    for rr in range(r + 1, len(working_grid)):
                        if working_grid[rr][c] != 0:
                            continue
                        cand_rc = candidates[r][c]
                        cand_rrc = candidates[rr][c]
                        if len(cand_rc) < 2 or len(cand_rrc) < 2:
                            continue
                        r_c_pairs = tuple(itertools.permutations(cand_rc, 2))
                        rr_c_pairs = set(itertools.permutations(cand_rrc, 2))
                        for pair in r_c_pairs:
                            if pair not in rr_c_pairs:
                                continue
                            otherwise_unique = True
                            for rrr in range(len(working_grid)):
                                if rrr in (r, rr):
                                    continue
                                other = candidates[rrr][c]
                                if pair[0] in other and pair[1] in other:
                                    otherwise_unique = False
                                    break
                            if not otherwise_unique:
                                continue
                            new_set = set(pair)
                            if candidates[r][c] != new_set or candidates[rr][c] != new_set:
                                candidates[r][c] = set(new_set)
                                candidates[rr][c] = new_set
                                progress = True
                            break

            _update_grid()

            # Seek X-wings by rows
            for v in range(1, size + 1):
                # If candidate is in the same 2 positions in 2 rows, and nowhere else in those rows
                # Delete from the 2 intersecting cols

                # Find rows which have exactly 2 instances of the value in their candidate sets
                rows_with_v = [r for r in range(size) if sum(v in candidates[r][c] for c in range(size)) == 2]
                if len(rows_with_v) < 2:
                    continue
                # Check whether the 2 columns with the value are the same in the 2 rows
                cols_with_v_per_row = [set() for _ in range(len(rows_with_v))]
                for i, r in enumerate(rows_with_v):
                    for c in range(size):
                        if v in candidates[r][c]:
                            cols_with_v_per_row[i].add(c)
                # Check if there are a pair of tows with the same cols (there may be more than 2 rows)
                for i in range(len(rows_with_v)):
                    for j in range(i + 1, len(rows_with_v)):
                        if cols_with_v_per_row[i] == cols_with_v_per_row[j]:
                            # Found an X-wing, remove candidate from the 2 cols
                            for c in cols_with_v_per_row[i]:
                                for rr in range(size):
                                    if rr not in (rows_with_v[i], rows_with_v[j]) and v in candidates[rr][c]:
                                        candidates[rr][c].discard(v)
                                        progress = True

            # Seek X-wings by cols
            for v in range(1, size + 1):
                # If candidate is in the same 2 positions in 2 cols, and nowhere else in those cols
                # Delete from the 2 intersecting rows

                # Find cols which have exactly 2 instances of the value in their candidate sets
                cols_with_v = [c for c in range(size) if sum(v in candidates[r][c] for r in range(size)) == 2]
                if len(cols_with_v) < 2:
                    continue
                # Check whether the 2 rows with the value are the same in the 2 cols
                rows_with_v_per_col = [set() for _ in range(len(cols_with_v))]
                for i, c in enumerate(cols_with_v):
                    for r in range(size):
                        if v in candidates[r][c]:
                            rows_with_v_per_col[i].add(r)
                # Check if there are a pair of cols with the same rows (there may be more than 2 cols)
                for i in range(len(cols_with_v)):
                    for j in range(i + 1, len(cols_with_v)):
                        if rows_with_v_per_col[i] == rows_with_v_per_col[j]:
                            # Found an X-wing, remove candidate from the 2 rows
                            for r in rows_with_v_per_col[i]:
                                for cc in range(size):
                                    if cc not in (cols_with_v[i], cols_with_v[j]) and v in candidates[r][cc]:
                                        candidates[r][cc].discard(v)
                                        progress = True

            _update_grid()

            return progress

        while _try_solve_logical():
            continue

        return working_grid, candidates

    def _solve(
        self,
        grid: list[list[int]],
        constraints: dict[tuple[tuple[int, int], tuple[int, int]], str],
    ) -> list[list[int]] | None:
        """
        Backtracking Futoshiki solver using bitmasks and constraint propagation.
        Return solved grid, or None if unsolvable.
        """
        size = len(grid)
        n2 = size * size
        all_mask = (1 << size) - 1
        last_bit = 1 << (size - 1)
        peers, rows, cols, cell_rc = _get_board_tables(size)
        popcount = _POPCOUNT
        bit_to_val = _BIT_TO_VAL
        less_adj, greater_adj, edges = _compile_constraints(size, constraints)

        cands = [all_mask] * n2
        queue: list[int] = []
        dirty_rows = 0
        dirty_cols = 0
        for r in range(size):
            row = grid[r]
            rb = r * size
            for c in range(size):
                i = rb + c
                val = row[c]
                if val != 0:
                    cands[i] = 1 << (val - 1)
                    queue.append(i)
                else:
                    dirty_rows |= 1 << r
                    dirty_cols |= 1 << c

        for u in range(n2):
            m = cands[u]
            if less_adj[u]:
                m &= all_mask ^ last_bit
            if greater_adj[u]:
                m &= all_mask ^ 1
            if m == 0:
                return None
            cands[u] = m
            if (m & (m - 1)) == 0 and grid[u // size][u % size] == 0:
                queue.append(u)

        res = _propagate(
            cands, queue, dirty_rows, dirty_cols, peers, rows, cols, cell_rc, less_adj, greater_adj, edges, all_mask
        )
        if res is None:
            return None
        dirty_rows, dirty_cols = res

        def backtrack(st: list[int], dr: int, dc: int) -> list[list[int]] | None:
            best_idx = -1
            best_cnt = size + 1
            for i in range(n2):
                m = st[i]
                if m & (m - 1):
                    cnt = popcount[m]
                    if cnt < best_cnt:
                        best_cnt = cnt
                        best_idx = i
                        if cnt == 2:
                            break
            if best_idx == -1:
                return [[bit_to_val[st[r * size + c]] for c in range(size)] for r in range(size)]

            br, bc = cell_rc[best_idx]
            b_rbit = 1 << br
            b_cbit = 1 << bc
            rem = st[best_idx]
            while rem:
                bit = rem & -rem
                rem ^= bit
                nxt = st[:]
                nxt[best_idx] = bit
                r2 = _propagate(
                    nxt,
                    [best_idx],
                    dr | b_rbit,
                    dc | b_cbit,
                    peers,
                    rows,
                    cols,
                    cell_rc,
                    less_adj,
                    greater_adj,
                    edges,
                    all_mask,
                )
                if r2 is not None:
                    sol = backtrack(nxt, r2[0], r2[1])
                    if sol is not None:
                        return sol
            return None

        return backtrack(cands, dirty_rows, dirty_cols)

    def _is_valid(
        self,
        grid: list[list[int]],
        row: int,
        col: int,
        val: int,
        constraints: dict[tuple[tuple[int, int], tuple[int, int]], str],
    ) -> bool:
        """Check row, col, and inequality constraints for placing val in grid[row][col]."""
        size = len(grid)

        if val in grid[row]:
            return False
        for r in range(size):
            if grid[r][col] == val:
                return False

        original_val = grid[row][col]
        grid[row][col] = val
        for ((r1, c1), (r2, c2)), rel in constraints.items():
            v1 = grid[r1][c1]
            v2 = grid[r2][c2]
            if v1 == 0 or v2 == 0:
                continue
            if rel == "<":
                if not (v1 < v2):
                    grid[row][col] = original_val
                    return False
            elif rel == ">":
                if not (v1 > v2):
                    grid[row][col] = original_val
                    return False

        grid[row][col] = original_val
        return True

    def _generate_random_solution(self, size: int, rng: Random) -> list[list[int]]:
        """
        Generates a random valid completed Futoshiki solution with numbers 1..size.
        Ensures each row and column has unique numbers.
        """
        grid = [[0] * size for _ in range(size)]
        col_masks = [0] * size
        all_mask = (1 << size) - 1

        for r in range(size):
            nums = list(range(1, size + 1))
            rng.shuffle(nums)
            if r == 0:
                row = nums
                for c, val in enumerate(row):
                    col_masks[c] = 1 << (val - 1)
                grid[0] = row
                continue

            row = [0] * size

            def place_row(col: int, avail_mask: int) -> bool:
                if col == size:
                    return True
                cm = col_masks[col]
                for val in nums:
                    bit = 1 << (val - 1)
                    if (avail_mask & bit) and not (cm & bit):
                        row[col] = val
                        col_masks[col] = cm | bit
                        if place_row(col + 1, avail_mask ^ bit):
                            return True
                        col_masks[col] = cm
                return False

            if not place_row(0, all_mask):
                raise ValueError("Could not generate a random solution.")
            grid[r] = row

        return grid

    def _generate_random_constraints(
        self, solution: list[list[int]], difficulty: int, rng: Random
    ) -> dict[tuple[tuple[int, int], tuple[int, int]], str]:
        """
        Randomly add inequality constraints that match the solution.
        We only add constraints for adjacent cells (horizontal or vertical).
        Probability of adding a constraint can scale with difficulty.
        """
        size = len(solution)
        constraints = {}
        # For each pair of adjacent cells, we might add a constraint
        # P(adding a constraint) increases with difficulty on an arbitrary scale
        base_prob = 0.03 + 0.07 * difficulty
        for r in range(size):
            for c in range(size):
                # Horizontal neighbor
                if c < size - 1:
                    if rng.random() < base_prob:
                        if solution[r][c] < solution[r][c + 1]:
                            constraints[((r, c), (r, c + 1))] = "<"
                        else:
                            constraints[((r, c), (r, c + 1))] = ">"
                # Vertical neighbor
                if r < size - 1:
                    if rng.random() < base_prob:
                        if solution[r][c] < solution[r + 1][c]:
                            constraints[((r, c), (r + 1, c))] = "<"
                        else:
                            constraints[((r, c), (r + 1, c))] = ">"
        return constraints

    def _has_alternative_solution(
        self,
        grid: list[list[int]],
        size: int,
        row_used: list[int],
        col_used: list[int],
        less_adj: list[list[int]],
        greater_adj: list[list[int]],
        edges: list[tuple[int, int]],
        idx: int,
        saved_bit: int,
    ) -> bool:
        """
        Return True iff `grid` (a subset of a valid solution with cell `idx` blanked
        and its original value `saved_bit` forbidden at `idx`) admits any solution.
        """
        n2 = size * size
        all_mask = (1 << size) - 1
        last_bit = 1 << (size - 1)
        peers, rows, cols, cell_rc = _get_board_tables(size)
        popcount = _POPCOUNT

        idx_r, idx_c = cell_rc[idx]
        cands = [0] * n2
        q: list[int] = []
        dirty_rows = 0
        dirty_cols = 0
        for r in range(size):
            ru = row_used[r] ^ saved_bit if r == idx_r else row_used[r]
            rb = r * size
            row = grid[r]
            for c in range(size):
                i = rb + c
                val = row[c]
                if val != 0:
                    cands[i] = 1 << (val - 1)
                    q.append(i)
                else:
                    cu = col_used[c] ^ saved_bit if c == idx_c else col_used[c]
                    m = all_mask & ~(ru | cu)
                    if i == idx:
                        m &= ~saved_bit
                    if less_adj[i]:
                        m &= all_mask ^ last_bit
                    if greater_adj[i]:
                        m &= all_mask ^ 1
                    if m == 0:
                        return False
                    cands[i] = m
                    if (m & (m - 1)) == 0:
                        q.append(i)
                    else:
                        dirty_rows |= 1 << r
                        dirty_cols |= 1 << c

        res = _propagate(
            cands, q, dirty_rows, dirty_cols, peers, rows, cols, cell_rc, less_adj, greater_adj, edges, all_mask
        )
        if res is None:
            return False
        dirty_rows, dirty_cols = res

        def dfs(st: list[int], dr: int, dc: int) -> bool:
            best_idx = -1
            best_cnt = size + 1
            for i in range(n2):
                m = st[i]
                if m & (m - 1):
                    cnt = popcount[m]
                    if cnt < best_cnt:
                        best_cnt = cnt
                        best_idx = i
                        if cnt == 2:
                            break
            if best_idx == -1:
                return True
            br, bc = cell_rc[best_idx]
            b_rbit = 1 << br
            b_cbit = 1 << bc
            rem = st[best_idx]
            while rem:
                bit = rem & -rem
                rem ^= bit
                nxt = st[:]
                nxt[best_idx] = bit
                r2 = _propagate(
                    nxt,
                    [best_idx],
                    dr | b_rbit,
                    dc | b_cbit,
                    peers,
                    rows,
                    cols,
                    cell_rc,
                    less_adj,
                    greater_adj,
                    edges,
                    all_mask,
                )
                if r2 is not None and dfs(nxt, r2[0], r2[1]):
                    return True
            return False

        return dfs(cands, dirty_rows, dirty_cols)

    def count_solutions(self, grid, constraints, limit=2) -> int:
        if limit <= 0:
            return 0
        size = len(grid)
        n2 = size * size
        all_mask = (1 << size) - 1
        last_bit = 1 << (size - 1)
        peers, rows, cols, cell_rc = _get_board_tables(size)
        popcount = _POPCOUNT
        less_adj, greater_adj, edges = _compile_constraints(size, constraints)

        cands = [all_mask] * n2
        queue: list[int] = []
        dirty_rows = 0
        dirty_cols = 0
        for r in range(size):
            row = grid[r]
            rb = r * size
            for c in range(size):
                i = rb + c
                val = row[c]
                if val != 0:
                    cands[i] = 1 << (val - 1)
                    queue.append(i)
                else:
                    dirty_rows |= 1 << r
                    dirty_cols |= 1 << c

        for u in range(n2):
            m = cands[u]
            if less_adj[u]:
                m &= all_mask ^ last_bit
            if greater_adj[u]:
                m &= all_mask ^ 1
            if m == 0:
                return 0
            cands[u] = m
            if (m & (m - 1)) == 0 and grid[u // size][u % size] == 0:
                queue.append(u)

        res = _propagate(
            cands, queue, dirty_rows, dirty_cols, peers, rows, cols, cell_rc, less_adj, greater_adj, edges, all_mask
        )
        if res is None:
            return 0
        dirty_rows, dirty_cols = res

        count = 0

        def backtrack(st: list[int], dr: int, dc: int) -> None:
            nonlocal count
            if count >= limit:
                return
            best_idx = -1
            best_cnt = size + 1
            for i in range(n2):
                m = st[i]
                if m & (m - 1):
                    cnt = popcount[m]
                    if cnt < best_cnt:
                        best_cnt = cnt
                        best_idx = i
                        if cnt == 2:
                            break
            if best_idx == -1:
                count += 1
                return
            br, bc = cell_rc[best_idx]
            b_rbit = 1 << br
            b_cbit = 1 << bc
            rem = st[best_idx]
            while rem:
                bit = rem & -rem
                rem ^= bit
                nxt = st[:]
                nxt[best_idx] = bit
                r2 = _propagate(
                    nxt,
                    [best_idx],
                    dr | b_rbit,
                    dc | b_cbit,
                    peers,
                    rows,
                    cols,
                    cell_rc,
                    less_adj,
                    greater_adj,
                    edges,
                    all_mask,
                )
                if r2 is not None:
                    backtrack(nxt, r2[0], r2[1])
                    if count >= limit:
                        return

        backtrack(cands, dirty_rows, dirty_cols)
        return count

    def _remove_clues(
        self,
        grid: list[list[int]],
        constraints: dict[tuple[tuple[int, int], tuple[int, int]], str],
        rng: Random,
    ) -> list[list[int]]:
        """
        Remove clues from a full solution to try to maintain a unique-solution puzzle.
        We remove in random order until we reach our target, or can't without losing uniqueness.
        """
        size = len(grid)
        n2 = size * size
        all_mask = (1 << size) - 1
        fill_fraction = 0.1
        target_filled = int(fill_fraction * n2)

        less_adj: list[list[int]] = [[] for _ in range(n2)]
        greater_adj: list[list[int]] = [[] for _ in range(n2)]
        edges: list[tuple[int, int]] = []
        for ((r1, c1), (r2, c2)), rel in constraints.items():
            u = r1 * size + c1
            v = r2 * size + c2
            if rel == "<":
                less_adj[u].append(v)
                greater_adj[v].append(u)
                edges.append((u, v))
            elif rel == ">":
                less_adj[v].append(u)
                greater_adj[u].append(v)
                edges.append((v, u))

        row_used = [0] * size
        col_used = [0] * size
        for r in range(size):
            row = grid[r]
            for c in range(size):
                bit = 1 << (row[c] - 1)
                row_used[r] |= bit
                col_used[c] |= bit

        coords = [(r, c) for r in range(size) for c in range(size)]
        rng.shuffle(coords)
        filled = n2
        min_mask = _MIN_MASK
        max_mask = _MAX_MASK

        def _try_remove() -> None:
            nonlocal filled
            for r, c in coords:
                if filled <= target_filled:
                    break  # Removal target hit

                saved = grid[r][c]
                if saved == 0:
                    continue
                idx = r * size + c
                saved_bit = 1 << (saved - 1)
                grid[r][c] = 0

                # O(1) direct-constraint check: if no other digit is consistent with filled peers/inequalities,
                # the removed clue is uniquely forced without running the solver.
                direct = all_mask & ~(row_used[r] | col_used[c])
                if direct != saved_bit:
                    for v in less_adj[idx]:
                        vv = grid[v // size][v % size]
                        if vv:
                            direct &= max_mask[vv - 1]
                    for u in greater_adj[idx]:
                        uu = grid[u // size][u % size]
                        if uu:
                            direct &= min_mask[uu + 1]

                if direct == saved_bit or not self._has_alternative_solution(
                    grid, size, row_used, col_used, less_adj, greater_adj, edges, idx, saved_bit
                ):
                    row_used[r] ^= saved_bit
                    col_used[c] ^= saved_bit
                    filled -= 1
                else:
                    grid[r][c] = saved

        _try_remove()

        # Second pass if we aren't close to target
        if filled > 2 * target_filled:
            rng.shuffle(coords)
            _try_remove()

        return grid

    def score_answer(self, answer: Optional[str], entry: dict[str, Any]) -> float:
        if not isinstance(answer, str):
            return 0.0

        oracle_answer = entry["answer"]
        metadata = entry["metadata"]
        solution: list[list[int]] = metadata["solution"]
        board_size: int = len(solution[0])

        # 1. match answer without trailing whitespaces
        answer_stripped = "\n".join(l.rstrip() for l in answer.split("\n"))
        oracle_answer_stripped = "\n".join(l.rstrip() for l in oracle_answer.split("\n"))

        if answer_stripped == oracle_answer_stripped:
            reward = 1.0
        else:
            # 2. accept answers with correct numeric sequence (ignoring non-numeric characters)
            row = 0
            num_matching = 0
            for ln in answer.split("\n"):
                if row >= len(solution):
                    break
                numbers = [int(c) for c in ln if c in "123456789"]
                if len(numbers) != len(solution[0]):
                    continue  # ignore lines without numbers
                for a, b in zip(solution[row], numbers):
                    if a == b:
                        num_matching += 1
                row += 1

            reward = num_matching / (board_size * board_size)
            reward *= 0.9  # penalty for not using standard format

        if len(answer) > len(oracle_answer):
            reward *= len(oracle_answer) / len(answer)  # penalty for additional length
        return reward


class FutoshikiCurriculum(BaseCurriculum):
    def __init__(self):
        super().__init__(FutoshikiCurriculum.__name__, FutoshikiConfig)

        self._define_attributes(
            RangeAttributeDefinition(
                name="board_size",
                levels=[4, 6, 7, 9],
                description="Board size",
                lower_field_name="min_board_size",
                upper_field_name="max_board_size",
            ),
            RangeAttributeDefinition(
                name="difficulty",
                levels=[0, 1, 2, 3],
                description="Difficulty",
                lower_field_name="min_difficulty",
                upper_field_name="max_difficulty",
            ),
        )


register_dataset(DATASET_NAME, FutoshikiDataset, FutoshikiConfig, FutoshikiCurriculum)

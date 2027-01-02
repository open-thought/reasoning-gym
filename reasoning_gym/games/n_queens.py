"""N Queens puzzle generator

A generalization of the 8-queens puzzle to any board size.
https://en.wikipedia.org/wiki/Eight_queens_puzzle
"""

import ast
from dataclasses import dataclass
from random import Random
from typing import Any, Optional

from ..coaching import BaseCurriculum, RangeAttributeDefinition, ScalarAttributeDefinition
from ..factory import ProceduralDataset, register_dataset

MIN_BOARD_SIZE = 4
MAX_BOARD_SIZE = 12

# Lookup table mapping a power-of-two bitmask (1 << c) to column index c.
_BIT_TO_COL = tuple((i & -i).bit_length() - 1 if i else -1 for i in range(1 << MAX_BOARD_SIZE))

QUESTION_TEMPLATE = """Your job is to complete an n x n chess board with n Queens in total, such that no two attack each other.

No two queens attack each other if they are not in the same row, column, or diagonal.

You can place a queen by replacing an underscore (_) with a Q.

Your output should be also a board in the same format as the input, with queens placed on the board by replacing underscores with the letter Q.

Given the below board of size {n} x {n} your job is to place {num_removed} queen(s) on the board such that no two queens attack each other.
{puzzle}
"""

DATASET_NAME = "n_queens"


def _get_all_solution_cols(n: int) -> tuple[tuple[int, ...], ...]:
    """Return all N-Queens solutions as column tuples in exact lexicographical order.

    Uses bitmask backtracking with penultimate-row inlining and horizontal mirror
    symmetry (for even n, horizontal reflection is a fixed-point-free involution
    between {c_0 < n/2} and {c_0 >= n/2}, and reversing the mirrored left half
    restores exact lexicographical order).
    """
    if n == 1:
        return ((0,),)

    full_mask = (1 << n) - 1
    last_row = n - 1
    penult_row = n - 2
    bit_to_col = _BIT_TO_COL
    cols = [0] * n
    left: list[tuple[int, ...]] = []
    append_sol = left.append
    _tuple = tuple

    def backtrack(row: int, cols_mask: int, diag1: int, diag2: int) -> None:
        if row == penult_row:
            avail = full_mask & ~(cols_mask | diag1 | diag2)
            while avail:
                bit = avail & -avail
                avail ^= bit
                cm = cols_mask | bit
                last_avail = full_mask & ~(cm | ((diag1 | bit) << 1) | ((diag2 | bit) >> 1))
                if last_avail:
                    cols[penult_row] = bit_to_col[bit]
                    cols[last_row] = bit_to_col[last_avail]
                    append_sol(_tuple(cols))
            return

        avail = full_mask & ~(cols_mask | diag1 | diag2)
        while avail:
            bit = avail & -avail
            avail ^= bit
            cols[row] = bit_to_col[bit]
            backtrack(row + 1, cols_mask | bit, (diag1 | bit) << 1, (diag2 | bit) >> 1)

    half = n // 2
    if (n & 1) == 0:
        init_avail = (1 << half) - 1
        while init_avail:
            bit = init_avail & -init_avail
            init_avail ^= bit
            cols[0] = bit_to_col[bit]
            backtrack(1, bit, bit << 1, bit >> 1)
        neg = n - 1
        right = [_tuple(map(neg.__sub__, sol)) for sol in reversed(left)]
        return _tuple(left + right)

    init_avail = (1 << half) - 1
    while init_avail:
        bit = init_avail & -init_avail
        init_avail ^= bit
        cols[0] = bit_to_col[bit]
        backtrack(1, bit, bit << 1, bit >> 1)

    mid_sols: list[tuple[int, ...]] = []
    append_mid = mid_sols.append

    def backtrack_mid(row: int, cols_mask: int, diag1: int, diag2: int) -> None:
        if row == penult_row:
            avail = full_mask & ~(cols_mask | diag1 | diag2)
            while avail:
                bit = avail & -avail
                avail ^= bit
                cm = cols_mask | bit
                last_avail = full_mask & ~(cm | ((diag1 | bit) << 1) | ((diag2 | bit) >> 1))
                if last_avail:
                    cols[penult_row] = bit_to_col[bit]
                    cols[last_row] = bit_to_col[last_avail]
                    append_mid(_tuple(cols))
            return
        avail = full_mask & ~(cols_mask | diag1 | diag2)
        while avail:
            bit = avail & -avail
            avail ^= bit
            cols[row] = bit_to_col[bit]
            backtrack_mid(row + 1, cols_mask | bit, (diag1 | bit) << 1, (diag2 | bit) >> 1)

    mid_bit = 1 << half
    cols[0] = half
    backtrack_mid(1, mid_bit, mid_bit << 1, mid_bit >> 1)

    neg = n - 1
    right = [_tuple(map(neg.__sub__, sol)) for sol in reversed(left)]
    mid_mirrored = []
    for sol in mid_sols:
        if sol[last_row] == half:
            mirrored = _tuple(map(neg.__sub__, sol))
            if mirrored != sol:
                mid_mirrored.append(mirrored)

    all_sols = left + mid_sols + mid_mirrored + right
    all_sols.sort()
    return _tuple(all_sols)


@dataclass
class NQueensConfig:
    """Configuration for N Queens puzzle generation"""

    n: int = 8  # Board size
    min_remove: int = 1  # Minimum number of queens to remove from solved board
    max_remove: int = 7  # Maximum number of queens to remove from solved board

    size: int = 500  # Virtual dataset size
    seed: Optional[int] = None

    def validate(self):
        """Validate configuration parameters"""
        assert MIN_BOARD_SIZE <= self.n <= MAX_BOARD_SIZE, f"n must be between {MIN_BOARD_SIZE} and {MAX_BOARD_SIZE}"
        assert 1 <= self.min_remove <= self.max_remove, "min_remove must be between 1 and max_remove"
        assert self.min_remove <= self.max_remove <= self.n, "max_remove must be between min_remove and n"


class NQueensDataset(ProceduralDataset):
    """Generates N Queens puzzles with configurable difficulty"""

    def __init__(self, config: NQueensConfig):
        super().__init__(config=config, seed=config.seed, size=config.size)
        n = config.n
        self._n = n
        self._solution_cols: tuple[tuple[int, ...], ...] = _get_all_solution_cols(n)
        self._row_templates: tuple[str, ...] = tuple(
            " ".join("Q" if j == c else "_" for j in range(n)) for c in range(n)
        )
        self._row_lists: tuple[list[str], ...] = tuple(["_"] * c + ["Q"] + ["_"] * (n - 1 - c) for c in range(n))
        buckets: list[list[list[tuple[int, ...]]]] = [[[] for _ in range(n)] for _ in range(n)]
        for sol in self._solution_cols:
            for r, c in enumerate(sol):
                buckets[r][c].append(sol)
        self._buckets: list[list[tuple[tuple[int, ...], ...]]] = [[tuple(b) for b in row] for row in buckets]

    def _get_all_solutions(self, n: int) -> list[list[list[str]]]:
        """Get all solutions for the N Queens puzzle"""
        sols = _get_all_solution_cols(n)
        row_lists = tuple(["_"] * c + ["Q"] + ["_"] * (n - 1 - c) for c in range(n))
        return [[row_lists[c][:] for c in sol] for sol in sols]

    def _create_puzzle(self, solved_board: list[list[str]], num_removed: int, rng: Random) -> list[list[str]]:
        """Create puzzle by removing queens from solved board"""
        puzzle = [row[:] for row in solved_board]
        queens = [(i, j) for i, row in enumerate(puzzle) for j, cell in enumerate(row) if cell == "Q"]
        rng.shuffle(queens)
        for i in range(num_removed):
            x, y = queens[i]
            puzzle[x][y] = "_"
        return puzzle

    def _board_to_string(self, board: list[list[str]]) -> str:
        """Convert board to string representation"""
        return "\n".join(map(" ".join, board))

    def _string_to_board(self, board_str: str) -> list[list[str]]:
        """Convert string representation to board"""
        return [list(row.split()) for row in board_str.strip().split("\n")]

    def _is_tractable_solution(self, puzzle: list[list[str]], solution: list[list[str]]) -> bool:
        """Check if a solution is achievable from the starting state of the puzzle"""
        for p_row, s_row in zip(puzzle, solution):
            for p_cell, s_cell in zip(p_row, s_row):
                if p_cell == "Q" and s_cell != "Q":
                    return False
        return True

    def _is_valid_solution_board(self, board: list[list[str]], puzzle: list[list[str]]) -> bool:
        """Check in O(n^2) whether `board` is a valid N-Queens completion of `puzzle`."""
        n = self._n
        if len(board) != n:
            return False
        cols = 0
        diag1 = 0
        diag2 = 0
        full_mask = (1 << n) - 1
        for b_row, p_row in zip(board, puzzle):
            if len(b_row) != n:
                return False
            q_col = -1
            for c, (cell, p_cell) in enumerate(zip(b_row, p_row)):
                if cell == "Q":
                    if q_col != -1:
                        return False
                    q_col = c
                elif cell != "_":
                    return False
                if p_cell == "Q" and cell != "Q":
                    return False
            if q_col == -1:
                return False
            bit = 1 << q_col
            if (cols | diag1 | diag2) & bit:
                return False
            cols |= bit
            diag1 = ((diag1 | bit) << 1) & full_mask
            diag2 = (diag2 | bit) >> 1
        return True

    def _is_valid_solution_str(self, board_str: str, puzzle: list[list[str]]) -> bool:
        """Check in O(n^2) whether formatted `board_str` is a valid N-Queens completion of `puzzle`."""
        n = self._n
        lines = board_str.split("\n")
        if len(lines) != n:
            return False
        cols = 0
        diag1 = 0
        diag2 = 0
        full_mask = (1 << n) - 1
        for line, p_row in zip(lines, puzzle):
            cells = line.split()
            if len(cells) != n:
                return False
            q_col = -1
            for c, (cell, p_cell) in enumerate(zip(cells, p_row)):
                if cell == "Q":
                    if q_col != -1:
                        return False
                    q_col = c
                elif cell != "_":
                    return False
                if p_cell == "Q" and cell != "Q":
                    return False
            if q_col == -1:
                return False
            bit = 1 << q_col
            if (cols | diag1 | diag2) & bit:
                return False
            cols |= bit
            diag1 = ((diag1 | bit) << 1) & full_mask
            diag2 = (diag2 | bit) >> 1
        return True

    def __getitem__(self, idx: int) -> dict:
        """Generate a single N Queens puzzle"""
        rng = Random(self.seed + idx)
        n = self._n

        # Randomly select a valid solution (same RNG draw as rng.choice(self._solutions))
        solved_cols = rng.choice(self._solution_cols)

        # Create puzzle by removing queens (same RNG draws as _create_puzzle)
        num_removed = rng.randint(self.config.min_remove, self.config.max_remove)
        queens = [(r, c) for r, c in enumerate(solved_cols)]
        rng.shuffle(queens)

        row_lists = self._row_lists
        puzzle = [row_lists[c][:] for c in solved_cols]
        for r, _ in queens[:num_removed]:
            puzzle[r] = ["_"] * n

        puzzle_str = "\n".join(map(" ".join, puzzle))

        # Filter solutions consistent with the remaining queens using row/col buckets.
        # Because self._solution_cols and every bucket are in strict lexicographical
        # order, valid_solutions_str is already sorted and deduplicated.
        fixed = queens[num_removed:]
        if not fixed:
            valid_cols: Any = self._solution_cols
        elif len(fixed) == 1:
            valid_cols = self._buckets[fixed[0][0]][fixed[0][1]]
        else:
            buckets = self._buckets
            best_r, best_c = fixed[0]
            best_len = len(buckets[best_r][best_c])
            for r, c in fixed[1:]:
                bl = len(buckets[r][c])
                if bl < best_len:
                    best_len = bl
                    best_r, best_c = r, c
                    if best_len <= 1:
                        break
            if best_len == 0:
                valid_cols = ()
            else:
                bucket = buckets[best_r][best_c]
                rest = [(r, c) for r, c in fixed if r != best_r]
                r0, c0 = rest[0]
                if len(rest) == 1:
                    valid_cols = [sol for sol in bucket if sol[r0] == c0]
                else:
                    valid_cols = [sol for sol in bucket if sol[r0] == c0 and all(sol[r] == c for r, c in rest[1:])]

        row_templates = self._row_templates
        valid_solutions_str = ["\n".join(map(row_templates.__getitem__, sol)) for sol in valid_cols]
        valid_solutions = [[row_lists[c][:] for c in sol] for sol in valid_cols]

        return {
            "question": QUESTION_TEMPLATE.format(puzzle=puzzle_str, n=n, num_removed=num_removed),
            "answer": rng.choice(valid_solutions_str),  # choose arbitrary answer (e.g. for SFT)
            "metadata": {
                "source_dataset": DATASET_NAME,
                "source_index": idx,
                "puzzle": puzzle,
                "solutions": valid_solutions,
                "num_removed": num_removed,
                "valid_answers": valid_solutions_str,
                "difficulty": {
                    "n": self.config.n,
                    "num_removed": (self.config.min_remove, self.config.max_remove),
                },
            },
        }

    def score_answer(self, answer: Optional[str], entry: dict[str, Any]) -> float:
        if isinstance(answer, str):
            metadata = entry["metadata"]
            valid_solutions = metadata["valid_answers"]
            puzzle = metadata.get("puzzle")
            use_fast_check = (
                puzzle is not None
                and metadata.get("source_dataset") == DATASET_NAME
                and isinstance(valid_solutions, list)
                and len(valid_solutions) > 32
            )

            if answer == entry.get("answer") and use_fast_check:
                return 1.0

            if use_fast_check:
                if self._is_valid_solution_str(answer, puzzle):
                    return 1.0
            elif answer in valid_solutions:
                return 1.0

            try:
                parsed = ast.literal_eval(answer)
                if use_fast_check:
                    if isinstance(parsed, list) and self._is_valid_solution_board(parsed, puzzle):
                        return 0.5
                formatted = self._board_to_string(parsed)
                if formatted in valid_solutions:
                    return 0.5
            except Exception:
                pass
        return 0.0


class NQueensCurriculum(BaseCurriculum):
    def __init__(self):
        super().__init__(NQueensCurriculum.__name__, NQueensConfig)

        self._define_attributes(
            ScalarAttributeDefinition(
                name="n",
                field_name="n",
                levels=[4, 6, 8, 10, 12],
                description="Board size",
            ),
            RangeAttributeDefinition(
                name="num_removed",
                levels=[2, 4, 6, 8, 10],
                description="Number of queens to remove",
                lower_field_name="min_remove",
                upper_field_name="max_remove",
                ensure_interval=True,
            ),
        )


register_dataset(DATASET_NAME, NQueensDataset, NQueensConfig, NQueensCurriculum)

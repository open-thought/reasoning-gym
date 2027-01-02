"""Sudoku puzzle generator"""

from dataclasses import dataclass
from random import Random
from typing import Any, Optional

from ..coaching import BaseCurriculum, RangeAttributeDefinition
from ..factory import ProceduralDataset, register_dataset

DATASET_NAME = "sudoku"

# Bit i (1 << d for d in 1..9) represents digit d in a 9x9 Sudoku cell.
_ALL_DIGITS_MASK = 0x3FE
_ROW_OF = tuple(i // 9 for i in range(81))
_COL_OF = tuple(i % 9 for i in range(81))
_BOX_OF = tuple((i // 27) * 3 + (i % 9) // 3 for i in range(81))
_PEERS = tuple(
    tuple(
        p
        for p in range(81)
        if p != i and (_ROW_OF[p] == _ROW_OF[i] or _COL_OF[p] == _COL_OF[i] or _BOX_OF[p] == _BOX_OF[i])
    )
    for i in range(81)
)
_UNITS = (
    tuple(tuple(r * 9 + c for c in range(9)) for r in range(9))
    + tuple(tuple(r * 9 + c for r in range(9)) for c in range(9))
    + tuple(
        tuple((br * 3 + r) * 9 + (bc * 3 + c) for r in range(3) for c in range(3)) for br in range(3) for bc in range(3)
    )
)
_CELL_DIRTY_MASK = tuple((1 << _ROW_OF[i]) | (1 << (9 + _COL_OF[i])) | (1 << (18 + _BOX_OF[i])) for i in range(81))
_POPCOUNT = tuple(i.bit_count() for i in range(1024))
_CELL_STR = ("_", "1", "2", "3", "4", "5", "6", "7", "8", "9")


@dataclass
class SudokuConfig:
    """
    Configuration for sudoku puzzle generation
    Puzzle generation can be a bit slower for puzzles with a high (~60+) number of empty cells
    """

    min_empty: int = 30  # Minimum number of empty cells
    max_empty: int = 50  # Maximum number of empty cells
    seed: Optional[int] = None
    size: int = 500  # Virtual dataset size

    def validate(self):
        """Validate configuration parameters"""
        # 81 - 64 = 17, the minimum number of clues required for 9x9 Sudoku to have a unique solution
        assert 0 <= self.min_empty <= 64, "min_empty must be between 0 and 64"
        assert self.min_empty <= self.max_empty <= 64, "max_empty must be between min_empty and 64"


class SudokuDataset(ProceduralDataset):
    """Generates sudoku puzzles with configurable difficulty"""

    def __init__(self, config: SudokuConfig):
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

    def _is_valid(self, board: list[list[int]], row: int, col: int, num: int) -> bool:
        """Check if number can be placed at position"""
        if num in board[row]:
            return False

        for i in range(9):
            if board[i][col] == num:
                return False

        box_row, box_col = 3 * (row // 3), 3 * (col // 3)
        for i in range(box_row, box_row + 3):
            for j in range(box_col, box_col + 3):
                if board[i][j] == num:
                    return False
        return True

    def _solve(self, board: list[list[int]]) -> bool:
        """Solve sudoku in-place using bitmask MRV backtracking."""
        all_mask = _ALL_DIGITS_MASK
        row_of = _ROW_OF
        col_of = _COL_OF
        box_of = _BOX_OF
        popcount = _POPCOUNT

        row_mask = [0] * 9
        col_mask = [0] * 9
        box_mask = [0] * 9
        empties: list[int] = []

        for r in range(9):
            row = board[r]
            rn = r * 9
            for c in range(9):
                v = row[c]
                idx = rn + c
                if v:
                    bit = 1 << v
                    b = box_of[idx]
                    if (row_mask[r] | col_mask[c] | box_mask[b]) & bit:
                        return False
                    row_mask[r] |= bit
                    col_mask[c] |= bit
                    box_mask[b] |= bit
                else:
                    empties.append(idx)

        num_empty = len(empties)
        if num_empty == 0:
            return True

        def dfs(rem: int) -> bool:
            if rem == 0:
                return True
            best_pos = 0
            best_avail = 0
            best_cnt = 10
            for i in range(rem):
                idx = empties[i]
                avail = all_mask & ~(row_mask[row_of[idx]] | col_mask[col_of[idx]] | box_mask[box_of[idx]])
                if avail == 0:
                    return False
                if not (avail & (avail - 1)):
                    best_pos = i
                    best_avail = avail
                    break
                cnt = popcount[avail]
                if cnt < best_cnt:
                    best_cnt = cnt
                    best_pos = i
                    best_avail = avail

            idx = empties[best_pos]
            last = empties[rem - 1]
            empties[best_pos] = last
            empties[rem - 1] = idx
            r = row_of[idx]
            c = col_of[idx]
            b = box_of[idx]

            avail = best_avail
            while avail:
                bit = avail & -avail
                avail ^= bit
                row_mask[r] |= bit
                col_mask[c] |= bit
                box_mask[b] |= bit
                if dfs(rem - 1):
                    board[r][c] = bit.bit_length() - 1
                    empties[rem - 1] = last
                    empties[best_pos] = idx
                    return True
                row_mask[r] ^= bit
                col_mask[c] ^= bit
                box_mask[b] ^= bit

            empties[rem - 1] = last
            empties[best_pos] = idx
            return False

        return dfs(num_empty)

    def _find_empty(self, board: list[list[int]]) -> Optional[tuple[int, int]]:
        """Find an empty cell"""
        for i in range(9):
            for j in range(9):
                if board[i][j] == 0:
                    return (i, j)
        return None

    def _generate_solved_board(self, rng: Random) -> list[list[int]]:
        """Generate a complete solved sudoku board"""
        board = [[0] * 9 for _ in range(9)]

        # Fill diagonal boxes first (they are independent)
        for i in range(0, 9, 3):
            nums = list(range(1, 10))
            rng.shuffle(nums)
            pos = 0
            for r in range(i, i + 3):
                for c in range(i, i + 3):
                    board[r][c] = nums[pos]
                    pos += 1

        # Solve the rest
        self._solve(board)
        return board

    @staticmethod
    def _propagate(
        cand: list[int],
        row_mask: list[int],
        col_mask: list[int],
        box_mask: list[int],
        singles: list[int],
        dirty_units: int,
    ) -> bool:
        """Propagate naked singles and unit-queued hidden singles in-place."""
        row_of = _ROW_OF
        col_of = _COL_OF
        box_of = _BOX_OF
        peers = _PEERS
        units = _UNITS
        cell_dirty = _CELL_DIRTY_MASK

        while singles or dirty_units:
            while singles:
                idx = singles.pop()
                m = cand[idx]
                if m == 0 or (m & (m - 1)):
                    continue
                r = row_of[idx]
                c = col_of[idx]
                b = box_of[idx]
                if (row_mask[r] | col_mask[c] | box_mask[b]) & m:
                    return False
                cand[idx] = 0
                row_mask[r] |= m
                col_mask[c] |= m
                box_mask[b] |= m
                dirty_units |= cell_dirty[idx]
                for p in peers[idx]:
                    pm = cand[p]
                    if pm & m:
                        pm ^= m
                        cand[p] = pm
                        if pm == 0:
                            return False
                        if not (pm & (pm - 1)):
                            singles.append(p)

            if not dirty_units:
                break

            du = dirty_units
            dirty_units = 0
            reductions: list[tuple[int, int]] = []
            while du:
                ub = du & -du
                du ^= ub
                unit = units[ub.bit_length() - 1]
                once = 0
                twice = 0
                empty_cnt = 0
                for u in unit:
                    m = cand[u]
                    if m:
                        empty_cnt += 1
                        twice |= once & m
                        once |= m
                if empty_cnt > 1:
                    unique = once & ~twice
                    if unique:
                        for u in unit:
                            hit = cand[u] & unique
                            if hit:
                                if hit & (hit - 1):
                                    return False
                                if cand[u] != hit:
                                    reductions.append((u, hit))
            if reductions:
                progressed = False
                for u, hit in reductions:
                    cur = cand[u]
                    if not (cur & hit):
                        return False
                    if cur != hit:
                        cand[u] = hit
                        singles.append(u)
                        dirty_units |= cell_dirty[u]
                        progressed = True
                if not progressed:
                    break

        return True

    def _count_solutions(self, board: list[list[int]], limit: int = 2) -> int:
        """Count the number of solutions for a given board (up to limit)."""
        if limit <= 0:
            return 0

        all_mask = _ALL_DIGITS_MASK
        row_of = _ROW_OF
        col_of = _COL_OF
        box_of = _BOX_OF
        cell_dirty = _CELL_DIRTY_MASK
        popcount = _POPCOUNT

        row_mask = [0] * 9
        col_mask = [0] * 9
        box_mask = [0] * 9
        cand = [0] * 81
        empties: list[int] = []

        for r in range(9):
            row = board[r]
            rn = r * 9
            for c in range(9):
                v = row[c]
                idx = rn + c
                if v:
                    bit = 1 << v
                    b = box_of[idx]
                    if (row_mask[r] | col_mask[c] | box_mask[b]) & bit:
                        return 0
                    row_mask[r] |= bit
                    col_mask[c] |= bit
                    box_mask[b] |= bit
                else:
                    empties.append(idx)

        init_singles: list[int] = []
        init_dirty = 0
        for idx in empties:
            m = all_mask & ~(row_mask[row_of[idx]] | col_mask[col_of[idx]] | box_mask[box_of[idx]])
            if m == 0:
                return 0
            cand[idx] = m
            if not (m & (m - 1)):
                init_singles.append(idx)
                init_dirty |= cell_dirty[idx]

        def search(
            c_state: list[int],
            r_state: list[int],
            c_mask: list[int],
            b_mask: list[int],
            rem_empties: list[int],
            singles: list[int],
            dirty: int,
            remaining: int,
        ) -> int:
            if not self._propagate(c_state, r_state, c_mask, b_mask, singles, dirty):
                return 0

            next_empties = [idx for idx in rem_empties if c_state[idx]]
            if not next_empties:
                return 1

            best_idx = next_empties[0]
            best_m = c_state[best_idx]
            best_cnt = popcount[best_m]
            for idx in next_empties[1:]:
                m = c_state[idx]
                cnt = popcount[m]
                if cnt < best_cnt:
                    best_cnt = cnt
                    best_idx = idx
                    best_m = m
                    if cnt == 2:
                        break

            total = 0
            avail = best_m
            while avail:
                bit = avail & -avail
                avail ^= bit
                nc = c_state[:]
                nr = r_state[:]
                nl = c_mask[:]
                nb = b_mask[:]
                nc[best_idx] = bit
                total += search(nc, nr, nl, nb, next_empties, [best_idx], cell_dirty[best_idx], remaining - total)
                if total >= remaining:
                    return remaining
            return total

        return search(cand, row_mask, col_mask, box_mask, empties, init_singles, init_dirty, limit)

    def _has_alternative_solution(
        self,
        solved_bits: list[int],
        row_mask: list[int],
        col_mask: list[int],
        box_mask: list[int],
        empties: list[int],
    ) -> bool:
        """Return True iff the puzzle (known to admit solved_bits) has at least one other valid solution."""
        all_mask = _ALL_DIGITS_MASK
        row_of = _ROW_OF
        col_of = _COL_OF
        box_of = _BOX_OF
        cell_dirty = _CELL_DIRTY_MASK
        popcount = _POPCOUNT

        cand = [0] * 81
        init_singles: list[int] = []
        init_dirty = 0
        for idx in empties:
            m = all_mask & ~(row_mask[row_of[idx]] | col_mask[col_of[idx]] | box_mask[box_of[idx]])
            if m == 0:
                return False
            cand[idx] = m
            if not (m & (m - 1)):
                init_singles.append(idx)
                init_dirty |= cell_dirty[idx]

        def search(
            c_state: list[int],
            r_state: list[int],
            c_mask: list[int],
            b_mask: list[int],
            rem_empties: list[int],
            singles: list[int],
            dirty: int,
            differs: bool,
        ) -> bool:
            if not self._propagate(c_state, r_state, c_mask, b_mask, singles, dirty):
                return False

            next_empties: list[int] = []
            any_can_differ = False
            for idx in rem_empties:
                m = c_state[idx]
                if m:
                    next_empties.append(idx)
                    if m != solved_bits[idx]:
                        any_can_differ = True

            if not next_empties:
                return differs

            if not any_can_differ and not differs:
                return False

            best_idx = next_empties[0]
            best_m = c_state[best_idx]
            best_cnt = popcount[best_m]
            for idx in next_empties[1:]:
                m = c_state[idx]
                cnt = popcount[m]
                if cnt < best_cnt:
                    best_cnt = cnt
                    best_idx = idx
                    best_m = m
                    if cnt == 2:
                        break

            if not differs:
                s_bit = solved_bits[best_idx]
                alt = best_m ^ s_bit
                while alt:
                    bit = alt & -alt
                    alt ^= bit
                    nc = c_state[:]
                    nr = r_state[:]
                    nl = c_mask[:]
                    nb = b_mask[:]
                    nc[best_idx] = bit
                    if search(nc, nr, nl, nb, next_empties, [best_idx], cell_dirty[best_idx], True):
                        return True
                nc = c_state[:]
                nr = r_state[:]
                nl = c_mask[:]
                nb = b_mask[:]
                nc[best_idx] = s_bit
                return search(nc, nr, nl, nb, next_empties, [best_idx], cell_dirty[best_idx], False)

            avail = best_m
            while avail:
                bit = avail & -avail
                avail ^= bit
                nc = c_state[:]
                nr = r_state[:]
                nl = c_mask[:]
                nb = b_mask[:]
                nc[best_idx] = bit
                if search(nc, nr, nl, nb, next_empties, [best_idx], cell_dirty[best_idx], True):
                    return True
            return False

        return search(cand, row_mask[:], col_mask[:], box_mask[:], empties, init_singles, init_dirty, False)

    def _create_puzzle(self, solved_board: list[list[int]], num_empty: int, rng: Random) -> list[list[int]]:
        """Create puzzle by removing numbers from solved board"""
        puzzle = [row[:] for row in solved_board]
        solved_bits = [1 << v for row in solved_board for v in row]
        row_of = _ROW_OF
        col_of = _COL_OF
        box_of = _BOX_OF
        all_mask = _ALL_DIGITS_MASK

        row_mask = [0] * 9
        col_mask = [0] * 9
        box_mask = [0] * 9
        empties: list[int] = []
        for idx, bit in enumerate(solved_bits):
            row_mask[row_of[idx]] |= bit
            col_mask[col_of[idx]] |= bit
            box_mask[box_of[idx]] |= bit

        cells = list(range(81))
        rng.shuffle(cells)
        num_removed = 0

        for idx in cells:
            i, j = divmod(idx, 9)
            saved = puzzle[i][j]
            bit = solved_bits[idx]
            r = row_of[idx]
            c = col_of[idx]
            b = box_of[idx]
            puzzle[i][j] = 0
            row_mask[r] ^= bit
            col_mask[c] ^= bit
            box_mask[b] ^= bit
            empties.append(idx)

            # If the removed cell only has its original digit as a legal candidate,
            # uniqueness is preserved immediately without searching.
            avail = all_mask & ~(row_mask[r] | col_mask[c] | box_mask[b])
            if avail != bit and self._has_alternative_solution(solved_bits, row_mask, col_mask, box_mask, empties):
                row_mask[r] |= bit
                col_mask[c] |= bit
                box_mask[b] |= bit
                empties.pop()
                puzzle[i][j] = saved
            else:
                num_removed += 1
                if num_removed == num_empty:
                    break

        return puzzle

    def _board_to_string(self, board: list[list[int]]) -> str:
        """Convert board to string representation"""
        cell_str = _CELL_STR
        return "\n".join(" ".join(map(cell_str.__getitem__, row)) for row in board)

    def __getitem__(self, idx: int) -> dict:
        """Generate a single sudoku puzzle"""
        rng = Random(self.seed + idx)

        # Generate solved board
        solved_board = self._generate_solved_board(rng)

        # Create puzzle by removing numbers
        num_empty = rng.randint(self.config.min_empty, self.config.max_empty)
        puzzle = self._create_puzzle(solved_board, num_empty, rng)

        # Format as strings
        puzzle_str = self._board_to_string(puzzle)
        solution_str = self._board_to_string(solved_board)

        question = (
            f"Solve this Sudoku puzzle:\n{puzzle_str}\n"
            "Respond with only your answer, formatted as the puzzle, a 9x9 grid with numbers separated by spaces, and rows separated by newlines."
        )

        return {
            "question": question,
            "answer": solution_str,
            "metadata": {
                "source_dataset": DATASET_NAME,
                "source_index": idx,
                "puzzle": puzzle,
                "solution": solved_board,
                "num_empty": num_empty,
                "difficulty": {
                    "empty": (self.config.min_empty, self.config.max_empty),
                },
            },
        }

    def score_answer(self, answer: Optional[str], entry: dict[str, Any]) -> float:
        if not isinstance(answer, str) or len(answer) == 0:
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
                if len(numbers) != board_size:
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


class SudokuCurriculum(BaseCurriculum):
    def __init__(self):
        super().__init__(SudokuCurriculum.__name__, SudokuConfig)

        # Define attributes
        self._define_attributes(
            RangeAttributeDefinition(
                name="empty",
                levels=[20, 30, 40, 50, 60],
                description="Number of empty cells in the puzzle",
                lower_field_name="min_empty",
                upper_field_name="max_empty",
                ensure_interval=True,
            )
        )


register_dataset(DATASET_NAME, SudokuDataset, SudokuConfig, SudokuCurriculum)

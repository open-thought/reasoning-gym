"""Mini Sudoku (4x4) puzzle generator"""

from dataclasses import dataclass
from random import Random
from typing import Any, Optional

from ..coaching import BaseCurriculum, RangeAttributeDefinition
from ..factory import ProceduralDataset, register_dataset

DATASET_NAME = "mini_sudoku"

# Bit i (1 << d for d in 1..4) represents digit d in a 4x4 Mini Sudoku cell.
_ALL_DIGITS_MASK = 0x1E
_ROW_OF = tuple(i // 4 for i in range(16))
_COL_OF = tuple(i % 4 for i in range(16))
_BOX_OF = tuple((i // 8) * 2 + (i % 4) // 2 for i in range(16))
_PEERS = tuple(
    tuple(
        p
        for p in range(16)
        if p != i and (_ROW_OF[p] == _ROW_OF[i] or _COL_OF[p] == _COL_OF[i] or _BOX_OF[p] == _BOX_OF[i])
    )
    for i in range(16)
)
_CELL_STR = ("_", "1", "2", "3", "4")


@dataclass
class MiniSudokuConfig:
    """Configuration for 4x4 sudoku puzzle generation"""

    min_empty: int = (
        8  # Minimum number of empty cells. Occasionally this can be violated, if removing more cells would break the puzzle's uniqueness.
    )
    max_empty: int = 12  # Maximum number of empty cells
    seed: Optional[int] = None
    size: int = 500  # Virtual dataset size

    def validate(self):
        """Validate configuration parameters"""
        # More than 12 empty cells is incompatible with a unique solution
        assert 0 <= self.min_empty <= 12, "min_empty must be between 0 and 12"
        assert self.min_empty <= self.max_empty <= 12, "max_empty must be between min_empty and 12"


class MiniSudokuDataset(ProceduralDataset):
    """Generates 4x4 sudoku puzzles with configurable difficulty"""

    def __init__(self, config: MiniSudokuConfig):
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

        for i in range(4):
            if board[i][col] == num:
                return False

        box_row, box_col = 2 * (row // 2), 2 * (col // 2)
        for i in range(box_row, box_row + 2):
            for j in range(box_col, box_col + 2):
                if board[i][j] == num:
                    return False
        return True

    def _solve(self, board: list[list[int]]) -> bool:
        """Solve mini sudoku in-place using bitmask backtracking in row-major digit order."""
        all_mask = _ALL_DIGITS_MASK
        row_of = _ROW_OF
        col_of = _COL_OF
        box_of = _BOX_OF

        row_mask = [0] * 4
        col_mask = [0] * 4
        box_mask = [0] * 4
        empties: list[int] = []

        for r in range(4):
            row = board[r]
            rn = r * 4
            for c in range(4):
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

        def dfs(pos: int) -> bool:
            if pos == num_empty:
                return True
            idx = empties[pos]
            r = row_of[idx]
            c = col_of[idx]
            b = box_of[idx]
            avail = all_mask & ~(row_mask[r] | col_mask[c] | box_mask[b])
            while avail:
                bit = avail & -avail
                avail ^= bit
                row_mask[r] |= bit
                col_mask[c] |= bit
                box_mask[b] |= bit
                if dfs(pos + 1):
                    board[r][c] = bit.bit_length() - 1
                    return True
                row_mask[r] ^= bit
                col_mask[c] ^= bit
                box_mask[b] ^= bit
            return False

        return dfs(0)

    def _find_empty(self, board: list[list[int]]) -> Optional[tuple[int, int]]:
        """Find an empty cell"""
        for i in range(4):
            for j in range(4):
                if board[i][j] == 0:
                    return (i, j)
        return None

    def _generate_solved_board(self, rng: Random) -> list[list[int]]:
        """Generate a complete solved mini sudoku board"""
        # Try multiple times to generate a valid board
        max_attempts = 100
        for _ in range(max_attempts):
            board = [[0] * 4 for _ in range(4)]

            # Fill diagonal boxes first (they are independent)
            for i in range(0, 4, 2):
                nums = list(range(1, 5))
                rng.shuffle(nums)
                pos = 0
                for r in range(i, i + 2):
                    for c in range(i, i + 2):
                        board[r][c] = nums[pos]
                        pos += 1

            # Try to solve the rest
            if self._solve(board):
                return board

        raise RuntimeError("Failed to generate valid mini sudoku board")

    def _count_solutions(self, board: list[list[int]], limit: int = 2) -> int:
        """Count the number of solutions for a given board (up to limit)."""
        if limit <= 0:
            return 0

        all_mask = _ALL_DIGITS_MASK
        row_of = _ROW_OF
        col_of = _COL_OF
        box_of = _BOX_OF
        peers = _PEERS

        row_mask = [0] * 4
        col_mask = [0] * 4
        box_mask = [0] * 4
        cand = [0] * 16
        empties: list[int] = []

        for r in range(4):
            row = board[r]
            rn = r * 4
            for c in range(4):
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
        for idx in empties:
            m = all_mask & ~(row_mask[row_of[idx]] | col_mask[col_of[idx]] | box_mask[box_of[idx]])
            if m == 0:
                return 0
            cand[idx] = m
            if not (m & (m - 1)):
                init_singles.append(idx)

        def search(
            c_state: list[int],
            r_state: list[int],
            c_mask: list[int],
            b_mask: list[int],
            rem_empties: list[int],
            singles: list[int],
            remaining: int,
        ) -> int:
            while singles:
                idx = singles.pop()
                m = c_state[idx]
                if m == 0 or (m & (m - 1)):
                    continue
                r = row_of[idx]
                c = col_of[idx]
                b = box_of[idx]
                if (r_state[r] | c_mask[c] | b_mask[b]) & m:
                    return 0
                c_state[idx] = 0
                r_state[r] |= m
                c_mask[c] |= m
                b_mask[b] |= m
                for p in peers[idx]:
                    pm = c_state[p]
                    if pm & m:
                        pm ^= m
                        c_state[p] = pm
                        if pm == 0:
                            return 0
                        if not (pm & (pm - 1)):
                            singles.append(p)

            next_empties = [idx for idx in rem_empties if c_state[idx]]
            if not next_empties:
                return 1

            best_idx = next_empties[0]
            best_m = c_state[best_idx]
            best_cnt = best_m.bit_count()
            for idx in next_empties[1:]:
                m = c_state[idx]
                cnt = m.bit_count()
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
                total += search(nc, nr, nl, nb, next_empties, [best_idx], remaining - total)
                if total >= remaining:
                    return remaining
            return total

        return search(cand, row_mask, col_mask, box_mask, empties, init_singles, limit)

    def _has_alternative_solution(
        self,
        solved_bits: list[int],
        row_mask: list[int],
        col_mask: list[int],
        box_mask: list[int],
        empties: list[int],
    ) -> bool:
        """Return True iff the 4x4 puzzle (known to admit solved_bits) has another valid solution."""
        all_mask = _ALL_DIGITS_MASK
        row_of = _ROW_OF
        col_of = _COL_OF
        box_of = _BOX_OF
        peers = _PEERS

        cand = [0] * 16
        init_singles: list[int] = []
        for idx in empties:
            m = all_mask & ~(row_mask[row_of[idx]] | col_mask[col_of[idx]] | box_mask[box_of[idx]])
            if m == 0:
                return False
            cand[idx] = m
            if not (m & (m - 1)):
                init_singles.append(idx)

        def search(
            c_state: list[int],
            r_state: list[int],
            c_mask: list[int],
            b_mask: list[int],
            rem_empties: list[int],
            singles: list[int],
            differs: bool,
        ) -> bool:
            while singles:
                idx = singles.pop()
                m = c_state[idx]
                if m == 0 or (m & (m - 1)):
                    continue
                r = row_of[idx]
                c = col_of[idx]
                b = box_of[idx]
                if (r_state[r] | c_mask[c] | b_mask[b]) & m:
                    return False
                c_state[idx] = 0
                r_state[r] |= m
                c_mask[c] |= m
                b_mask[b] |= m
                for p in peers[idx]:
                    pm = c_state[p]
                    if pm & m:
                        pm ^= m
                        c_state[p] = pm
                        if pm == 0:
                            return False
                        if not (pm & (pm - 1)):
                            singles.append(p)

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
            best_cnt = best_m.bit_count()
            for idx in next_empties[1:]:
                m = c_state[idx]
                cnt = m.bit_count()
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
                    if search(nc, nr, nl, nb, next_empties, [best_idx], True):
                        return True
                nc = c_state[:]
                nr = r_state[:]
                nl = c_mask[:]
                nb = b_mask[:]
                nc[best_idx] = s_bit
                return search(nc, nr, nl, nb, next_empties, [best_idx], False)

            avail = best_m
            while avail:
                bit = avail & -avail
                avail ^= bit
                nc = c_state[:]
                nr = r_state[:]
                nl = c_mask[:]
                nb = b_mask[:]
                nc[best_idx] = bit
                if search(nc, nr, nl, nb, next_empties, [best_idx], True):
                    return True
            return False

        return search(cand, row_mask[:], col_mask[:], box_mask[:], empties, init_singles, False)

    def _create_puzzle(self, solved_board: list[list[int]], num_empty: int, rng: Random) -> list[list[int]]:
        """Create puzzle by removing numbers from solved board"""
        puzzle = [row[:] for row in solved_board]
        solved_bits = [1 << v for row in solved_board for v in row]
        row_of = _ROW_OF
        col_of = _COL_OF
        box_of = _BOX_OF
        all_mask = _ALL_DIGITS_MASK

        row_mask = [0] * 4
        col_mask = [0] * 4
        box_mask = [0] * 4
        empties: list[int] = []
        for idx, bit in enumerate(solved_bits):
            row_mask[row_of[idx]] |= bit
            col_mask[col_of[idx]] |= bit
            box_mask[box_of[idx]] |= bit

        cells = list(range(16))
        rng.shuffle(cells)
        num_removed = 0

        for idx in cells:
            i, j = divmod(idx, 4)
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
        """Generate a single mini sudoku puzzle"""
        rng = Random(self.seed + idx)

        # Generate solved board
        solved_board = self._generate_solved_board(rng)

        # Create puzzle by removing numbers
        num_empty = rng.randint(self.config.min_empty, self.config.max_empty)
        puzzle = self._create_puzzle(solved_board, num_empty, rng)

        # Update the num_empty to be used in the metadata if we couldn't remove as many as we wanted
        num_empty = sum(1 for row in puzzle for x in row if x == 0)

        # Format as strings
        puzzle_str = self._board_to_string(puzzle)
        solution_str = self._board_to_string(solved_board)

        question = (
            "In 4x4 Mini Sudoku:\n"
            "- Each row must contain each number from 1-4 exactly once\n"
            "- Each column must contain each number 1-4 exactly once\n"
            "- Each 2x2 subgrid must contain each number 1-4 exactly once\n"
            f"Solve this 4x4 Mini Sudoku puzzle:\n{puzzle_str}\n"
            "Format your response as the puzzle above, with spaces separating each number within a row, and newlines separating rows.\n"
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


class MiniSudokuCurriculum(BaseCurriculum):
    def __init__(self):
        super().__init__(MiniSudokuCurriculum.__name__, MiniSudokuConfig)

        # Define attributes
        self._define_attributes(
            RangeAttributeDefinition(
                name="empty",
                levels=[4, 6, 8, 10, 12],
                description="Number of empty cells in the puzzle",
                lower_field_name="min_empty",
                upper_field_name="max_empty",
                ensure_interval=True,
            )
        )


register_dataset(DATASET_NAME, MiniSudokuDataset, MiniSudokuConfig, MiniSudokuCurriculum)

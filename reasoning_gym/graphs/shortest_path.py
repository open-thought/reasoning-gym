"""Find the shortest path between a start and end point in a grid"""

from dataclasses import dataclass
from random import Random
from typing import Any, Optional

from ..coaching import BaseCurriculum, RangeAttributeDefinition
from ..factory import ProceduralDataset, register_dataset

_DIR_NAMES = ("right", "down", "left", "up")
_DIR_OFFSETS = {"right": (0, 1), "down": (1, 0), "left": (0, -1), "up": (-1, 0)}
_CELL_BYTES = bytearray(256)
_CELL_BYTES[ord("O")] = 0
_CELL_BYTES[ord("X")] = 1
_CELL_BYTES[ord("#")] = 2
_CELL_BYTES[ord("*")] = 0

QUESTION_TEMPLATE = """Your task is to find the shortest path from the start to the destination point in a grid.

The grid is represented as a matrix with the following types of cells:
- *: your starting point
- #: your destination point
- O: an open cell
- X: a blocked cell

Therefore, you need to find the shortest path from * to #, moving only through open cells.

You may only move in four directions: up, down, left, and right.

If there is no path from * to #, simply write "infeasible" (without quotes).

Your output should be a sequence of directions that leads from * to #, e.g. right right down down up left

Now, find the shortest path from * to # in the following grid:
{grid}
"""

DATASET_NAME = "shortest_path"


@dataclass
class ShortestPathConfig:
    """Configuration for Shortest Path dataset generation"""

    min_rows: int = 5
    max_rows: int = 8
    min_cols: int = 5
    max_cols: int = 8
    p_blocked: float = 0.4

    size: int = 500  # Virtual dataset size
    seed: Optional[int] = None

    def validate(self):
        """Validate configuration parameters"""
        assert 1 <= self.min_rows, "min_rows must be at least 1"
        assert self.min_rows <= self.max_rows, "min_rows must be less than or equal to max_rows"
        assert 1 <= self.min_cols, "min_cols must be at least 1"
        assert self.min_cols <= self.max_cols, "min_cols must be less than or equal to max_cols"
        assert 0 <= self.p_blocked <= 1, "p_blocked must be between 0 and 1"


class ShortestPathDataset(ProceduralDataset):
    """Generates Shortest Path exercises with configurable difficulty"""

    def __init__(self, config: ShortestPathConfig):
        super().__init__(config=config, seed=config.seed, size=config.size)

    def _get_grid(self, rng: Random, rows: int, cols: int) -> list[list[str]]:
        """Generate a random grid with open and blocked cells"""
        grid = [["X" if rng.random() < self.config.p_blocked else "O" for _ in range(cols)] for _ in range(rows)]

        start_r, start_c = rng.randint(0, rows - 1), rng.randint(0, cols - 1)
        grid[start_r][start_c] = "*"

        while True:
            end_r, end_c = rng.randint(0, rows - 1), rng.randint(0, cols - 1)
            if (end_r, end_c) != (start_r, start_c):
                grid[end_r][end_c] = "#"
                break

        return grid

    def _matrix_to_str(self, matrix: list[list[int]]) -> str:
        """Get a string representation of the matrix"""
        return "\n".join(map(" ".join, matrix))

    def _get_answer(self, matrix: list[list[str]]) -> list[str]:
        """Run flat-buffer BFS with parent-pointer reconstruction to find the shortest path."""
        rows, cols = len(matrix), len(matrix[0])
        stride = cols + 2

        # Build a 1-cell-padded grid: 0 = open ('O'/'*'), 1 = blocked ('X'), 2 = goal ('#').
        buf = bytearray(b"\x01" * (stride * (rows + 2)))
        start_r = start_c = -1
        off = stride + 1
        cell_bytes = _CELL_BYTES
        for r, row in enumerate(matrix):
            rb = "".join(row).encode("ascii").translate(cell_bytes)
            buf[off : off + cols] = rb
            if start_r == -1 and "*" in row:
                start_r = r
                start_c = row.index("*")
            off += stride

        start_pos = (start_r + 1) * stride + (start_c + 1)
        # Encode each reached cell's predecessor and incoming direction as (prev_pos << 2) | dir_id.
        parent = [-1] * len(buf)
        parent[start_pos] = -2
        frontier = [start_pos]
        goal_pos = -1

        while frontier and goal_pos == -1:
            next_frontier: list[int] = []
            append = next_frontier.append
            for pos in frontier:
                base = pos << 2

                npos = pos + 1  # right (0)
                v = buf[npos]
                if v == 2:
                    parent[npos] = base
                    goal_pos = npos
                    break
                if not v:
                    buf[npos] = 1
                    parent[npos] = base
                    append(npos)

                npos = pos + stride  # down (1)
                v = buf[npos]
                if v == 2:
                    parent[npos] = base | 1
                    goal_pos = npos
                    break
                if not v:
                    buf[npos] = 1
                    parent[npos] = base | 1
                    append(npos)

                npos = pos - 1  # left (2)
                v = buf[npos]
                if v == 2:
                    parent[npos] = base | 2
                    goal_pos = npos
                    break
                if not v:
                    buf[npos] = 1
                    parent[npos] = base | 2
                    append(npos)

                npos = pos - stride  # up (3)
                v = buf[npos]
                if v == 2:
                    parent[npos] = base | 3
                    goal_pos = npos
                    break
                if not v:
                    buf[npos] = 1
                    parent[npos] = base | 3
                    append(npos)

            frontier = next_frontier

        if goal_pos == -1:
            return []

        path: list[str] = []
        dir_names = _DIR_NAMES
        cur = goal_pos
        while cur != start_pos:
            entry = parent[cur]
            path.append(dir_names[entry & 3])
            cur = entry >> 2
        path.reverse()
        return path

    def _is_valid_path(self, matrix: list[list[str]], path: list[str]) -> bool:
        """Verifies the path goes from * to # without crossing X cells"""
        rows, cols = len(matrix), len(matrix[0])
        dir_offsets = _DIR_OFFSETS

        start_r = start_c = end_r = end_c = -1
        for r, row in enumerate(matrix):
            for c, cell in enumerate(row):
                if cell == "*":
                    start_r, start_c = r, c
                elif cell == "#":
                    end_r, end_c = r, c
            if start_r != -1 and end_r != -1:
                break

        r, c = start_r, start_c
        for direction in path:
            offset = dir_offsets.get(direction)
            if offset is None:
                return False  # Invalid direction
            r += offset[0]
            c += offset[1]
            if not (0 <= r < rows and 0 <= c < cols):
                return False
            if matrix[r][c] == "X":
                return False

        return r == end_r and c == end_c

    def score_answer(self, answer: Optional[str], entry: dict[str, Any]) -> float:
        """Overwrite this method in derived classes if a single oracle answer is not available."""
        if isinstance(answer, str) and len(answer) > 0:
            oracle_answer = entry["answer"].strip()
            answer = answer.strip()

            # Exact answer
            if answer == oracle_answer:
                return 1.0

            matrix = entry["metadata"]["matrix"]
            answer_tokens = answer.split()
            oracle_tokens = oracle_answer.split()

            # Validate path once instead of twice on longer valid paths
            if self._is_valid_path(matrix, answer_tokens):
                return 1.0 if len(answer_tokens) == len(oracle_tokens) else 0.5

        return 0.0

    def __getitem__(self, idx: int) -> dict:
        """Generate a single Shortest Path question"""
        rng = Random(self.seed + idx)

        rows = rng.randint(self.config.min_rows, self.config.max_rows)
        cols = rng.randint(self.config.min_cols, self.config.max_cols)
        matrix = self._get_grid(rng, rows, cols)
        matrix_str = self._matrix_to_str(matrix)
        answer = self._get_answer(matrix)
        answer_str = " ".join(answer) if answer else "infeasible"

        return {
            "question": QUESTION_TEMPLATE.format(grid=matrix_str),
            "answer": answer_str,
            "metadata": {
                "source_dataset": DATASET_NAME,
                "source_index": idx,
                "matrix": matrix,
                "solution": answer,
                "difficulty": {
                    "rows": (self.config.min_rows, self.config.max_rows),
                    "cols": (self.config.min_cols, self.config.max_cols),
                },
            },
        }


class ShortestPathCurriculum(BaseCurriculum):
    def __init__(self):
        super().__init__(ShortestPathCurriculum.__name__, ShortestPathConfig)

        # Define attributes
        self._define_attributes(
            RangeAttributeDefinition(
                name="rows",
                levels=[10, 25, 50, 100],
                description="Number of rows in the grid",
                lower_field_name="min_rows",
                upper_field_name="max_rows",
            ),
            RangeAttributeDefinition(
                name="cols",
                levels=[10, 25, 50, 100],
                description="Number of columns in the grid",
                lower_field_name="min_cols",
                upper_field_name="max_cols",
            ),
        )


register_dataset(DATASET_NAME, ShortestPathDataset, ShortestPathConfig, ShortestPathCurriculum)

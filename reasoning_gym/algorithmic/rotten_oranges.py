"""Find how many steps it takes for all oranges in a grid to rot.

A popular Leetcode problem:
https://leetcode.com/problems/rotting-oranges/description/
"""

from dataclasses import dataclass
from random import Random
from typing import Optional

from ..coaching import BaseCurriculum, RangeAttributeDefinition
from ..factory import ProceduralDataset, register_dataset

_CELL_STR = ("0", "1", "2")

QUESTION_TEMPLATE = """You are given an n x n grid where each cell can have one of three values:
- 0 representing an empty cell
- 1 representing a fresh orange
- 2 representing a rotten orange

Every minute, any fresh orange that is 4-directionally adjacent to a rotten orange becomes rotten.

Your task is determine the minimum number of minutes that must elapse until no cell has a fresh orange.
If this is impossible, return -1.

Now, determine the minimum number of minutes that must elapse until no cell in the grid below has a fresh orange:
{matrix}
"""

DATASET_NAME = "rotten_oranges"


@dataclass
class RottenOrangesConfig:
    """Configuration for Rotten Oranges dataset generation"""

    min_n: int = 10  # Minimum size of the matrix
    max_n: int = 30  # Maximum size of the matrix
    p_oranges: float = 0.85  # Percent of grid cells populated with oranges
    p_rotten: float = 0.1  # Percent of oranges that are initially rotten

    size: int = 500  # Virtual dataset size
    seed: Optional[int] = None

    def validate(self):
        """Validate configuration parameters"""
        assert 2 <= self.min_n, "min_n must be at least 2"
        assert self.min_n <= self.max_n, "min_n must be less than or equal to max_n"
        assert 0 < self.p_oranges <= 1, "p_oranges must be between 0 and 1"
        assert 0 < self.p_rotten <= 1, "p_rotten must be between 0 and 1"


class RottenOrangesDataset(ProceduralDataset):
    """Generates Rotten Oranges exercises with configurable difficulty"""

    def __init__(self, config: RottenOrangesConfig):
        super().__init__(config=config, seed=config.seed, size=config.size)

    def _matrix_to_str(self, matrix: list[list[int]]) -> str:
        """Get a string representation of the matrix"""
        cell_str = _CELL_STR
        return "\n".join(" ".join(map(cell_str.__getitem__, row)) for row in matrix)

    def _get_initial_matrix(self, rng: Random, n: int) -> list[list[int]]:
        """Generate a random matrix with oranges"""
        matrix = [[0] * n for _ in range(n)]
        p_oranges = self.config.p_oranges
        p_rotten = self.config.p_rotten
        rand = rng.random
        for i in range(n):
            row = matrix[i]
            for j in range(n):
                if rand() < p_oranges:
                    row[j] = 2 if rand() < p_rotten else 1
        return matrix

    def _get_answer(self, matrix: list[list[int]]) -> int:
        """Calculate the number of steps it takes for all oranges to rot."""
        rows, cols = len(matrix), len(matrix[0])
        stride = cols + 2

        # 1-cell zero-padded flat buffer: 0 = empty, 1 = fresh, 2 = rotten.
        buf = bytearray(stride * (rows + 2))
        frontier: list[int] = []
        append_init = frontier.append
        healthy = 0

        off = stride + 1
        for row in matrix:
            for c, val in enumerate(row):
                if val == 1:
                    buf[off + c] = 1
                    healthy += 1
                elif val == 2:
                    buf[off + c] = 2
                    append_init(off + c)
            off += stride

        if healthy == 0:
            return 0
        if not frontier:
            return -1

        clock = 0
        while frontier:
            next_frontier: list[int] = []
            append = next_frontier.append
            for pos in frontier:
                npos = pos - stride
                if buf[npos] == 1:
                    buf[npos] = 2
                    healthy -= 1
                    append(npos)
                npos = pos + stride
                if buf[npos] == 1:
                    buf[npos] = 2
                    healthy -= 1
                    append(npos)
                npos = pos - 1
                if buf[npos] == 1:
                    buf[npos] = 2
                    healthy -= 1
                    append(npos)
                npos = pos + 1
                if buf[npos] == 1:
                    buf[npos] = 2
                    healthy -= 1
                    append(npos)
            if not next_frontier:
                break
            frontier = next_frontier
            clock += 1
            if healthy == 0:
                return clock

        return clock if healthy == 0 else -1

    def __getitem__(self, idx: int) -> dict:
        """Generate a single Rotten Oranges question"""
        rng = Random(self.seed + idx)

        n = rng.randint(self.config.min_n, self.config.max_n)
        matrix = self._get_initial_matrix(rng, n)
        matrix_str = self._matrix_to_str(matrix)
        answer = self._get_answer(matrix)

        return {
            "question": QUESTION_TEMPLATE.format(matrix=matrix_str),
            "answer": str(answer),
            "metadata": {
                "source_dataset": DATASET_NAME,
                "source_index": idx,
                "matrix": matrix,
                "solution": answer,
                "n": n,
                "difficulty": {
                    "n": (self.config.min_n, self.config.max_n),
                },
            },
        }


class RottenOrangesCurriculum(BaseCurriculum):
    def __init__(self):
        super().__init__(RottenOrangesCurriculum.__name__, RottenOrangesConfig)

        # Define attributes
        self._define_attributes(
            RangeAttributeDefinition(
                name="n",
                levels=[10, 25, 50, 100],
                description="Size of the square matrix",
                lower_field_name="min_n",
                upper_field_name="max_n",
            )
        )


register_dataset(DATASET_NAME, RottenOrangesDataset, RottenOrangesConfig, RottenOrangesCurriculum)

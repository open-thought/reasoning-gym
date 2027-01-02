"""Find the largest island in a grid of 1s and 0s.

A popular Leetcode problem:
https://leetcode.com/problems/max-area-of-island/description/
"""

from dataclasses import dataclass
from random import Random
from typing import Optional

from ..coaching import BaseCurriculum, RangeAttributeDefinition
from ..factory import ProceduralDataset, register_dataset

QUESTION_TEMPLATE = """You are given the following {rows} x {cols} binary matrix grid:
{grid}

An island is a group of 1's (representing land) connected 4-directionally (horizontal or vertical).
You may assume all four edges of the grid are surrounded by water.

The area of an island is the number of cells with a value 1 in the island.

Return the maximum area of an island in grid. If there is no island, return 0.
"""

DATASET_NAME = "largest_island"
_CELL_STR = ("0", "1")


@dataclass
class LargestIslandConfig:
    """Configuration for Largest Island dataset generation"""

    min_rows: int = 5  # Minimum number of rows in the grid
    max_rows: int = 10  # Maximum number of rows in the grid
    min_cols: int = 5  # Minimum number of columns in the grid
    max_cols: int = 10  # Maximum number of columns in the grid
    min_num_islands: int = 0
    max_num_islands: int = (
        5  # Maximum number of islands (actual max might be smaller due to merging of islands during random walk)
    )
    min_island_size: int = 0
    max_island_size: int = (
        10  # Maximum size of an island (actual max might be larger due to merging of islands during random walk)
    )

    size: int = 500  # Virtual dataset size
    seed: Optional[int] = None

    def validate(self):
        """Validate configuration parameters"""
        assert 1 <= self.min_rows <= self.max_rows, "Invalid rows range"
        assert 1 <= self.min_cols <= self.max_cols, "Invalid cols range"
        assert 0 <= self.min_num_islands <= self.max_num_islands, "Invalid num_islands range"
        assert 0 <= self.min_island_size <= self.max_island_size, "Invalid island_size range"


class LargestIslandDataset(ProceduralDataset):
    """Generates Largest Island exercises with configurable difficulty"""

    def __init__(self, config: LargestIslandConfig):
        super().__init__(config=config, seed=config.seed, size=config.size)

    def _is_valid_cell(self, r: int, c: int, rows: int, cols: int) -> bool:
        return 0 <= r < rows and 0 <= c < cols

    def _create_grid(self, rng: Random, rows: int, cols: int, num_islands: int) -> list[list[int]]:
        """Create a random grid of islands using a random walk algorithm"""
        grid = [[0] * cols for _ in range(rows)]
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # Up, Down, Left, Right

        def create_island():
            r, c = rng.randint(0, rows - 1), rng.randint(0, cols - 1)
            capped_size = min(rng.randint(self.config.min_island_size, self.config.max_island_size), rows * cols)
            shuffle = rng.shuffle
            for _ in range(capped_size):
                grid[r][c] = 1
                shuffle(directions)
                for dr, dc in directions:
                    new_r, new_c = r + dr, c + dc
                    if 0 <= new_r < rows and 0 <= new_c < cols and grid[new_r][new_c] == 0:
                        r, c = new_r, new_c
                        break

        for _ in range(num_islands):
            create_island()

        return grid

    def _get_largest_island(self, grid: list[list[int]]) -> int:
        """Find the largest island in the grid using flat-buffer iterative flood fill."""
        rows, cols = len(grid), len(grid[0])
        stride = cols + 2

        # 1-cell zero-padded flat buffer: 0 = water, 1 = unvisited land, 2 = visited land.
        buf = bytearray(stride * (rows + 2))
        off = stride + 1
        for row in grid:
            buf[off : off + cols] = row
            off += stride

        max_area = 0
        for row_start in range(stride + 1, (rows + 1) * stride, stride):
            for pos in range(row_start, row_start + cols):
                if buf[pos] == 1:
                    buf[pos] = 2
                    area = 1
                    stack = [pos]
                    pop = stack.pop
                    append = stack.append
                    while stack:
                        p = pop()
                        npos = p - stride
                        if buf[npos] == 1:
                            buf[npos] = 2
                            area += 1
                            append(npos)
                        npos = p + stride
                        if buf[npos] == 1:
                            buf[npos] = 2
                            area += 1
                            append(npos)
                        npos = p - 1
                        if buf[npos] == 1:
                            buf[npos] = 2
                            area += 1
                            append(npos)
                        npos = p + 1
                        if buf[npos] == 1:
                            buf[npos] = 2
                            area += 1
                            append(npos)
                    if area > max_area:
                        max_area = area

        return max_area

    def _grid_to_string(self, grid: list[list[int]]) -> str:
        """Convert grid to a string representation"""
        cell_str = _CELL_STR
        return "\n".join(" ".join(map(cell_str.__getitem__, row)) for row in grid)

    def _string_to_board(self, grid_str: str) -> list[list[int]]:
        """Convert string representation to a grid"""
        return [[int(cell) for cell in row.split()] for row in grid_str.split("\n")]

    def __getitem__(self, idx: int) -> dict:
        """Generate a single Largest Island question"""
        rng = Random(self.seed + idx)

        rows = rng.randint(self.config.min_rows, self.config.max_rows)
        cols = rng.randint(self.config.min_cols, self.config.max_cols)
        num_islands = rng.randint(self.config.min_num_islands, self.config.max_num_islands)
        grid = self._create_grid(rng, rows, cols, num_islands)
        grid_str = self._grid_to_string(grid)

        answer = self._get_largest_island(grid)

        return {
            "question": QUESTION_TEMPLATE.format(rows=rows, cols=cols, grid=grid_str),
            "answer": str(answer),
            "metadata": {
                "source_dataset": DATASET_NAME,
                "source_index": idx,
                "grid": grid,
                "solution": answer,
                "difficulty": {
                    "rows": (self.config.min_rows, self.config.max_rows),
                    "cols": (self.config.min_cols, self.config.max_cols),
                    "num_islands": (self.config.min_num_islands, self.config.max_num_islands),
                    "island_size": (self.config.min_island_size, self.config.max_island_size),
                },
            },
        }


class LargestIslandCurriculum(BaseCurriculum):
    def __init__(self):
        super().__init__(LargestIslandCurriculum.__name__, LargestIslandConfig)

        # Define attributes
        self._define_attributes(
            RangeAttributeDefinition(
                name="rows",
                levels=[5, 25, 50, 100],
                description="Number of rows in the grid",
                lower_field_name="min_rows",
                upper_field_name="max_rows",
            ),
            RangeAttributeDefinition(
                name="cols",
                levels=[5, 25, 50, 100],
                description="Number of columns in the grid",
                lower_field_name="min_cols",
                upper_field_name="max_cols",
            ),
            RangeAttributeDefinition(
                name="num_islands",
                levels=[2, 5, 10, 20],
                description="Number of islands in the grid",
                lower_field_name="min_num_islands",
                upper_field_name="max_num_islands",
            ),
            RangeAttributeDefinition(
                name="island_size",
                levels=[5, 10, 20, 30],
                description="Size of the islands in the grid",
                lower_field_name="min_island_size",
                upper_field_name="max_island_size",
            ),
        )


register_dataset(DATASET_NAME, LargestIslandDataset, LargestIslandConfig, LargestIslandCurriculum)

import random
import string
from dataclasses import dataclass
from typing import Optional

from ..coaching import BaseCurriculum, RangeAttributeDefinition
from ..factory import ProceduralDataset, register_dataset

DATASET_NAME = "maze"

# Byte codes used in flat maze buffers during BFS:
# 0 = unvisited passage, 1 = wall, 2 = start-reached, 3 = goal-reached.
_WALL = 1
_START_VISITED = 2
_GOAL_VISITED = 3


def _bfs_padded(
    buf: bytearray,
    stride: int,
    start_pos: int,
    goal_pos: int,
    max_dist: Optional[int] = None,
) -> Optional[int]:
    """Level-by-level bidirectional BFS over a flat 1-cell-padded bytearray.

    Expects ``buf`` to contain ``0`` for passages and ``1`` for walls (including
    a 1-cell wall border on all four sides) with ``start_pos`` and ``goal_pos``
    set to ``_START_VISITED`` and ``_GOAL_VISITED`` respectively.
    """
    if start_pos == goal_pos:
        return 0
    if max_dist is not None and max_dist < 1:
        return None

    if (
        buf[start_pos - stride] == _GOAL_VISITED
        or buf[start_pos + stride] == _GOAL_VISITED
        or buf[start_pos - 1] == _GOAL_VISITED
        or buf[start_pos + 1] == _GOAL_VISITED
    ):
        return 1

    front_f = [start_pos]
    front_b = [goal_pos]
    dist_f = 0
    dist_b = 0
    start_visited = _START_VISITED
    goal_visited = _GOAL_VISITED

    while front_f and front_b:
        if max_dist is not None and dist_f + dist_b + 1 > max_dist:
            return None

        if len(front_f) <= len(front_b):
            dist_f += 1
            total_dist = dist_f + dist_b
            next_front: list[int] = []
            append = next_front.append
            for pos in front_f:
                npos = pos - stride
                v = buf[npos]
                if not v:
                    buf[npos] = start_visited
                    append(npos)
                elif v == goal_visited:
                    return total_dist
                npos = pos + stride
                v = buf[npos]
                if not v:
                    buf[npos] = start_visited
                    append(npos)
                elif v == goal_visited:
                    return total_dist
                npos = pos - 1
                v = buf[npos]
                if not v:
                    buf[npos] = start_visited
                    append(npos)
                elif v == goal_visited:
                    return total_dist
                npos = pos + 1
                v = buf[npos]
                if not v:
                    buf[npos] = start_visited
                    append(npos)
                elif v == goal_visited:
                    return total_dist
            front_f = next_front
        else:
            dist_b += 1
            total_dist = dist_f + dist_b
            next_front = []
            append = next_front.append
            for pos in front_b:
                npos = pos - stride
                v = buf[npos]
                if not v:
                    buf[npos] = goal_visited
                    append(npos)
                elif v == start_visited:
                    return total_dist
                npos = pos + stride
                v = buf[npos]
                if not v:
                    buf[npos] = goal_visited
                    append(npos)
                elif v == start_visited:
                    return total_dist
                npos = pos - 1
                v = buf[npos]
                if not v:
                    buf[npos] = goal_visited
                    append(npos)
                elif v == start_visited:
                    return total_dist
                npos = pos + 1
                v = buf[npos]
                if not v:
                    buf[npos] = goal_visited
                    append(npos)
                elif v == start_visited:
                    return total_dist
            front_b = next_front

    return None


@dataclass
class MazeConfig:
    """
    Configuration for the maze task.

    - min_dist: Minimum distance from start to goal (shortest path).
    - max_dist: Maximum distance from start to goal (shortest path).
    - min_grid_size: Minimum dimension of the square grid.
    - max_grid_size: Maximum dimension of the square grid.
    - seed: Optional seed for reproducibility.
    - size: Number of maze samples in the virtual dataset.
    """

    min_dist: int = 5
    max_dist: int = 10
    min_grid_size: int = 5
    max_grid_size: int = 10
    seed: Optional[int] = None
    size: int = 50

    def validate(self) -> None:
        """Validate configuration parameters."""
        assert self.min_dist >= 1, "min_dist must be >= 1"
        assert self.max_dist >= self.min_dist, "max_dist must be >= min_dist"
        assert self.min_grid_size >= 2, "min_grid_size must be >= 2"
        assert self.max_grid_size >= self.min_grid_size, "max_grid_size must be >= min_grid_size"


class MazeDataset(ProceduralDataset):
    """
    Generates mazes with guaranteed shortest path distance from start to goal
    within [min_dist, max_dist].
    """

    def __init__(
        self,
        config: MazeConfig,
        prob_path=0.7,
        num_retries=1000,
    ):
        super().__init__(config=config, seed=config.seed, size=config.size)
        # Probability that a cell is a path instead of a wall
        self.prob_path = prob_path
        # Number of times to resample a grid to find a suitable maze before giving up
        # This is to avoid infinite loops
        self.num_retries = num_retries

    def __getitem__(self, idx: int) -> dict:
        """
        Generate a single maze item with a BFS shortest path
        distance in [min_dist, max_dist].

        Returns:
            dict with:
            - "question": Maze ASCII text prompting for path length
            - "answer": str, the length of the shortest path
            - "metadata": includes the grid, BFS distance, etc.
        """
        rng = random.Random(self.seed + idx)
        # Characters to use in the maze
        self.wall_char, self.path_char, self.start_char, self.goal_char = self._get_random_chars(rng, n=4)

        wall_char = self.wall_char
        path_char = self.path_char
        start_char = self.start_char
        goal_char = self.goal_char
        min_dist = self.config.min_dist
        max_dist = self.config.max_dist
        min_grid_size = self.config.min_grid_size
        max_grid_size = self.config.max_grid_size
        prob_path = self.prob_path
        num_retries = self.num_retries
        randint = rng.randint
        rand = rng.random
        wall_row = b"\x01"

        for _attempt in range(num_retries):
            # Choose random grid size and build a flat size*size bytearray directly:
            # border cells are 1 (wall), interior cells are 0 (passage) or 1 (wall).
            size = randint(min_grid_size, max_grid_size)
            inner = size - 2
            buf = bytearray(wall_row * (size * size))
            row_off = size + 1
            for _ in range(inner):
                buf[row_off : row_off + inner] = [0 if rand() < prob_path else 1 for _ in range(inner)]
                row_off += size

            # Place Start and Goal off the border (same RNG sequence as _random_floor_cell)
            hi = size - 2
            for _ in range(num_retries):
                start_r = randint(1, hi)
                start_c = randint(1, hi)
                start_pos = start_r * size + start_c
                if buf[start_pos] == 0:
                    break
            else:
                raise RuntimeError(f"Could not find suitable path cell after {num_retries} attempts")

            goal_pos = -1
            goal_r = goal_c = 0
            for _ in range(num_retries):
                goal_r = randint(1, hi)
                goal_c = randint(1, hi)
                if buf[goal_r * size + goal_c] == 0 and (goal_r, goal_c) != (start_r, start_c):
                    goal_pos = goal_r * size + goal_c
                    break
            else:
                raise RuntimeError(f"Could not find suitable path cell after {num_retries} attempts")

            # Exact lower-bound pruning: shortest path length is always >= Manhattan distance.
            manhattan = abs(start_r - goal_r) + abs(start_c - goal_c)
            if manhattan > max_dist:
                continue

            buf[start_pos] = _START_VISITED
            buf[goal_pos] = _GOAL_VISITED
            dist = _bfs_padded(buf, size, start_pos, goal_pos, max_dist=max_dist)

            if dist is not None and min_dist <= dist <= max_dist:
                table = bytearray(256)
                ord_path = ord(path_char)
                table[0] = ord_path
                table[1] = ord(wall_char)
                table[2] = ord_path
                table[3] = ord_path
                table[4] = ord(start_char)
                table[5] = ord(goal_char)
                buf[start_pos] = 4
                buf[goal_pos] = 5
                ascii_buf = buf.translate(table)
                grid_strs = [ascii_buf[pos : pos + size].decode("ascii") for pos in range(0, size * size, size)]

                # Maze is good, build the question
                question_str = (
                    f"Navigate from '{start_char}' (start) to '{goal_char}' (goal):\n\n"
                    + "```\n"
                    + "\n".join(grid_strs)
                    + "\n```"
                    + "\nLegend: "
                    + f"'{wall_char}' = Wall, '{path_char}' = Passage\n\n"
                    + "What is the minimum number of steps to reach the goal?\n"
                    + "Give only the number of steps as your final answer, no other text or formatting."
                )

                return {
                    "question": question_str,
                    "answer": str(dist),
                    "metadata": {
                        "source_dataset": DATASET_NAME,
                        "source_index": idx,
                        "grid_size": size,
                        "grid": grid_strs,
                        "shortest_path_length": dist,
                        "start": start_char,
                        "goal": goal_char,
                        "wall": wall_char,
                        "path": path_char,
                        "difficulty": {
                            "dist": (min_dist, max_dist),
                            "grid_size": (min_grid_size, max_grid_size),
                        },
                    },
                }

        # If we can't find a suitable maze after self.num_retries attempts, raise an error
        raise RuntimeError(
            f"Could not generate a maze with distance in [{min_dist}, " f"{max_dist}] after {num_retries} attempts."
        )

    def _get_random_chars(self, rng: random.Random, n: int = 4) -> list[str]:
        """Get a list of unique random visible ASCII characters."""
        return rng.sample(string.printable[:94], n)

    def _generate_random_maze(self, rng: random.Random, size: int) -> list[list[str]]:
        """
        Create a maze of dimension 'size' x 'size' filled with random paths or walls.
        We'll keep the outer border as walls to constrain the agent inside.
        """
        wall_char = self.wall_char
        path_char = self.path_char
        prob_path = self.prob_path
        rand = rng.random
        grid = [[wall_char] * size]
        for _ in range(1, size - 1):
            grid.append(
                [wall_char, *(path_char if rand() < prob_path else wall_char for _ in range(size - 2)), wall_char]
            )
        grid.append([wall_char] * size)
        return grid

    def _random_floor_cell(self, rng: random.Random, grid: list[list[str]]) -> tuple[int, int]:
        """Pick a random path cell inside the maze (not the border)."""
        size = len(grid)
        for _ in range(self.num_retries):
            r = rng.randint(1, size - 2)
            c = rng.randint(1, size - 2)
            if grid[r][c] == self.path_char:
                return (r, c)
        raise RuntimeError(f"Could not find suitable path cell after {self.num_retries} attempts")

    def _bfs_shortest_path(
        self, grid: list[list[str]], start_r: int, start_c: int, goal_r: int, goal_c: int
    ) -> Optional[int]:
        """
        Returns the length of the shortest path from (start_r, start_c)
        to (goal_r, goal_c) using flat-buffer bidirectional BFS. If no path, return None.
        """
        if start_r == goal_r and start_c == goal_c:
            return 0

        cols = len(grid[0])
        stride = cols + 2
        wall_char = self.wall_char

        # Build a 1-cell-padded flat bytearray so neighbor lookups need no bounds checks.
        buf = bytearray(b"\x01" * stride)
        for row in grid:
            buf.append(1)
            buf.extend(0 if cell != wall_char else 1 for cell in row)
            buf.append(1)
        buf.extend(b"\x01" * stride)

        start_pos = (start_r + 1) * stride + (start_c + 1)
        goal_pos = (goal_r + 1) * stride + (goal_c + 1)
        buf[start_pos] = _START_VISITED
        buf[goal_pos] = _GOAL_VISITED
        return _bfs_padded(buf, stride, start_pos, goal_pos)

    def _maze_to_str(self, grid: list[list[str]]) -> str:
        """Convert grid to a multiline string representation."""
        return "\n".join("".join(row) for row in grid)


class MazeCurriculum(BaseCurriculum):
    def __init__(self):
        super().__init__(MazeCurriculum.__name__, MazeConfig)

        # Define attributes
        self._define_attributes(
            RangeAttributeDefinition(
                name="dist",
                levels=[5, 10, 15, 20],
                description="Distance from start to goal",
                lower_field_name="min_dist",
                upper_field_name="max_dist",
                ensure_interval=True,
            ),
            RangeAttributeDefinition(
                name="grid_size",
                levels=[10, 25, 50, 100],
                description="Size of the square grid",
                lower_field_name="min_grid_size",
                upper_field_name="max_grid_size",
                ensure_interval=True,
            ),
        )


register_dataset(DATASET_NAME, MazeDataset, MazeConfig, MazeCurriculum)

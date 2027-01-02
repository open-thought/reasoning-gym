from random import Random

from reasoning_gym.games.contrib.sokoban.src.astar import solve_astar_grid

_FLOOR_ORD = ord("-")
_GOAL_ORD = ord("X")
_PLAYER_ORD = ord("*")
_PLAYER_GOAL_ORD = ord("%")
_BOX_ORD = ord("@")
_BOX_GOAL_ORD = ord("$")
_QUICK_CHARS = {
    _PLAYER_ORD: _FLOOR_ORD,
    _PLAYER_GOAL_ORD: _GOAL_ORD,
    ord("+"): _PLAYER_ORD,
    _FLOOR_ORD: _PLAYER_ORD,
    _GOAL_ORD: _PLAYER_GOAL_ORD,
    _BOX_ORD: _FLOOR_ORD,
    _BOX_GOAL_ORD: _GOAL_ORD,
}
_MOVES_TUPLES = ((1, 0), (-1, 0), (0, -1), (0, 1))


def num_boxes(puzzle_area, min_boxes, max_boxes, min_w, min_h, max_w, max_h):
    if min_w == max_w or min_h == max_h or min_boxes == max_boxes:
        return max_boxes

    m = (max_boxes - min_boxes) / (max_w * max_h - min_w * min_h)
    b = min_boxes - m * min_w * min_h
    return int(m * puzzle_area + b)


def random_valid(rng: Random, width: int = 10, height: int = 10):
    return rng.randrange(1, width - 1), rng.randrange(1, height - 1)


def _reverse_walk_board(rng: Random, width: int, height: int, boxes: int) -> bytearray:
    """Run the reverse-pull board walk on a flat bytearray with identical RNG consumption."""
    board = bytearray(b"+" * (height * width))
    px, py = random_valid(rng, width, height)
    p_idx = py * width + px
    board[p_idx] = _PLAYER_ORD

    boxes_created = 0
    while boxes_created < boxes:
        bx, by = random_valid(rng, height, width)
        b_idx = bx * width + by
        if board[b_idx] == ord("+"):
            board[b_idx] = _BOX_GOAL_ORD
            boxes_created += 1

    states: dict[bytes, int] = {}
    prev_move = (0, 0)
    counter = round(height * width * rng.uniform(1.8, 3.6))
    pad_x_max = width - 1
    pad_y_max = height - 1
    quick = _QUICK_CHARS
    moves_tuples = _MOVES_TUPLES

    while counter > 0:
        weights = [0.1 if m == prev_move else 1 for m in moves_tuples]
        move = rng.choices(moves_tuples, weights=weights, k=1)[0]
        state_key = bytes(board)
        cnt = states.get(state_key, 0) + 1
        states[state_key] = cnt
        if cnt >= 20:
            break
        counter -= 1

        dy, dx = move
        tx, ty = px + dx, py + dy
        if tx == 0 or ty == 0 or tx >= pad_x_max or ty >= pad_y_max:
            prev_move = move
            continue
        t_idx = ty * width + tx
        if board[t_idx] == _BOX_ORD or board[t_idx] == _BOX_GOAL_ORD:
            prev_move = move
            continue

        prev_move = -dy, -dx
        board[p_idx] = quick[board[p_idx]]
        board[t_idx] = quick[board[t_idx]]
        rx, ry = px - dx, py - dy
        r_idx = ry * width + rx
        rc = board[r_idx]
        if rc == _BOX_ORD or rc == _BOX_GOAL_ORD:
            board[r_idx] = _GOAL_ORD if rc == _BOX_GOAL_ORD else _FLOOR_ORD
            board[p_idx] = _BOX_GOAL_ORD if board[p_idx] == _GOAL_ORD else _BOX_ORD
        py, px = ty, tx
        p_idx = t_idx

    return board


def generate(
    rng: Random,
    debug: bool = False,
    min_w: int = 6,
    min_h: int = 6,
    max_w: int = 15,
    max_h: int = 10,
    min_boxes: int = 4,
    max_boxes: int = 10,
    max_depth: int = 100,
    path: str = None,
) -> tuple[str, str, dict]:
    """
    Generates a level with the given configuration parameters.

    Parameters:
        rng: Random number generator
        debug: Whether to visualize the generation process
        min_w: Minimum width of the puzzle
        min_h: Minimum height of the puzzle
        max_w: Maximum width of the puzzle
        max_h: Maximum height of the puzzle
        min_boxes: Minimum number of boxes
        max_boxes: Maximum number of boxes
        max_depth: Maximum search depth
        path: Path to save the level file (optional)
    Returns:
        puzzle_string, solution, difficulty
    """

    min_required_boxes = boxes = 0
    while True:
        width = rng.randint(min_w, max_w)
        height = rng.randint(min_h, max_h)
        boxes = num_boxes(width * height, min_boxes, max_boxes, min_w, min_h, max_w, max_h)
        min_required_boxes = boxes // 2

        board = _reverse_walk_board(rng, width, height, boxes)
        out_of_place_boxes = board.count(_BOX_ORD)
        if out_of_place_boxes < min_required_boxes:
            if debug:
                print(f"Not enough boxes out of place, retrying generation... [{out_of_place_boxes}/{boxes}]")
            continue

        grid_str = board.decode("ascii")
        if debug:
            puzzle_str_dbg = (
                "".join(" ".join(chr(c) for c in board[r * width : (r + 1) * width]) + "  \n" for r in range(height))
                + "\n"
            )
            print(puzzle_str_dbg)

        solution, depth = solve_astar_grid(grid_str, height, width, max_depth=max_depth)
        if solution is None:
            continue  # retry generation

        puzzle_str = (
            "".join(" ".join(chr(c) for c in board[r * width : (r + 1) * width]) + "  \n" for r in range(height)) + "\n"
        )

        if path or debug:
            import numpy as np

            grid_array = np.array([list(row) for row in grid_str.splitlines()], dtype="<U1").reshape(height, width)
            if path:
                np.savetxt(path, grid_array, fmt="%s")
            if debug:
                from reasoning_gym.games.contrib.sokoban.src.game import Game

                print(f"solution={solution}")
                game = Game(width=width, height=height)
                game.load_puzzle_matrix(grid_array)
                for step, move in enumerate(solution):
                    print(f"move #{step}: {move}")
                    game.player.update(key=move)
                    game.print_puzzle()

        difficulty = {"width": width, "height": height}
        return puzzle_str, solution, difficulty


if __name__ == "__main__":
    generate(rng=Random(), debug=True)

from collections import defaultdict
from heapq import heappop, heappush

import numpy as np

from reasoning_gym.games.contrib.sokoban.src.utils import can_move, dijkstra_sum, get_state, is_deadlock, is_solved

_INF = 10**9


def _astar_manhattan_str(grid_str: str, height: int, width: int, debug: bool = False, max_depth: int = 100):
    size = height * width
    p_idx = grid_str.find("*")
    if p_idx < 0:
        p_idx = grid_str.find("%")
    if p_idx < 0:
        return None, -1

    goals = []
    off_bxs = []
    top_b = bot_b = left_b = right_b = 0
    top_g = bot_g = left_g = right_g = 0

    top_start, top_end = width + 1, 2 * width - 1
    bot_start, bot_end = width * (height - 2) + 1, width * (height - 2) + width - 1

    for i, ch in enumerate(grid_str):
        if ch == "@":
            off_bxs.append(i)
        elif ch == "X" or ch == "%":
            goals.append(i)
        if top_start <= i < top_end:
            if ch == "@":
                top_b += 1
            elif ch == "X" or ch == "%":
                top_g += 1
        if bot_start <= i < bot_end:
            if ch == "@":
                bot_b += 1
            elif ch == "X" or ch == "%":
                bot_g += 1

    for bx in range(1, height - 1):
        row = bx * width
        c_left = grid_str[row + 1]
        if c_left == "@":
            left_b += 1
        elif c_left == "X" or c_left == "%":
            left_g += 1
        c_right = grid_str[row + width - 2]
        if c_right == "@":
            right_b += 1
        elif c_right == "X" or c_right == "%":
            right_g += 1

    off_bxs_t = tuple(off_bxs)
    boxes_off_goal = len(off_bxs_t)
    if boxes_off_goal == 0:
        return "", 0
    if top_b > top_g or bot_b > bot_g or left_b > left_g or right_b > right_g:
        return None, -1

    # Precompute static corner-deadlock flags, wall-strip masks, 2x2 neighbor triples,
    # and per-cell minimum Manhattan distance to any goal.
    corner_dead = bytearray(size)
    wall_edge = bytearray(size)
    box_nbrs = [None] * size
    for bx in range(1, height - 1):
        row = bx * width
        for by in range(1, width - 1):
            idx = row + by
            we = 0
            if bx == 1:
                we |= 1
            elif bx == height - 2:
                we |= 2
            if by == 1:
                we |= 4
            elif by == width - 2:
                we |= 8
            wall_edge[idx] = we
            if (
                (grid_str[idx - 1] == "+" and grid_str[idx - width] == "+")
                or (grid_str[idx + 1] == "+" and grid_str[idx + width] == "+")
                or (grid_str[idx + 1] == "+" and grid_str[idx - width] == "+")
                or (grid_str[idx - 1] == "+" and grid_str[idx + width] == "+")
            ):
                corner_dead[idx] = 1
            box_nbrs[idx] = (
                (idx - 1, idx - width, idx - width - 1),
                (idx + 1, idx - width, idx - width + 1),
                (idx - 1, idx + width - 1, idx + width),
                (idx + 1, idx + width + 1, idx + width),
            )

    goal_coords = tuple(divmod(g, width) for g in goals)
    cell_min_goal = [0] * size
    for bx in range(1, height - 1):
        row = bx * width
        for by in range(1, width - 1):
            best = _INF
            for gx, gy in goal_coords:
                d = abs(bx - gx) + abs(by - gy)
                if d < best:
                    best = d
            cell_min_goal[row + by] = best

    init_px, init_py = divmod(p_idx, width)
    init_b_sum = 0
    init_p_best = _INF
    for b in off_bxs_t:
        init_b_sum += cell_min_goal[b]
        pd = abs(b // width - init_px) + abs(b % width - init_py)
        if pd < init_p_best:
            init_p_best = pd
    init_b_cost = boxes_off_goal * size + init_b_sum
    init_h = init_b_cost + init_p_best

    # Heap entry:
    # (f_val, h_val, state, pos, off_bxs, b_cost, off_g, tb, bb, lb, rb, tg, bg, lg, rg, depth, path)
    heap = [
        (
            0,
            init_h,
            grid_str,
            p_idx,
            off_bxs_t,
            init_b_cost,
            boxes_off_goal,
            top_b,
            bot_b,
            left_b,
            right_b,
            top_g,
            bot_g,
            left_g,
            right_g,
            0,
            "",
        )
    ]
    seen = set()
    best_f = {grid_str: 0}
    moves = ((width, "D"), (-width, "U"), (-1, "L"), (1, "R"))
    heappop_local = heappop
    heappush_local = heappush
    solid_chars = "+@$"
    depth = 0

    while heap:
        (
            _,
            _,
            state,
            pos,
            bxs,
            b_cost,
            off_g,
            tb,
            bb,
            lb,
            rb,
            tg,
            bg,
            lg,
            rg,
            depth,
            path,
        ) = heappop_local(heap)
        if state in seen:
            continue
        seen.add(state)

        px, py = divmod(pos, width)
        next_depth = depth + 1

        for delta, dch in moves:
            t_idx = pos + delta
            tc = state[t_idx]
            if tc == "+":
                continue

            if tc == "-" or tc == "X":
                c_new = "-" if state[pos] == "*" else "X"
                t_new = "*" if tc == "-" else "%"
                if pos < t_idx:
                    new_state = state[:pos] + c_new + state[pos + 1 : t_idx] + t_new + state[t_idx + 1 :]
                else:
                    new_state = state[:t_idx] + t_new + state[t_idx + 1 : pos] + c_new + state[pos + 1 :]
                if new_state in seen:
                    continue

                npx, npy = divmod(t_idx, width)
                p_best = _INF
                for b in bxs:
                    pd = abs(b // width - npx) + abs(b % width - npy)
                    if pd < p_best:
                        p_best = pd
                nh = b_cost + p_best
                nf = nh + 3
                if nf < best_f.get(new_state, _INF):
                    best_f[new_state] = nf
                    npath = path + dch
                    heappush_local(
                        heap,
                        (
                            nf,
                            nh,
                            new_state,
                            t_idx,
                            bxs,
                            b_cost,
                            off_g,
                            tb,
                            bb,
                            lb,
                            rb,
                            tg,
                            bg,
                            lg,
                            rg,
                            next_depth,
                            npath,
                        ),
                    )
                    if debug:
                        print(f"[A*] Solution Depth: {next_depth}\n{npath}", 20)
            else:
                if delta == width:
                    if px + 2 >= height:
                        continue
                elif delta == -width:
                    if px < 2:
                        continue
                elif delta == -1:
                    if py < 2:
                        continue
                else:
                    if py + 2 >= width:
                        continue

                bt_idx = t_idx + delta
                bc = state[bt_idx]
                if bc != "-" and bc != "X":
                    continue

                # O(1) incremental corner + 2x2 freeze deadlock detection
                if bc == "-":
                    if corner_dead[bt_idx]:
                        continue
                    b_nbrs = box_nbrs[bt_idx]
                    if b_nbrs is not None:
                        n0, n1, n2 = b_nbrs[0]
                        if (
                            n0 != t_idx
                            and n1 != t_idx
                            and n2 != t_idx
                            and state[n0] in solid_chars
                            and state[n1] in solid_chars
                            and state[n2] in solid_chars
                        ):
                            continue
                        n0, n1, n2 = b_nbrs[1]
                        if (
                            n0 != t_idx
                            and n1 != t_idx
                            and n2 != t_idx
                            and state[n0] in solid_chars
                            and state[n1] in solid_chars
                            and state[n2] in solid_chars
                        ):
                            continue
                        n0, n1, n2 = b_nbrs[2]
                        if (
                            n0 != t_idx
                            and n1 != t_idx
                            and n2 != t_idx
                            and state[n0] in solid_chars
                            and state[n1] in solid_chars
                            and state[n2] in solid_chars
                        ):
                            continue
                        n0, n1, n2 = b_nbrs[3]
                        if (
                            n0 != t_idx
                            and n1 != t_idx
                            and n2 != t_idx
                            and state[n0] in solid_chars
                            and state[n1] in solid_chars
                            and state[n2] in solid_chars
                        ):
                            continue
                else:
                    b_nbrs = box_nbrs[bt_idx]
                    if b_nbrs is not None:
                        n0, n1, n2 = b_nbrs[0]
                        if (
                            n0 != t_idx
                            and n1 != t_idx
                            and n2 != t_idx
                            and state[n0] in solid_chars
                            and state[n1] in solid_chars
                            and state[n2] in solid_chars
                            and (state[n0] == "@" or state[n1] == "@" or state[n2] == "@")
                        ):
                            continue
                        n0, n1, n2 = b_nbrs[1]
                        if (
                            n0 != t_idx
                            and n1 != t_idx
                            and n2 != t_idx
                            and state[n0] in solid_chars
                            and state[n1] in solid_chars
                            and state[n2] in solid_chars
                            and (state[n0] == "@" or state[n1] == "@" or state[n2] == "@")
                        ):
                            continue
                        n0, n1, n2 = b_nbrs[2]
                        if (
                            n0 != t_idx
                            and n1 != t_idx
                            and n2 != t_idx
                            and state[n0] in solid_chars
                            and state[n1] in solid_chars
                            and state[n2] in solid_chars
                            and (state[n0] == "@" or state[n1] == "@" or state[n2] == "@")
                        ):
                            continue
                        n0, n1, n2 = b_nbrs[3]
                        if (
                            n0 != t_idx
                            and n1 != t_idx
                            and n2 != t_idx
                            and state[n0] in solid_chars
                            and state[n1] in solid_chars
                            and state[n2] in solid_chars
                            and (state[n0] == "@" or state[n1] == "@" or state[n2] == "@")
                        ):
                            continue

                # O(1) incremental wall-strip box/goal balance deadlock detection
                ntb, nbb, nlb, nrb = tb, bb, lb, rb
                ntg, nbg, nlg, nrg = tg, bg, lg, rg
                we_t = wall_edge[t_idx]
                if we_t:
                    if tc == "@":
                        if we_t & 1:
                            ntb -= 1
                        if we_t & 2:
                            nbb -= 1
                        if we_t & 4:
                            nlb -= 1
                        if we_t & 8:
                            nrb -= 1
                    else:
                        if we_t & 1:
                            ntg += 1
                        if we_t & 2:
                            nbg += 1
                        if we_t & 4:
                            nlg += 1
                        if we_t & 8:
                            nrg += 1

                we = wall_edge[bt_idx]
                if we:
                    if bc == "-":
                        if we & 1:
                            ntb += 1
                            if ntb > ntg:
                                continue
                        if we & 2:
                            nbb += 1
                            if nbb > nbg:
                                continue
                        if we & 4:
                            nlb += 1
                            if nlb > nlg:
                                continue
                        if we & 8:
                            nrb += 1
                            if nrb > nrg:
                                continue
                    else:
                        if we & 1:
                            ntg -= 1
                        if we & 2:
                            nbg -= 1
                        if we & 4:
                            nlg -= 1
                        if we & 8:
                            nrg -= 1
                        if ntb > ntg or nbb > nbg or nlb > nlg or nrb > nrg:
                            continue

                new_off_g = off_g + (-1 if bc == "X" else 0) + (1 if tc == "$" else 0)
                npath = path + dch
                if new_off_g == 0:
                    if debug:
                        print(f"[A*] Solution Found!\n{npath}", 20)
                    return npath, next_depth

                c_new = "-" if state[pos] == "*" else "X"
                t_new = "*" if tc == "@" else "%"
                bt_new = "@" if bc == "-" else "$"
                lst = list(state)
                lst[pos] = c_new
                lst[t_idx] = t_new
                lst[bt_idx] = bt_new
                new_state = "".join(lst)
                if new_state in seen:
                    continue

                if tc == "@":
                    if bc == "-":
                        new_bxs = tuple(bt_idx if b == t_idx else b for b in bxs)
                        new_b_cost = b_cost + cell_min_goal[bt_idx] - cell_min_goal[t_idx]
                    else:
                        new_bxs = tuple(b for b in bxs if b != t_idx)
                        new_b_cost = b_cost - size - cell_min_goal[t_idx]
                else:
                    if bc == "-":
                        new_bxs = bxs + (bt_idx,)
                        new_b_cost = b_cost + size + cell_min_goal[bt_idx]
                    else:
                        new_bxs = bxs
                        new_b_cost = b_cost

                npx, npy = divmod(t_idx, width)
                p_best = _INF
                for b in new_bxs:
                    pd = abs(b // width - npx) + abs(b % width - npy)
                    if pd < p_best:
                        p_best = pd
                nh = new_b_cost + (p_best if new_bxs else 0)
                mc = 0 if bc == "X" else 2
                nf = nh + mc
                if nf < best_f.get(new_state, _INF):
                    best_f[new_state] = nf
                    heappush_local(
                        heap,
                        (
                            nf,
                            nh,
                            new_state,
                            t_idx,
                            new_bxs,
                            new_b_cost,
                            new_off_g,
                            ntb,
                            nbb,
                            nlb,
                            nrb,
                            ntg,
                            nbg,
                            nlg,
                            nrg,
                            next_depth,
                            npath,
                        ),
                    )
                    if debug:
                        print(f"[A*] Solution Depth: {next_depth}\n{npath}", 20)

        if depth > max_depth:
            break

    if debug:
        print(f"[A*] Solution Not Found!\nDepth {depth + 1}", 20)

    return None, -1 if not heap else depth + 1


def _matrix_to_grid_str(matrix) -> tuple[str, int, int]:
    if hasattr(matrix, "tobytes") and hasattr(matrix, "shape"):
        height, width = matrix.shape
        return get_state(matrix), height, width
    height = len(matrix)
    width = len(matrix[0]) if height else 0
    return "".join("".join(row) for row in matrix), height, width


def astar(matrix, player_pos, debug: bool = False, heuristic: str = "manhattan", max_depth: int = 100):
    if heuristic == "manhattan":
        grid_str, height, width = _matrix_to_grid_str(matrix)
        return _astar_manhattan_str(grid_str, height, width, debug=debug, max_depth=max_depth)

    heur = "[Dijkstra]"
    shape = matrix.shape
    initial_state = get_state(matrix)
    distances = defaultdict(lambda: [])
    curr_cost = dijkstra_sum(initial_state, player_pos, shape, distances)
    seen = {None}
    heap = []
    heappush(heap, (0, curr_cost, initial_state, player_pos, 0, ""))
    moves = [(1, 0), (-1, 0), (0, -1), (0, 1)]
    direction = {
        (1, 0): "D",
        (-1, 0): "U",
        (0, -1): "L",
        (0, 1): "R",
    }
    depth = 0
    while heap:
        _, curr_cost, state, pos, depth, path = heappop(heap)
        if state in seen:
            continue
        seen.add(state)
        for move in moves:
            new_state, move_cost = can_move(state, shape, pos, move)
            if new_state is None or new_state in seen or is_deadlock(new_state, shape):
                continue
            new_pos = pos[0] + move[0], pos[1] + move[1]
            new_cost = dijkstra_sum(new_state, new_pos, shape, distances)
            if new_cost == float("inf"):
                continue
            npath = path + direction[move]
            heappush(
                heap,
                (
                    move_cost + curr_cost,
                    new_cost,
                    new_state,
                    new_pos,
                    depth + 1,
                    npath,
                ),
            )
            if is_solved(new_state):
                if debug:
                    print(f"{heur} Solution Found!\n{npath}", 20)
                return npath, depth + 1
            if debug:
                print(f"{heur} Solution Depth: {depth + 1}\n{npath}", 20)

        if depth > max_depth:
            break

    if debug:
        print(f"{heur} Solution Not Found!\nDepth {depth + 1}", 20)

    return None, -1 if not heap else depth + 1


def solve_astar_grid(grid_str: str, height: int, width: int, visualizer: bool = False, max_depth: int = 100):
    return _astar_manhattan_str(grid_str, height, width, debug=visualizer, max_depth=max_depth)


def solve_astar(puzzle, visualizer: bool = False, heuristic: str = "manhattan", max_depth: int = 100):
    if heuristic == "manhattan":
        grid_str, height, width = _matrix_to_grid_str(puzzle)
        return _astar_manhattan_str(grid_str, height, width, debug=visualizer, max_depth=max_depth)
    matrix = puzzle
    where = np.where((matrix == "*") | (matrix == "%"))
    player_pos = where[0][0], where[1][0]
    return astar(matrix, player_pos, debug=visualizer, heuristic=heuristic, max_depth=max_depth)

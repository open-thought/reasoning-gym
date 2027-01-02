from collections import deque

import numpy as np


def print_state(state, shape):
    if not state:
        return
    m, n = shape
    matrix = np.array(list(state)).reshape(m, n)
    print(matrix)


def find_boxes_and_goals(state, shape):
    _, width = shape
    boxes, goals, boxes_on_goal = [], [], []
    for pos, char in enumerate(state):
        if char == "@":
            boxes.append((pos // width, pos % width))
        elif char in "X%":
            goals.append((pos // width, pos % width))
        elif char == "$":
            boxes_on_goal.append((pos // width, pos % width))
    return boxes, goals, boxes_on_goal


def get_state(matrix):
    raw = matrix.tobytes().decode("utf-8")
    return raw.replace("\x00", "") if "\x00" in raw else raw


def is_solved(state):
    return "@" not in state


def manhattan_sum(state, player_pos, shape):
    height, width = shape
    player_x, player_y = player_pos
    boxes = []
    goals = []
    for pos, char in enumerate(state):
        if char == "@":
            boxes.append((pos // width, pos % width))
        elif char == "X" or char == "%":
            goals.append((pos // width, pos % width))
    boxes_cost = len(boxes) * height * width
    if not boxes:
        return boxes_cost
    for box_x, box_y in boxes:
        best = None
        for goal_x, goal_y in goals:
            d = abs(box_x - goal_x) + abs(box_y - goal_y)
            if best is None or d < best:
                best = d
        boxes_cost += best
    player_cost = min(abs(box_x - player_x) + abs(box_y - player_y) for box_x, box_y in boxes)
    return boxes_cost + player_cost


def dijkstra(state, shape, box_pos=None, player_pos=None):
    height, width = shape
    inf = float("inf")
    dijk = np.full((height, width), inf, dtype=float)
    start = box_pos or player_pos
    dijk[start] = 0
    obstacles = "+" if player_pos else "+@$"
    q = deque([(0, start[0], start[1])])
    h_lim = height - 1
    w_lim = width - 1
    while q:
        dist, cx, cy = q.popleft()
        nd = dist + 1
        nx = cx + 1
        if nx < h_lim and nd < dijk[nx, cy] and state[nx * width + cy] not in obstacles:
            dijk[nx, cy] = nd
            q.append((nd, nx, cy))
        nx = cx - 1
        if nx > 0 and nd < dijk[nx, cy] and state[nx * width + cy] not in obstacles:
            dijk[nx, cy] = nd
            q.append((nd, nx, cy))
        ny = cy + 1
        if ny < w_lim and nd < dijk[cx, ny] and state[cx * width + ny] not in obstacles:
            dijk[cx, ny] = nd
            q.append((nd, cx, ny))
        ny = cy - 1
        if ny > 0 and nd < dijk[cx, ny] and state[cx * width + ny] not in obstacles:
            dijk[cx, ny] = nd
            q.append((nd, cx, ny))
    return dijk


def dijkstra_sum(state, player_pos, shape, distances):
    height, width = shape
    boxes, goals, boxes_on_goal = find_boxes_and_goals(state, shape)
    boxes_cost = len(boxes) * height * width
    player_cost = 0
    for box in boxes + boxes_on_goal:
        distances[box] = dijkstra(state, shape, box)
    distances[player_pos] = dijkstra(state, shape, player_pos=player_pos)
    for box in boxes:
        boxes_cost += min(distances[box][goal] for goal in goals)
    player_cost = min(distances[player_pos][box] for box in boxes) if boxes else 0
    return boxes_cost + player_cost


def is_deadlock(state, shape):
    height, width = shape
    if not state or len(state) != height * width:
        return False
    boxes = []
    top_b = top_g = bot_b = bot_g = left_b = left_g = right_b = right_g = 0
    top_start, top_end = width + 1, 2 * width - 1
    bot_start, bot_end = width * (height - 2) + 1, width * (height - 2) + width - 1
    for i, ch in enumerate(state):
        if ch == "@":
            boxes.append(i)
            if top_start <= i < top_end:
                top_b += 1
            if bot_start <= i < bot_end:
                bot_b += 1
        elif ch == "X" or ch == "%":
            if top_start <= i < top_end:
                top_g += 1
            if bot_start <= i < bot_end:
                bot_g += 1
    if top_b > top_g or bot_b > bot_g:
        return True

    for row in range(width + 1, width * (height - 1) + 1, width):
        cl = state[row]
        if cl == "@":
            left_b += 1
        elif cl == "X" or cl == "%":
            left_g += 1
        cr = state[row + width - 3]
        if cr == "@":
            right_b += 1
        elif cr == "X" or cr == "%":
            right_g += 1
    if left_b > left_g or right_b > right_g:
        return True

    solid = "+@$"
    for box in boxes:  # corner deadlock
        if (
            (state[box - 1] == "+" and state[box - width] == "+")
            or (state[box + 1] == "+" and state[box + width] == "+")
            or (state[box + 1] == "+" and state[box - width] == "+")
            or (state[box - 1] == "+" and state[box + width] == "+")
        ):
            return True

    for box in boxes:  # double box deadlock
        for d0, d1, d2 in (
            (-1, -width, -width - 1),
            (1, -width, -width + 1),
            (-1, width - 1, width),
            (1, width + 1, width),
        ):
            c0 = state[box + d0]
            if c0 not in solid:
                continue
            c1 = state[box + d1]
            if c1 not in solid:
                continue
            c2 = state[box + d2]
            if c2 in solid:
                return True
    return False


def can_move(state, shape, player_pos, move):
    x, y = player_pos
    _, width = shape
    move_cost = 0
    target1d = (x + move[0]) * width + (y + move[1])
    tc = state[target1d]
    if tc == "+":
        return None, move_cost
    curr1d = x * width + y
    if tc == "-" or tc == "X":
        c_new = "-" if state[curr1d] == "*" else "X"
        t_new = "*" if tc == "-" else "%"
        if curr1d < target1d:
            new_state = state[:curr1d] + c_new + state[curr1d + 1 : target1d] + t_new + state[target1d + 1 :]
        else:
            new_state = state[:target1d] + t_new + state[target1d + 1 : curr1d] + c_new + state[curr1d + 1 :]
        return new_state, 3
    if tc == "@" or tc == "$":
        boxtarget1d = (x + move[0] * 2) * width + (y + move[1] * 2)
        bc = state[boxtarget1d]
        if bc == "+" or bc == "@" or bc == "$":
            return None, move_cost
        if bc == "-" or bc == "X":
            bt_new = "@" if bc == "-" else "$"
            t_new = "*" if tc == "@" else "%"
            c_new = "-" if state[curr1d] == "*" else "X"
            lst = list(state)
            lst[curr1d] = c_new
            lst[target1d] = t_new
            lst[boxtarget1d] = bt_new
            return "".join(lst), (0 if bt_new == "$" else 2)
    return state, move_cost

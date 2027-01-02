import json
import math
from array import array
from dataclasses import dataclass
from functools import reduce
from random import Random
from typing import Any, Optional

from ..coaching import BaseCurriculum, ScalarAttributeDefinition
from ..factory import ProceduralDataset, register_dataset

DATASET_NAME = "jugs"

# Use a single dense array('I') for combined visited+parent tracking when the table fits
# in L1 data cache (<= 32 KiB), a dense bytearray visited filter with array('I') parent
# table when it fits in L2 cache (<= 65536 states), and sets/dicts for larger state spaces.
_SINGLE_ARR_LIMIT = 8192
_DENSE_VISITED_LIMIT = 65536


def _reconstruct_moves_3(goal_sid: int, final_code: int, parent: Any) -> list[str]:
    """Backtrack packed (parent_sid << 4) | (move_code + 1) entries for a 3-jug solution."""
    moves: list[str] = []

    def _append_code(code: int) -> None:
        if code < 3:
            moves.append(f"fill {chr(65 + code)}")
        elif code < 6:
            moves.append(f"empty {chr(62 + code)}")
        else:
            p = code - 6
            if p < 2:
                src, dst = 0, p + 1
            elif p < 4:
                src, dst = 1, 0 if p == 2 else 2
            else:
                src, dst = 2, p - 4
            moves.append(f"pour {chr(65 + src)}->{chr(65 + dst)}")

    _append_code(final_code)
    sid = goal_sid
    while sid:
        entry = parent[sid]
        _append_code((entry & 15) - 1)
        sid = entry >> 4
    moves.reverse()
    return moves


def _solve_jug_3(c0: int, c1: int, c2: int, target: int) -> tuple[Optional[int], list[str]]:
    """Unrolled mixed-radix integer BFS returning (min_moves, shortest_moves) for 3 jugs."""
    s1 = c2 + 1
    s0 = (c1 + 1) * s1
    total = (c0 + 1) * s0
    use_index = total <= _DENSE_VISITED_LIMIT
    if total <= _SINGLE_ARR_LIMIT:
        parent: Any = array("I", [0]) * total
        parent[0] = 1
        visited: Any = parent
    elif use_index:
        visited = bytearray(total)
        visited[0] = 1
        parent = array("I", [0]) * total
    else:
        visited = {0}
        parent = {0: 0}

    frontier: list[int] = []
    append = frontier.append
    if c0:
        sid = c0 * s0
        if c0 == target:
            return 1, ["fill A"]
        if use_index:
            visited[sid] = 1
        else:
            visited.add(sid)
        parent[sid] = 1
        append(sid)
    if c1:
        sid = c1 * s1
        if c1 == target:
            return 1, ["fill B"]
        if (not visited[sid]) if use_index else (sid not in visited):
            if use_index:
                visited[sid] = 1
            else:
                visited.add(sid)
            parent[sid] = 2
            append(sid)
    if c2:
        sid = c2
        if c2 == target:
            return 1, ["fill C"]
        if (not visited[sid]) if use_index else (sid not in visited):
            if use_index:
                visited[sid] = 1
            else:
                visited.add(sid)
            parent[sid] = 3
            append(sid)

    moves = 1
    while frontier:
        moves += 1
        next_frontier: list[int] = []
        append = next_frontier.append
        if use_index:
            for sid in frontier:
                base = sid << 4
                w0 = sid // s0
                rem = sid - w0 * s0
                w1 = rem // s1
                w2 = rem - w1 * s1

                # Jug 0: fill+1=1, empty+1=4, 0->1+1=7, 0->2+1=8
                if w0 != c0:
                    if c0 == target:
                        return moves, _reconstruct_moves_3(sid, 0, parent)
                    ns = sid + (c0 - w0) * s0
                    if not visited[ns]:
                        visited[ns] = 1
                        parent[ns] = base | 1
                        append(ns)
                if w0:
                    ns = sid - w0 * s0
                    if not visited[ns]:
                        visited[ns] = 1
                        parent[ns] = base | 4
                        append(ns)
                    if w1 != c1:
                        amt = w0 if w0 < c1 - w1 else c1 - w1
                        if w0 - amt == target or w1 + amt == target:
                            return moves, _reconstruct_moves_3(sid, 6, parent)
                        ns = sid - amt * s0 + amt * s1
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 7
                            append(ns)
                    if w2 != c2:
                        amt = w0 if w0 < c2 - w2 else c2 - w2
                        if w0 - amt == target or w2 + amt == target:
                            return moves, _reconstruct_moves_3(sid, 7, parent)
                        ns = sid - amt * s0 + amt
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 8
                            append(ns)

                # Jug 1: fill+1=2, empty+1=5, 1->0+1=9, 1->2+1=10
                if w1 != c1:
                    if c1 == target:
                        return moves, _reconstruct_moves_3(sid, 1, parent)
                    ns = sid + (c1 - w1) * s1
                    if not visited[ns]:
                        visited[ns] = 1
                        parent[ns] = base | 2
                        append(ns)
                if w1:
                    ns = sid - w1 * s1
                    if not visited[ns]:
                        visited[ns] = 1
                        parent[ns] = base | 5
                        append(ns)
                    if w0 != c0:
                        amt = w1 if w1 < c0 - w0 else c0 - w0
                        if w1 - amt == target or w0 + amt == target:
                            return moves, _reconstruct_moves_3(sid, 8, parent)
                        ns = sid - amt * s1 + amt * s0
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 9
                            append(ns)
                    if w2 != c2:
                        amt = w1 if w1 < c2 - w2 else c2 - w2
                        if w1 - amt == target or w2 + amt == target:
                            return moves, _reconstruct_moves_3(sid, 9, parent)
                        ns = sid - amt * s1 + amt
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 10
                            append(ns)

                # Jug 2: fill+1=3, empty+1=6, 2->0+1=11, 2->1+1=12
                if w2 != c2:
                    if c2 == target:
                        return moves, _reconstruct_moves_3(sid, 2, parent)
                    ns = sid + (c2 - w2)
                    if not visited[ns]:
                        visited[ns] = 1
                        parent[ns] = base | 3
                        append(ns)
                if w2:
                    ns = sid - w2
                    if not visited[ns]:
                        visited[ns] = 1
                        parent[ns] = base | 6
                        append(ns)
                    if w0 != c0:
                        amt = w2 if w2 < c0 - w0 else c0 - w0
                        if w2 - amt == target or w0 + amt == target:
                            return moves, _reconstruct_moves_3(sid, 10, parent)
                        ns = sid - amt + amt * s0
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 11
                            append(ns)
                    if w1 != c1:
                        amt = w2 if w2 < c1 - w1 else c1 - w1
                        if w2 - amt == target or w1 + amt == target:
                            return moves, _reconstruct_moves_3(sid, 11, parent)
                        ns = sid - amt + amt * s1
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 12
                            append(ns)
        else:
            jugs = ((c0, s0), (c1, s1), (c2, 1))
            for sid in frontier:
                base = sid << 4
                w0 = sid // s0
                rem = sid - w0 * s0
                w1 = rem // s1
                w2 = rem - w1 * s1
                ws = (w0, w1, w2)
                for i, (wi, (ci, si)) in enumerate(zip(ws, jugs)):
                    if wi != ci:
                        if ci == target:
                            return moves, _reconstruct_moves_3(sid, i, parent)
                        ns = sid + (ci - wi) * si
                        if ns not in visited:
                            visited.add(ns)
                            parent[ns] = base | (i + 1)
                            append(ns)
                    if wi:
                        ns = sid - wi * si
                        if ns not in visited:
                            visited.add(ns)
                            parent[ns] = base | (4 + i)
                            append(ns)
                        for j, (wj, (cj, sj)) in enumerate(zip(ws, jugs)):
                            if i != j and wj != cj:
                                amt = wi if wi < cj - wj else cj - wj
                                if wi - amt == target or wj + amt == target:
                                    return moves, _reconstruct_moves_3(sid, 6 + i * 2 + j, parent)
                                ns = sid - amt * si + amt * sj
                                if ns not in visited:
                                    visited.add(ns)
                                    parent[ns] = base | (7 + i * 2 + j)
                                    append(ns)
        frontier = next_frontier

    return None, ["No solution"]


def _reconstruct_moves_4(goal_sid: int, final_code: int, parent: Any) -> list[str]:
    """Backtrack packed (parent_sid << 5) | (move_code + 1) entries for a 4-jug solution."""
    moves: list[str] = []

    def _append_code(code: int) -> None:
        if code < 4:
            moves.append(f"fill {chr(65 + code)}")
        elif code < 8:
            moves.append(f"empty {chr(61 + code)}")
        else:
            p = code - 8
            moves.append(f"pour {chr(65 + p // 4)}->{chr(65 + p % 4)}")

    _append_code(final_code)
    sid = goal_sid
    while sid:
        entry = parent[sid]
        _append_code((entry & 31) - 1)
        sid = entry >> 5
    moves.reverse()
    return moves


def _solve_jug_4(c0: int, c1: int, c2: int, c3: int, target: int) -> tuple[Optional[int], list[str]]:
    """Unrolled mixed-radix integer BFS returning (min_moves, shortest_moves) for 4 jugs."""
    s2 = c3 + 1
    s1 = (c2 + 1) * s2
    s0 = (c1 + 1) * s1
    total = (c0 + 1) * s0
    use_index = total <= _DENSE_VISITED_LIMIT
    if total <= _SINGLE_ARR_LIMIT:
        parent: Any = array("I", [0]) * total
        parent[0] = 1
        visited: Any = parent
    elif use_index:
        visited = bytearray(total)
        visited[0] = 1
        parent = array("I", [0]) * total
    else:
        visited = {0}
        parent = {0: 0}

    caps = (c0, c1, c2, c3)
    strides = (s0, s1, s2, 1)
    frontier: list[int] = []
    append = frontier.append
    for i in range(4):
        ci = caps[i]
        if ci:
            sid = ci * strides[i]
            if ci == target:
                return 1, [f"fill {chr(65 + i)}"]
            if use_index:
                if not visited[sid]:
                    visited[sid] = 1
                    parent[sid] = i + 1
                    append(sid)
            else:
                if sid not in visited:
                    visited.add(sid)
                    parent[sid] = i + 1
                    append(sid)

    moves = 1
    while frontier:
        moves += 1
        next_frontier: list[int] = []
        append = next_frontier.append
        if use_index:
            for sid in frontier:
                base = sid << 5
                w0 = sid // s0
                rem = sid - w0 * s0
                w1 = rem // s1
                rem -= w1 * s1
                w2 = rem // s2
                w3 = rem - w2 * s2

                # Jug 0: fill+1=1, empty+1=5, 0->1+1=10, 0->2+1=11, 0->3+1=12
                if w0 != c0:
                    if c0 == target:
                        return moves, _reconstruct_moves_4(sid, 0, parent)
                    ns = sid + (c0 - w0) * s0
                    if not visited[ns]:
                        visited[ns] = 1
                        parent[ns] = base | 1
                        append(ns)
                if w0:
                    ns = sid - w0 * s0
                    if not visited[ns]:
                        visited[ns] = 1
                        parent[ns] = base | 5
                        append(ns)
                    if w1 != c1:
                        amt = w0 if w0 < c1 - w1 else c1 - w1
                        if w0 - amt == target or w1 + amt == target:
                            return moves, _reconstruct_moves_4(sid, 9, parent)
                        ns = sid - amt * s0 + amt * s1
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 10
                            append(ns)
                    if w2 != c2:
                        amt = w0 if w0 < c2 - w2 else c2 - w2
                        if w0 - amt == target or w2 + amt == target:
                            return moves, _reconstruct_moves_4(sid, 10, parent)
                        ns = sid - amt * s0 + amt * s2
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 11
                            append(ns)
                    if w3 != c3:
                        amt = w0 if w0 < c3 - w3 else c3 - w3
                        if w0 - amt == target or w3 + amt == target:
                            return moves, _reconstruct_moves_4(sid, 11, parent)
                        ns = sid - amt * s0 + amt
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 12
                            append(ns)

                # Jug 1: fill+1=2, empty+1=6, 1->0+1=13, 1->2+1=15, 1->3+1=16
                if w1 != c1:
                    if c1 == target:
                        return moves, _reconstruct_moves_4(sid, 1, parent)
                    ns = sid + (c1 - w1) * s1
                    if not visited[ns]:
                        visited[ns] = 1
                        parent[ns] = base | 2
                        append(ns)
                if w1:
                    ns = sid - w1 * s1
                    if not visited[ns]:
                        visited[ns] = 1
                        parent[ns] = base | 6
                        append(ns)
                    if w0 != c0:
                        amt = w1 if w1 < c0 - w0 else c0 - w0
                        if w1 - amt == target or w0 + amt == target:
                            return moves, _reconstruct_moves_4(sid, 12, parent)
                        ns = sid - amt * s1 + amt * s0
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 13
                            append(ns)
                    if w2 != c2:
                        amt = w1 if w1 < c2 - w2 else c2 - w2
                        if w1 - amt == target or w2 + amt == target:
                            return moves, _reconstruct_moves_4(sid, 14, parent)
                        ns = sid - amt * s1 + amt * s2
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 15
                            append(ns)
                    if w3 != c3:
                        amt = w1 if w1 < c3 - w3 else c3 - w3
                        if w1 - amt == target or w3 + amt == target:
                            return moves, _reconstruct_moves_4(sid, 15, parent)
                        ns = sid - amt * s1 + amt
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 16
                            append(ns)

                # Jug 2: fill+1=3, empty+1=7, 2->0+1=17, 2->1+1=18, 2->3+1=20
                if w2 != c2:
                    if c2 == target:
                        return moves, _reconstruct_moves_4(sid, 2, parent)
                    ns = sid + (c2 - w2) * s2
                    if not visited[ns]:
                        visited[ns] = 1
                        parent[ns] = base | 3
                        append(ns)
                if w2:
                    ns = sid - w2 * s2
                    if not visited[ns]:
                        visited[ns] = 1
                        parent[ns] = base | 7
                        append(ns)
                    if w0 != c0:
                        amt = w2 if w2 < c0 - w0 else c0 - w0
                        if w2 - amt == target or w0 + amt == target:
                            return moves, _reconstruct_moves_4(sid, 16, parent)
                        ns = sid - amt * s2 + amt * s0
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 17
                            append(ns)
                    if w1 != c1:
                        amt = w2 if w2 < c1 - w1 else c1 - w1
                        if w2 - amt == target or w1 + amt == target:
                            return moves, _reconstruct_moves_4(sid, 17, parent)
                        ns = sid - amt * s2 + amt * s1
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 18
                            append(ns)
                    if w3 != c3:
                        amt = w2 if w2 < c3 - w3 else c3 - w3
                        if w2 - amt == target or w3 + amt == target:
                            return moves, _reconstruct_moves_4(sid, 19, parent)
                        ns = sid - amt * s2 + amt
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 20
                            append(ns)

                # Jug 3: fill+1=4, empty+1=8, 3->0+1=21, 3->1+1=22, 3->2+1=23
                if w3 != c3:
                    if c3 == target:
                        return moves, _reconstruct_moves_4(sid, 3, parent)
                    ns = sid + (c3 - w3)
                    if not visited[ns]:
                        visited[ns] = 1
                        parent[ns] = base | 4
                        append(ns)
                if w3:
                    ns = sid - w3
                    if not visited[ns]:
                        visited[ns] = 1
                        parent[ns] = base | 8
                        append(ns)
                    if w0 != c0:
                        amt = w3 if w3 < c0 - w0 else c0 - w0
                        if w3 - amt == target or w0 + amt == target:
                            return moves, _reconstruct_moves_4(sid, 20, parent)
                        ns = sid - amt + amt * s0
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 21
                            append(ns)
                    if w1 != c1:
                        amt = w3 if w3 < c1 - w1 else c1 - w1
                        if w3 - amt == target or w1 + amt == target:
                            return moves, _reconstruct_moves_4(sid, 21, parent)
                        ns = sid - amt + amt * s1
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 22
                            append(ns)
                    if w2 != c2:
                        amt = w3 if w3 < c2 - w2 else c2 - w2
                        if w3 - amt == target or w2 + amt == target:
                            return moves, _reconstruct_moves_4(sid, 22, parent)
                        ns = sid - amt + amt * s2
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | 23
                            append(ns)
        else:
            for sid in frontier:
                base = sid << 5
                w0 = sid // s0
                rem = sid - w0 * s0
                w1 = rem // s1
                rem -= w1 * s1
                w2 = rem // s2
                w3 = rem - w2 * s2
                ws = (w0, w1, w2, w3)
                for i in range(4):
                    wi = ws[i]
                    ci = caps[i]
                    si = strides[i]
                    if wi != ci:
                        if ci == target:
                            return moves, _reconstruct_moves_4(sid, i, parent)
                        ns = sid + (ci - wi) * si
                        if ns not in visited:
                            visited.add(ns)
                            parent[ns] = base | (i + 1)
                            append(ns)
                    if wi:
                        ns = sid - wi * si
                        if ns not in visited:
                            visited.add(ns)
                            parent[ns] = base | (5 + i)
                            append(ns)
                        for j in range(4):
                            if j != i:
                                wj = ws[j]
                                cj = caps[j]
                                if wj != cj:
                                    rem_j = cj - wj
                                    amt = wi if wi < rem_j else rem_j
                                    if wi - amt == target or wj + amt == target:
                                        return moves, _reconstruct_moves_4(sid, 8 + i * 4 + j, parent)
                                    ns = sid - amt * si + amt * strides[j]
                                    if ns not in visited:
                                        visited.add(ns)
                                        parent[ns] = base | (9 + i * 4 + j)
                                        append(ns)
        frontier = next_frontier

    return None, ["No solution"]


def _reconstruct_moves_general(
    goal_sid: int, final_code: int, parent: Any, n: int, code_bits: int, code_mask: int, pour_offset: int
) -> list[str]:
    """Backtrack packed (parent_sid << code_bits) | move_code entries for an n-jug solution."""
    moves: list[str] = []

    def _append_code(code: int) -> None:
        if code < n:
            moves.append(f"fill {chr(65 + code)}")
        elif code < pour_offset:
            moves.append(f"empty {chr(65 + code - n)}")
        else:
            p = code - pour_offset
            src = p // (n - 1)
            dst_idx = p % (n - 1)
            dst = dst_idx if dst_idx < src else dst_idx + 1
            moves.append(f"pour {chr(65 + src)}->{chr(65 + dst)}")

    _append_code(final_code)
    sid = goal_sid
    while sid:
        entry = parent[sid]
        _append_code(entry & code_mask)
        sid = entry >> code_bits
    moves.reverse()
    return moves


def _solve_jug_bfs(jug_capacities: list[int], target: int) -> tuple[Optional[int], list[str]]:
    """Mixed-radix integer BFS returning (min_moves, shortest_moves) with compact parent pointers."""
    n = len(jug_capacities)
    if n == 0 or target < 0 or target > max(jug_capacities):
        return None, ["No solution"]
    if target == 0:
        return 0, []
    gcd_all = reduce(math.gcd, jug_capacities)
    if gcd_all > 1 and target % gcd_all != 0:
        return None, ["No solution"]

    if n == 3:
        return _solve_jug_3(jug_capacities[0], jug_capacities[1], jug_capacities[2], target)
    if n == 4:
        return _solve_jug_4(jug_capacities[0], jug_capacities[1], jug_capacities[2], jug_capacities[3], target)

    strides = [1] * n
    for i in range(n - 2, -1, -1):
        strides[i] = strides[i + 1] * (jug_capacities[i + 1] + 1)
    total = strides[0] * (jug_capacities[0] + 1)
    caps = tuple(jug_capacities)

    pour_offset = 2 * n
    code_bits = (pour_offset + n * (n - 1)).bit_length()
    code_mask = (1 << code_bits) - 1

    use_ba = total <= _DENSE_VISITED_LIMIT
    if use_ba:
        visited: bytearray | set[int] = bytearray(total)
        visited[0] = 1
        parent: Any = array("I", [0]) * total if code_bits <= 18 else {0: 0}
    else:
        visited = {0}
        parent = {0: 0}

    frontier: list[int] = []
    append = frontier.append
    for i in range(n):
        ci = caps[i]
        if ci:
            sid = ci * strides[i]
            if ci == target:
                return 1, [f"fill {chr(65 + i)}"]
            if use_ba:
                if not visited[sid]:
                    visited[sid] = 1
                    parent[sid] = i
                    append(sid)
            else:
                if sid not in visited:
                    visited.add(sid)
                    parent[sid] = i
                    append(sid)

    moves = 1
    while frontier:
        moves += 1
        next_frontier: list[int] = []
        append = next_frontier.append
        if use_ba:
            for sid in frontier:
                base = sid << code_bits
                waters = [0] * n
                rem = sid
                for i in range(n - 1):
                    st = strides[i]
                    w = rem // st
                    rem -= w * st
                    waters[i] = w
                waters[n - 1] = rem

                for i in range(n):
                    wi = waters[i]
                    ci = caps[i]
                    si = strides[i]
                    if wi != ci:
                        if ci == target:
                            return moves, _reconstruct_moves_general(
                                sid, i, parent, n, code_bits, code_mask, pour_offset
                            )
                        ns = sid + (ci - wi) * si
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | i
                            append(ns)
                    if wi:
                        ns = sid - wi * si
                        if not visited[ns]:
                            visited[ns] = 1
                            parent[ns] = base | (n + i)
                            append(ns)
                        for j in range(n):
                            if j != i:
                                wj = waters[j]
                                cj = caps[j]
                                if wj != cj:
                                    rem_j = cj - wj
                                    amt = wi if wi < rem_j else rem_j
                                    if wi - amt == target or wj + amt == target:
                                        pcode = pour_offset + i * (n - 1) + (j if j < i else j - 1)
                                        return moves, _reconstruct_moves_general(
                                            sid, pcode, parent, n, code_bits, code_mask, pour_offset
                                        )
                                    ns = sid - amt * si + amt * strides[j]
                                    if not visited[ns]:
                                        visited[ns] = 1
                                        pcode = pour_offset + i * (n - 1) + (j if j < i else j - 1)
                                        parent[ns] = base | pcode
                                        append(ns)
        else:
            for sid in frontier:
                base = sid << code_bits
                waters = [0] * n
                rem = sid
                for i in range(n - 1):
                    st = strides[i]
                    w = rem // st
                    rem -= w * st
                    waters[i] = w
                waters[n - 1] = rem

                for i in range(n):
                    wi = waters[i]
                    ci = caps[i]
                    si = strides[i]
                    if wi != ci:
                        if ci == target:
                            return moves, _reconstruct_moves_general(
                                sid, i, parent, n, code_bits, code_mask, pour_offset
                            )
                        ns = sid + (ci - wi) * si
                        if ns not in visited:
                            visited.add(ns)
                            parent[ns] = base | i
                            append(ns)
                    if wi:
                        ns = sid - wi * si
                        if ns not in visited:
                            visited.add(ns)
                            parent[ns] = base | (n + i)
                            append(ns)
                        for j in range(n):
                            if j != i:
                                wj = waters[j]
                                cj = caps[j]
                                if wj != cj:
                                    rem_j = cj - wj
                                    amt = wi if wi < rem_j else rem_j
                                    if wi - amt == target or wj + amt == target:
                                        pcode = pour_offset + i * (n - 1) + (j if j < i else j - 1)
                                        return moves, _reconstruct_moves_general(
                                            sid, pcode, parent, n, code_bits, code_mask, pour_offset
                                        )
                                    ns = sid - amt * si + amt * strides[j]
                                    if ns not in visited:
                                        visited.add(ns)
                                        pcode = pour_offset + i * (n - 1) + (j if j < i else j - 1)
                                        parent[ns] = base | pcode
                                        append(ns)
        frontier = next_frontier

    return None, ["No solution"]


def min_moves_n(jug_capacities: list[int], target: int) -> Optional[int]:
    """
    Compute the minimum number of moves required to have exactly `target` gallons
    in any one jug for a puzzle with multiple jugs.

    Allowed moves:
      - Fill jug i to its capacity.
      - Empty jug i.
      - Pour from jug i to jug j until jug i is empty or jug j is full.

    Returns the minimal move count if a solution exists, otherwise None.
    """
    return _solve_jug_bfs(jug_capacities, target)[0]


def generate_puzzle(rng: Random, num_jugs: int = 3, difficulty: int = 6, max_attempts: int = 10000) -> dict[str, Any]:
    """
    Generate a multi-jug water puzzle.

    Parameters:
      - num_jugs: number of jugs to use (>=2; default 3).
      - difficulty: minimal required moves for a solution.
      - max_attempts: maximum attempts to generate a puzzle meeting the difficulty.

    For a valid puzzle:
      - Each jug gets a random capacity (between 3 and 3+difficulty).
      - The target is chosen as one of the numbers 1 .. (max_capacity) that is a multiple
        of the gcd of all jug capacities.

    Returns a dictionary with:
       { "jug_capacities": [c1, c2, ...],
         "target": target,
         "min_moves": minimum moves required }.

    Raises a ValueError if no puzzle is generated after max_attempts.
    """
    puzzle, _ = _generate_puzzle_and_solution(
        rng, num_jugs=num_jugs, difficulty=difficulty, max_attempts=max_attempts, need_solution=False
    )
    return puzzle


def _generate_puzzle_and_solution(
    rng: Random,
    num_jugs: int = 3,
    difficulty: int = 6,
    max_attempts: int = 10000,
    need_solution: bool = True,
) -> tuple[dict[str, Any], Optional[list[str]]]:
    """Generate a jug puzzle and reconstruct a shortest solution in a single BFS."""
    for _ in range(max_attempts):
        jug_capacities = [rng.randint(3, 3 + difficulty) for _ in range(num_jugs)]
        max_cap = max(jug_capacities)
        gcd_all = reduce(math.gcd, jug_capacities)
        possible_targets = [t for t in range(1, max_cap + 1) if t % gcd_all == 0]
        if not possible_targets:
            continue
        target = rng.choice(possible_targets)

        moves, solution = _solve_jug_bfs(jug_capacities, target)
        if moves is not None and moves >= difficulty:
            return {"jug_capacities": jug_capacities, "target": target, "min_moves": moves}, (
                solution if need_solution else None
            )

    raise ValueError(f"Could not generate a puzzle with difficulty at least {difficulty} using {num_jugs} jugs.")


def verify_solution(puzzle, moves):
    """
    Verify a given solution for a multi-jug puzzle.

    The puzzle is a dictionary with keys:
      - "jug_capacities": list of capacities for each jug.
      - "target": the target amount that must be in any one jug.

    Moves should be a list of strings in the following formats:
      - "fill X": Fill jug X to its capacity.
      - "empty X": Empty jug X.
      - "pour X->Y": Pour water from jug X to jug Y.

    Jug labels are letters: jug 0 is "A", jug 1 is "B", etc.

    The function simulates the moves starting from all jugs empty.

    Returns a tuple (result, states) where:
      - result is True if, after executing all moves, at least one jug has exactly
        the target amount; otherwise False.
      - states is a list of state tuples after each move.
    """
    jug_capacities = puzzle["jug_capacities"]
    target = puzzle["target"]
    n = len(jug_capacities)

    # Map jug letters to indices (A->0, B->1, C->2, etc.)
    jug_map = {chr(ord("A") + i): i for i in range(n)}

    state = [0] * n
    states = [tuple(state)]

    for move in moves:
        tokens = move.split()
        op = tokens[0]
        if op == "fill":
            # Move format: "fill X"
            idx = jug_map[tokens[1]]
            state[idx] = jug_capacities[idx]
        elif op == "empty":
            # Move format: "empty X"
            idx = jug_map[tokens[1]]
            state[idx] = 0
        elif op == "pour":
            # Move format: "pour X->Y"
            # Expect tokens[1] to be in the form "X->Y"
            parts = tokens[1].split("->")
            if len(parts) != 2:
                raise ValueError(f"Invalid pour move format: {move}")
            i = jug_map[parts[0]]
            j = jug_map[parts[1]]
            si = state[i]
            sj = state[j]
            rem = jug_capacities[j] - sj
            amount = si if si < rem else rem
            state[i] = si - amount
            state[j] = sj + amount
        else:
            raise ValueError(f"Unknown move: {move}")
        states.append(tuple(state))

    return (target in state, states)


def generate_jug_solution(jug_capacities: list[int], target: int) -> list[str]:
    """Solves the jug puzzle and returns a shortest sequence of formatted steps."""
    return _solve_jug_bfs(jug_capacities, target)[1]


@dataclass
class JugsConfig:
    """Configuration for Jugs puzzle generation"""

    num_jugs: int = 3  # Number of jugs in the puzzle (affects puzzle complexity and solution space)
    difficulty: int = 10  # Minimum required moves to solve the puzzle. Also affects max jug capacity (3 + difficulty)
    seed: Optional[int] = None
    size: int = 500

    def validate(self):
        """Validate configuration parameters"""
        assert self.num_jugs > 2, "num_jugs must be gt 2"
        assert self.difficulty > 0, "difficulty must be gt 0"
        assert self.difficulty < 200, "difficulty must be lt 200"


class JugsDataset(ProceduralDataset):
    """Generates water jug puzzles inspired by [this scene from _Die Hard 3_](https://www.youtube.com/watch?v=6cAbgAaEOVE), with configurable parameters"""

    def __init__(self, config: JugsConfig):
        super().__init__(config=config, seed=config.seed, size=config.size)

    def __getitem__(self, idx: int) -> dict:
        """Generate a single Jugs task

        Returns:
            dict with keys:
                - question: str, the task description
                - answer: str, a solution string
                - metadata: dict with generation parameters
        """
        rng = Random(self.seed + idx)

        puzzle, solution = _generate_puzzle_and_solution(
            rng, num_jugs=self.config.num_jugs, difficulty=self.config.difficulty, need_solution=True
        )
        assert solution is not None

        cap_str = ", ".join(f"{chr(ord('A')+i)}:{cap}" for i, cap in enumerate(puzzle["jug_capacities"]))
        question = f"""You are a police officer. A maniac has planted a bomb next to a public fountain.

To defuse the bomb, you must solve a puzzle. The puzzle is solved when you fill any of the available jugs with the target amount of water.

You have three move types: 'fill', 'empty' and 'pour'.

To fill Jug A, you 'fill A'.
To empty Jug B, you 'empty B'.
To pour the contents of Jug A into Jug B, you 'pour A->B'.
All jugs are empty to begin with.

The empty jugs hold this many litres of water: {cap_str}
And your target is: {puzzle['target']} litres.

How do you defuse the bomb?

Reply as a JSON-parsable list of moves which result in any of the jugs being filled with the target amount.
"""

        return {
            "question": question,
            "answer": json.dumps(solution),  # one possible solution
            "metadata": {
                "source_dataset": DATASET_NAME,
                "source_index": idx,
                "puzzle": puzzle,
                "difficulty": {
                    "num_jugs": self.config.num_jugs,
                    "difficulty": self.config.difficulty,
                },
            },
        }

    def score_answer(self, answer: Optional[str], entry: dict[str, Any]) -> float:
        """Determine if the solution provided solves the Jugs task.

        The function awards 1.0 for a correct answer.

        Args:
            answer (Optional[str]): The user's answer.
            entry (dict[str, Any]): The original dataset entry containing the correct answer.

        Returns:
            float: The computed score between 0.0 and 1.0.
        """

        if answer is None:
            return 0.0

        try:
            danswer = json.loads(answer)
            valid, _ = verify_solution(entry["metadata"]["puzzle"], danswer)
            if not valid:
                return 0.01  # json parsable
            else:
                return 1.0  # Yay
        except Exception as e:
            return 0.0


class JugsCurriculum(BaseCurriculum):
    """Curriculum for Jugs puzzles"""

    def __init__(self):
        super().__init__(JugsCurriculum.__name__, JugsConfig)

        # Define attributes
        self._define_attributes(
            ScalarAttributeDefinition(
                name="num_jugs",
                field_name="num_jugs",
                levels=[3, 4, 5, 7],
                description="Number of jugs in the puzzle",
            ),
            ScalarAttributeDefinition(
                name="difficulty",
                field_name="difficulty",
                levels=[5, 10, 15, 20],
                description="Minimum required moves to solve the puzzle",
            ),
        )


register_dataset(DATASET_NAME, JugsDataset, JugsConfig, JugsCurriculum)

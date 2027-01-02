"""
puzzle_generator.py

This is a driver script that can be used to generate new zebra puzzles.
"""

from collections import OrderedDict
from itertools import product
from random import Random
from typing import Iterable, Optional, Type

import pycosat
from tabulate import tabulate

from reasoning_gym.logic.contrib.logic_puzzle.literals import (
    Animal,
    Children,
    Cigar,
    Color,
    Drink,
    Flower,
    Food,
    Literal,
    Name,
    Nationality,
    PhoneModel,
    Smoothie,
)
from reasoning_gym.logic.contrib.logic_puzzle.puzzle import Puzzle
from reasoning_gym.logic.contrib.logic_puzzle.sat_utils import itersolve

from .clues import Clue, beside, consecutive, found_at, left_of, not_at, one_between, right_of, same_house, two_between

_CLUE_WEIGHTS: dict[Type[Clue], float] = {
    not_at: 0.75,
    found_at: 0.75,
    same_house: 0.75,
    beside: 1.2,
    left_of: 1.2,
    right_of: 1.2,
    one_between: 1.5,
    two_between: 1.5,
}


def generate_found_at(puzzle: Puzzle, solution: OrderedDict[Literal, int]) -> set[Clue]:
    """Generate the `found_at` / `not_at` Clue instances"""
    clues: set[Clue] = set()
    for element, loc in solution.items():
        clues.add(found_at(element, loc))

    return clues


def generate_not_found_at(puzzle: Puzzle, solution: dict[Literal, int]) -> set[Clue]:
    """Generate the `found_at` / `not_at` Clue instances"""
    clues: set[Clue] = set()
    for element, loc in solution.items():
        for house in puzzle.houses:
            if house != loc:
                clues.add(not_at(element, house))

    return clues


def generate_same_house(puzzle: Puzzle, solution: OrderedDict[Literal, int]) -> set[Clue]:
    """Generate the `same_house` Clue instances"""

    clues: set[Clue] = set()
    for house in puzzle.houses:
        items_at_house = {item: loc for item, loc in solution.items() if loc == house}
        pairs: set[tuple[Literal, Literal]] = {
            (item1, item2) for item1, item2 in product(items_at_house, repeat=2) if item1 != item2
        }
        for pair in pairs:
            clues.add(same_house(pair[0], pair[1], puzzle.houses))

    return clues


def generate_consecutive_beside(puzzle: Puzzle, solution: OrderedDict[Literal, int]) -> set[Clue]:
    """Generate the `consecutive` / `beside` Clue instances

    (Note that consecutive is just a more informative version of beside. Since they have the same
    structure, for every possible combination we'll just keep one.
    """

    clues: set[Clue] = set()
    for left, right in zip(puzzle.houses, puzzle.houses[1:]):
        items_left = {item: loc for item, loc in solution.items() if loc == left}
        items_right = {item: loc for item, loc in solution.items() if loc == right}
        pairs: set[tuple[Literal, Literal]] = {(item1, item2) for item1, item2 in product(items_left, items_right)}
        # sorted, no hash randomization
        for pair in sorted(pairs):
            # consecutive is just a more informative version of beside, but they have same structure
            # because of this, don't include both
            if puzzle.rng.randint(0, 1) == 0:
                clues.add(consecutive(pair[0], pair[1], puzzle.houses))
            else:
                clues.add(beside(pair[0], pair[1], puzzle.houses))

    return clues


def generate_left_right_of(puzzle: Puzzle, solution: dict[Literal, int]) -> set[Clue]:
    """Generate the `left_of` / `right_of` Clue instances
    Note that since (x left-of y) is guaranteed to be redundant with (b right-of a), we only add
    one of these clues to the final set.
    """

    clues: set[Clue] = set()
    for left, right in product(puzzle.houses, puzzle.houses):
        if left >= right:
            continue

        items_left = {item: loc for item, loc in solution.items() if loc == left}
        items_right = {item: loc for item, loc in solution.items() if loc == right}
        pairs: set[tuple[Literal, Literal]] = {(item1, item2) for item1, item2 in product(items_left, items_right)}
        # sorted, no hash randomization
        for pair in sorted(pairs):
            if puzzle.rng.randint(0, 1) == 0:
                clues.add(left_of(pair[0], pair[1], puzzle.houses))
            else:
                clues.add(right_of(pair[1], pair[0], puzzle.houses))

    return clues


def generate_one_between(puzzle: Puzzle, solution: dict[Literal, int]) -> set[Clue]:
    """Generate the `one_between` Clue instances"""

    clues: set[Clue] = set()
    for left, right in zip(puzzle.houses, puzzle.houses[2:]):
        items_left = {item: loc for item, loc in solution.items() if loc == left}
        items_right = {item: loc for item, loc in solution.items() if loc == right}
        pairs: set[tuple[Literal, Literal]] = {(item1, item2) for item1, item2 in product(items_left, items_right)}
        for pair in pairs:
            clues.add(one_between(pair[0], pair[1], puzzle.houses))

    return clues


def generate_two_between(puzzle: Puzzle, solution: dict[Literal, int]) -> set[Clue]:
    """Generate the `two_between` Clue instances"""

    clues: set[Clue] = set()
    for left, right in zip(puzzle.houses, puzzle.houses[3:]):
        items_left = {item: loc for item, loc in solution.items() if loc == left}
        items_right = {item: loc for item, loc in solution.items() if loc == right}
        pairs: set[tuple[Literal, Literal]] = {(item1, item2) for item1, item2 in product(items_left, items_right)}
        for pair in pairs:
            clues.add(two_between(pair[0], pair[1], puzzle.houses))

    return clues


def has_unique_solution(puzzle: Puzzle, clues: Iterable[Clue], *, use_known_solution: bool = False) -> bool:
    """Test if a puzzle has a unique solution under a given set of clues."""
    vid_map = puzzle._vid_map
    base_constraints = puzzle._int_constraints
    if vid_map is not None and base_constraints is not None:
        compiled_clues: list[tuple[tuple[int, ...], ...]] = []
        all_int = True
        for clue in clues:
            cc = puzzle.compile_clue_int(clue)
            if cc is None:
                all_int = False
                break
            compiled_clues.append(cc)

        if all_int:
            clauses: list[tuple[int, ...]] = list(base_constraints)
            for cc in compiled_clues:
                clauses.extend(cc)

            if use_known_solution and puzzle.solution is not None:
                # Known solution is guaranteed to satisfy all base + candidate clues;
                # forbidding it yields UNSAT iff the puzzle has a unique solution.
                clauses.append(tuple(-vid_map[(lit, h)] for lit, h in puzzle.solution.items()))
                return pycosat.solve(clauses) == "UNSAT"

            sol1 = pycosat.solve(clauses)
            if not isinstance(sol1, list):
                return False
            clauses.append(tuple(-lit for lit in sol1 if lit > 0))
            return pycosat.solve(clauses) == "UNSAT"

    with puzzle.with_clues(clues):
        # print(f"Testing puzzle with {len(puzzle.clues)} clues")
        solutions = itersolve(puzzle.as_cnf())
        next(solutions)

        # test if second solution exists or not; if it doesn't, uniquely solvable
        if next(solutions, None) is None:
            return True
        else:
            return False


def try_to_remove(
    puzzle: Puzzle,
    clues: set[Clue],
    n: int,
    must_have=set(),
    sort_keys: Optional[dict[Clue, str]] = None,
) -> set[Clue]:
    """
    Attempt to remove n clues from a set of candidate clues; if we are able to, return the new,
    smaller set of clues. If not, return the original set.
    """
    ordered = sorted(clues, key=sort_keys.__getitem__) if sort_keys is not None else sorted(clues)
    weights = [_CLUE_WEIGHTS.get(type(clue), 1) for clue in ordered]
    candidates: set[Clue] = set(puzzle.rng.choices(ordered, weights, k=n))
    candidates = candidates - must_have
    nxt = clues.difference(candidates)
    if has_unique_solution(puzzle, nxt, use_known_solution=True):
        return nxt

    # we needed at least one of those, add them all back
    return nxt | candidates


def reduce_individually(
    puzzle: Puzzle,
    clues: set[Clue],
    removed: set[Clue],
    must_have=set(),
    sort_keys: Optional[dict[Clue, str]] = None,
) -> tuple[set[Clue], set[Clue]]:
    """
    Attempt to remove each candidate clue one by one.

    The sets `clues` and `removed` are modified in-place. Unnecessary clues get removed from `clues`
    and added to `removed`. If no clues can be removed, we return the original two sets.
    """
    ordered = sorted(clues, key=sort_keys.__getitem__) if sort_keys is not None else sorted(clues)
    candidates = puzzle.rng.sample(ordered, len(ordered))
    for clue in candidates:
        if clue not in must_have:
            clues.remove(clue)
            if has_unique_solution(puzzle, clues, use_known_solution=True):
                removed.add(clue)
                continue  # we were fine to remove this clue
        clues.add(clue)

    return clues, removed


def reduce_clues(puzzle: Puzzle, clues: set[Clue], must_have=set()) -> tuple[set[Clue], set[Clue]]:
    """
    Reduce a set of clues to a minimally solvable set.
    """
    sort_keys = {clue: str(clue) for clue in clues}

    # this is a stupid way to shuffle the set of clues without modifying it
    minimal_clues = set(puzzle.rng.sample(list(clues), k=len(clues)))
    while True:
        if len(minimal_clues) > len(
            (minimal_clues := try_to_remove(puzzle, minimal_clues, len(minimal_clues) // 10, must_have, sort_keys))
        ):
            continue

        if len(minimal_clues) != len(
            (minimal_clues := try_to_remove(puzzle, minimal_clues, len(minimal_clues) // 20, must_have, sort_keys))
        ):
            continue

        if len(minimal_clues) == len((minimal_clues := try_to_remove(puzzle, minimal_clues, 1, must_have, sort_keys))):
            break

    # secondary reduction time! While we can still remove clues, do so; then we're done.
    removed_clues: set[Clue] = set()
    while True:
        minimal_clues_size = len(minimal_clues)
        minimal_clues, removed_clues = reduce_individually(puzzle, minimal_clues, removed_clues, must_have, sort_keys)
        if len(minimal_clues) == minimal_clues_size:
            # cannot reduce anymore
            break

    return minimal_clues, removed_clues


def question_generation(rng: Random, col_name, table_data):
    values_by_cols = {}
    for row in table_data:
        for idx, value in enumerate(row):
            c = col_name[idx]
            if c not in values_by_cols:
                values_by_cols[c] = []
            values_by_cols[c].append(value)

    questions_data = []
    for row in table_data:
        for cid, col in enumerate(col_name):
            if cid == 0:
                continue
            question = f"What is {col} of the person who lives in House {row[0]}?"
            options = values_by_cols[col][:]
            rng.shuffle(options)
            truth = row[cid]
            assert truth in options
            questions_data.append(
                {"question": question, "choices": options, "truth_idx": options.index(truth), "answer": truth}
            )
            assert questions_data[-1]["answer"] in questions_data[-1]["choices"]
            assert questions_data[-1]["choices"][questions_data[-1]["truth_idx"]] == questions_data[-1]["answer"]

    return questions_data


def generate_solution_dict(rng: Random, selected_elements: list[Literal], n: int) -> OrderedDict[Literal, int]:
    solution = OrderedDict()
    house_ids = list(range(1, n + 1))
    for element in selected_elements:
        rng.shuffle(house_ids)
        attributes: list[Literal] = sorted(element.__members__.values())
        for i in range(n):
            solution[attributes[i]] = house_ids[i]
    return solution


def wrap_up_dict(rng: Random, random_elements, solution, puzzle, reduced, extra_clues, context, K, M):
    col_names = [e.__name__ for e in random_elements]
    house_data = OrderedDict()
    for item, house in solution.items():
        element_name, attrname = str(item).split(".")
        if house not in house_data:
            house_data[house] = OrderedDict()
        house_data[house][element_name] = attrname
    table_data = []
    for i in range(1, len(house_data) + 1):
        row = [i]
        for c in col_names:
            row.append(house_data[i][c].replace("_", " "))
        table_data.append(row)

    col_names = ["House"] + col_names

    table = tabulate(table_data, headers=col_names, tablefmt="grid")

    ## Generate multiple-choice questions
    q_data = question_generation(rng, col_names, table_data)
    all_in_one = OrderedDict()
    all_in_one["size"] = f"{K}*{M}"
    all_in_one["puzzle_context"] = context
    all_in_one["core_rules"] = [str(clue) for clue in reduced]
    all_in_one["extra_rules"] = [str(clue) for clue in extra_clues]
    all_in_one["core_rules_types"] = [str(type(clue)) for clue in reduced]
    all_in_one["extra_rules_types"] = [str(type(clue)) for clue in extra_clues]
    all_in_one["puzzle"] = str(puzzle)
    all_in_one["questions"] = q_data
    all_in_one["solution"] = OrderedDict(
        (("table_str", table), ("table_rows", table_data), ("table_header", col_names))
    )
    return all_in_one


def check_correctness(p: Puzzle) -> bool:
    if p._vid_map is not None and p._int_constraints is not None and p.solution is not None:
        sol_pos = {p._vid_map[(k, v)] for k, v in p.solution.items()}
        for clause in p._int_constraints:
            if not any((lit > 0 and lit in sol_pos) or (lit < 0 and -lit not in sol_pos) for lit in clause):
                return False
        for clue in p.clues:
            cc = p.compile_clue_int(clue)
            if cc is None:
                break
            for clause in cc:
                if not any((lit > 0 and lit in sol_pos) or (lit < 0 and -lit not in sol_pos) for lit in clause):
                    return False
        else:
            return True

    solutions = itersolve(p.as_cnf())
    _first_solution = next(solutions)
    solution_set = [f"{str(k)} {v}" for k, v in p.solution.items()]
    return set(solution_set) == set(_first_solution)


def generate_puzzle(rng: Random, K=2, M=3) -> tuple[OrderedDict, Puzzle]:
    elements = [Color, Nationality, Animal, Drink, Cigar, Food, Flower, PhoneModel, Children, Smoothie]
    clue_types = [
        generate_found_at,
        generate_same_house,
        generate_consecutive_beside,
    ]

    rng.shuffle(elements)
    random_elements = [Name] + elements[: M - 1]
    solution = generate_solution_dict(rng, random_elements, K)

    # set up the puzzle with default constraints
    puzzle = Puzzle(rng=rng, element_types=random_elements, elements=solution.keys(), n_houses=K).set_constraints()
    puzzle.solution = solution
    context = str(puzzle)

    # generate all the clues
    clues: set[Clue] = set()

    for generate_function in clue_types:
        clues = clues.union(generate_function(puzzle, solution))

    reduced, _ = reduce_clues(puzzle, clues)
    extra_clues = clues - reduced
    extra_clues = set(rng.sample(list(extra_clues), min(len(extra_clues), 30)))
    for clue in reduced:
        puzzle.add_clue(clue)

    assert has_unique_solution(puzzle, puzzle.clues, use_known_solution=True)
    assert check_correctness(puzzle)
    all_in_one = wrap_up_dict(rng, random_elements, solution, puzzle, reduced, extra_clues, context, K, M)
    return all_in_one, puzzle

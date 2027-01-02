import pytest

from reasoning_gym.games.knight_swap import KnightSwapConfig, KnightSwapCurriculum, KnightSwapDataset, KnightSwapLogic


def test_default_config_validation():
    """Test that default configuration is valid"""
    config = KnightSwapConfig()
    config.validate()  # Should not raise any exceptions


def test_invalid_config():
    """Test that invalid configurations raise appropriate errors"""
    with pytest.raises(AssertionError):
        config = KnightSwapConfig(min_nodes=4)  # Too few nodes
        config.validate()

    with pytest.raises(AssertionError):
        config = KnightSwapConfig(max_nodes=5, min_nodes=6)  # max < min
        config.validate()


def test_board_connectivity():
    """Test that generated boards are connected"""
    config = KnightSwapConfig(min_nodes=6, max_nodes=6, seed=42)
    dataset = KnightSwapDataset(config)
    attempts = 10
    # Try multiple puzzles since generation is random
    found_connected = False
    for i in range(attempts):
        board = dataset[i]["metadata"]["board"]
        if KnightSwapLogic.is_connected(board):
            found_connected = True
            break
        # Print debug info for failing boards
        print(f"\nBoard {i} not connected:")
        print(f"Nodes: {list(board.keys())}")
        print(f"Edges: {board}")

    assert found_connected, f"Could not find a connected board after {attempts} attempts"


def test_known_connected_board():
    """Test connectivity check with a known connected board"""
    # Create a simple connected board with valid knight moves
    board = {
        "A1": ["B3", "C2"],
        "B3": ["A1", "C1"],
        "C1": ["B3", "A2"],
        "A2": ["C1", "B4"],
        "B4": ["A2", "C2"],
        "C2": ["A1", "B4"],
    }
    assert KnightSwapLogic.is_connected(board), "Known connected board should be identified as connected"


def test_valid_knight_moves():
    """Test that all edges in generated board represent valid knight moves"""
    config = KnightSwapConfig(min_nodes=6, max_nodes=6, seed=42)
    dataset = KnightSwapDataset(config)

    board = dataset[0]["metadata"]["board"]
    for start, neighbors in board.items():
        for end in neighbors:
            assert KnightSwapLogic.is_knight_move(start, end)


def test_knight_move_validation():
    """Test basic knight move validation"""
    assert KnightSwapLogic.is_knight_move("A1", "B3")  # Valid move
    assert KnightSwapLogic.is_knight_move("B3", "A1")  # Valid move reverse
    assert not KnightSwapLogic.is_knight_move("A1", "A2")  # Invalid move
    assert not KnightSwapLogic.is_knight_move("A1", "B2")  # Invalid move


def test_simple_solvable_puzzle():
    """Test a minimal solvable puzzle with one piece each"""
    config = KnightSwapConfig(min_nodes=6, max_nodes=6, min_pieces=1, max_pieces=1, impossible_ratio=0.0, seed=42)
    dataset = KnightSwapDataset(config)

    # Try to find a solvable puzzle
    for i in range(5):  # Try a few times since generation is random
        puzzle = dataset[i]
        if puzzle["metadata"]["is_possible"]:
            assert puzzle["answer"] != "No"
            assert isinstance(eval(puzzle["answer"]), list)
            return

    pytest.fail("Could not find a solvable puzzle")


def test_impossible_puzzle():
    """Test that impossible puzzles are correctly identified"""
    config = KnightSwapConfig(min_nodes=6, max_nodes=6, min_pieces=2, max_pieces=2, impossible_ratio=1.0, seed=42)
    dataset = KnightSwapDataset(config)

    puzzle = dataset[0]
    assert puzzle["metadata"]["is_possible"] is False
    assert puzzle["answer"] == "No"


def test_impossible_puzzles_have_no_swap_on_shown_board():
    """An impossible puzzle must have no solution using every knight move between the shown squares"""
    config = KnightSwapConfig(impossible_ratio=1.0, seed=42, size=10)
    dataset = KnightSwapDataset(config)

    full_boards = []
    for puzzle in dataset:
        metadata = puzzle["metadata"]
        squares = list(metadata["board"])
        # rebuilt here on purpose instead of calling generate_board
        full_board = {a: sorted(b for b in squares if KnightSwapLogic.is_knight_move(a, b)) for a in squares}
        assert KnightSwapLogic.solve_swap(full_board, metadata["pieces"], metadata["start_turn"]) is None
        full_boards.append(full_board)

    for puzzle, full_board in zip(dataset, full_boards):
        assert puzzle["metadata"]["board"] == full_board


def test_alternating_turns():
    """Test that solutions follow alternating turns rule"""
    config = KnightSwapConfig(impossible_ratio=0.0, seed=42)
    dataset = KnightSwapDataset(config)

    # Find a solvable puzzle
    for i in range(5):
        puzzle = dataset[i]
        if puzzle["metadata"]["is_possible"]:
            moves = eval(puzzle["answer"])
            current_turn = puzzle["metadata"]["start_turn"]
            for move in moves:
                color = move.split(",")[0]
                assert color == current_turn
                current_turn = "B" if current_turn == "w" else "w"
            return

    pytest.fail("Could not find a solvable puzzle")


def test_solution_validation():
    """Test that solutions reach the target state"""
    config = KnightSwapConfig(impossible_ratio=0.0, seed=42)
    dataset = KnightSwapDataset(config)

    # Find a solvable puzzle
    for i in range(5):
        puzzle = dataset[i]
        if puzzle["metadata"]["is_possible"]:
            # Get initial positions
            initial_white = {pos for pos, piece in puzzle["metadata"]["pieces"].items() if piece == "w"}
            initial_black = {pos for pos, piece in puzzle["metadata"]["pieces"].items() if piece == "B"}

            # Get final positions from board states
            final_state = puzzle["metadata"]["board_states"][-1]
            final_white = {pos for pos, piece in final_state.items() if piece == "w"}
            final_black = {pos for pos, piece in final_state.items() if piece == "B"}

            # Check that positions are swapped
            assert final_white == initial_black
            assert final_black == initial_white
            return

    pytest.fail("Could not find a solvable puzzle")


def test_score_calculation():
    """Test scoring for different answer types"""
    config = KnightSwapConfig(seed=42)
    dataset = KnightSwapDataset(config)

    # Get a sample puzzle
    puzzle = dataset[0]

    # Test invalid answers
    assert dataset.score_answer(None, puzzle) == 0.0
    assert dataset.score_answer("", puzzle) == 0.0
    assert dataset.score_answer("Invalid", puzzle) == 0.0

    # Test correct answer
    assert dataset.score_answer(puzzle["answer"], puzzle) == 1.0


def test_knight_swap_curriculum():
    curriculum = KnightSwapCurriculum()

    base_value = {"size": 150, "seed": 1}

    base_cfg: KnightSwapConfig = curriculum.generate_configuration(base_value)
    assert base_cfg.seed == 1
    assert base_cfg.size == 150
    assert base_cfg.min_nodes == 6 and base_cfg.max_nodes == 6
    assert base_cfg.min_pieces == 2 and base_cfg.max_pieces == 2
    assert base_cfg.min_steps == 1 and base_cfg.max_steps == 10

    # Test incrementing attribute levels
    curriculum.increment_attr_level("nodes")
    curriculum.increment_attr_level("pieces")
    curriculum.increment_attr_level("steps")
    increased_cfg = curriculum.generate_configuration(base_value)
    assert increased_cfg.min_nodes == 6 and increased_cfg.max_nodes == 8
    assert increased_cfg.min_pieces == 2 and increased_cfg.max_pieces == 3
    assert increased_cfg.min_steps == 1 and increased_cfg.max_steps == 20

    # Test decrementing attribute level for nodes again
    curriculum.decrement_attr_level("nodes")
    partially_decreased_cfg = curriculum.generate_configuration(base_value)
    assert partially_decreased_cfg.min_nodes == 6 and partially_decreased_cfg.max_nodes == 6
    assert partially_decreased_cfg.min_pieces == 2 and partially_decreased_cfg.max_pieces == 3
    assert partially_decreased_cfg.min_steps == 1 and partially_decreased_cfg.max_steps == 20


def test_knight_swap_curriculum_levels_are_valid():
    """Test that every curriculum level produces a configuration the dataset accepts"""
    curriculum = KnightSwapCurriculum()

    for level in range(5):
        curriculum.set_global_level(level)
        config = curriculum.generate_configuration({"size": 1, "seed": 1})
        KnightSwapDataset(config)  # Should not raise any exceptions

import pytest

import reasoning_gym
from reasoning_gym.linguistics.rhyme import (
    INVALID,
    NEUTRAL,
    VALID,
    RhymeConfig,
    RhymeCurriculum,
    RhymeDataset,
    load_lexicon,
    spelled_ending,
)


def make_entry(target, k, spelling_rule=False):
    return {
        "metadata": {
            "target": target,
            "num_rhymes": k,
            "spelling_rule": spelling_rule,
            "forbidden_ending": spelled_ending(target) if spelling_rule else None,
        }
    }


@pytest.fixture(scope="module")
def dataset():
    return RhymeDataset(RhymeConfig(seed=42, size=50))


@pytest.mark.parametrize(
    "target,candidate,expected",
    [
        ("tough", "cuff", VALID),
        ("tough", "rough", VALID),
        ("tough", "cough", INVALID),  # spelling looks alike, sound does not
        ("light", "kite", VALID),
        ("light", "knight", VALID),
        ("night", "knight", INVALID),  # homophone
        ("light", "light", INVALID),  # the target itself
        ("ocean", "nation", INVALID),  # same last syllable, different stressed vowel
        ("station", "nation", VALID),
        ("fear", "interfere", VALID),  # identical rhyme: the endings sound the same
        ("mobility", "profitability", VALID),  # CMUdict writes the weak vowels differently
        ("dawn", "con", NEUTRAL),  # rhymes only for speakers with the cot/caught merger
        ("light", "moonlight", NEUTRAL),  # main stress falls on "moon"
        ("light", "xqzv", NEUTRAL),  # not in the lexicon
        ("light", "corp", NEUTRAL),  # abbreviations are not in the lexicon
        ("horse", "farce", INVALID),
        ("sea", "tootsie", NEUTRAL),  # CMUdict marks two main stresses in "tootsie"
        ("wen", "councilmen", NEUTRAL),  # same problem
        ("born", "reborn", NEUTRAL),  # genuinely double-stressed, but we cannot tell those apart
        ("learn", "tern", NEUTRAL),  # CMUdict typo: "tern" T ER1 N Z
        ("nation", "modernization", VALID),  # its typo variant (missing final N) is set aside
        ("skater", "narrator", NEUTRAL),  # CMUdict stresses NAR-, many speakers stress -RA-
        ("lucked", "adduct", NEUTRAL),  # CMUdict lists only the noun, stressed AD-
        ("run", "lemon", NEUTRAL),  # would match only with the stress moved
        ("convocation", "patience", INVALID),  # extra final S
        ("steer", "hear", NEUTRAL),  # CMUdict writes the same vowel as IH1 R and IY1 R
        ("squire", "tire", NEUTRAL),  # ... and as AY1 R and AY1 ER0
        ("beer", "bear", INVALID),
        ("car", "core", INVALID),
        ("fast", "last", VALID),
        ("pass", "last", NEUTRAL),  # only via the casual variant L AE1 S, which is set aside
    ],
)
def test_classify(target, candidate, expected):
    assert load_lexicon().classify(target, candidate) == expected


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("night, kite, bite", 1.0),
        ("night, kite", 2 / 3),  # one short
        ("night, night, kite", 2 / 3),  # repeats count against you
        ("night, kite, banana", 2 / 3),  # a wrong word takes a slot
        ("night, kite, xqzv", 2 / 3),  # an unknown word is ignored, so one rhyme is still missing
        ("night, kite, xqzv, bite", 1.0),  # ignored words never lower the score
        ("night, kite, banana, bite", 3 / 4),
        ("night, kite, bite, sight, fight, might", 1.0),  # up to 2K words is fine
        ("night, kite, bite, banana, cough, sight", 3 / 5),  # extra right words are free, wrong ones cost
        ("night, kite, bite, sight, fight, might, white", 0.0),  # more than 2K words
        ("Night, KITE, bite.", 1.0),
        ("1. night\n2. kite\n3. bite", 1.0),
        ('"night", "kite", "bite"', 1.0),
        ("night kite bite", 0.0),  # not separated by commas, so it is one unknown word
        ("", 0.0),
        (" , , ", 0.0),
        ("light, night, kite", 2 / 3),  # the target itself is invalid
        ("dawn, con", 0.0),
    ],
)
def test_score_answer(dataset, answer, expected):
    assert dataset.score_answer(answer, make_entry("light", 3)) == pytest.approx(expected)


def test_score_answer_rejects_non_strings(dataset):
    assert dataset.score_answer(None, make_entry("light", 3)) == 0.0
    assert dataset.score_answer(["night"], make_entry("light", 3)) == 0.0


def test_spelling_rule(dataset):
    entry = make_entry("tough", 2, spelling_rule=True)
    assert entry["metadata"]["forbidden_ending"] == "ough"
    assert dataset.score_answer("cuff, bluff", entry) == 1.0
    assert dataset.score_answer("rough, cuff", entry) == 0.5
    assert dataset.score_answer("rough, cuff", make_entry("tough", 2)) == 1.0


def test_items(dataset):
    lexicon = load_lexicon()
    for entry in dataset:
        meta = entry["metadata"]
        words = entry["answer"].split(", ")
        assert len(words) == meta["num_rhymes"] == len(set(words))
        assert all(lexicon.classify(meta["target"], w) == VALID for w in words)
        assert f'rhyme with "{meta["target"]}"' in entry["question"]
        assert f"up to {2 * meta['num_rhymes']} words" in entry["question"]
        assert dataset.score_answer(entry["answer"], entry) == 1.0
        assert meta["source_dataset"] == "rhyme"
        assert set(meta["difficulty"]) == {"num_rhymes", "max_scarcity", "max_target_band", "spelling_rule_share"}


def test_spelling_rule_items():
    dataset = RhymeDataset(RhymeConfig(seed=7, size=30, spelling_rule_share=1.0))
    for entry in dataset:
        meta = entry["metadata"]
        assert meta["spelling_rule"] and f'"{meta["forbidden_ending"]}"' in entry["question"]
        assert not any(w.endswith(meta["forbidden_ending"]) for w in entry["answer"].split(", "))
        assert dataset.score_answer(entry["answer"], entry) == 1.0


def test_targets_respect_config():
    config = RhymeConfig(seed=1, size=100, max_scarcity=30, max_target_band=20, min_num_rhymes=4, max_num_rhymes=6)
    for entry in RhymeDataset(config):
        meta = entry["metadata"]
        assert meta["scarcity"] <= 30 and meta["target_band"] <= 20 and 4 <= meta["num_rhymes"] <= 6


def test_double_stressed_words_are_never_targets_or_answers():
    lexicon = load_lexicon()
    assert "tootsie" in lexicon.ambiguous_stress and "councilmen" in lexicon.ambiguous_stress
    assert not lexicon.ambiguous_stress & set(lexicon.targets)
    for info in list(lexicon.targets.values())[::50]:
        assert not lexicon.ambiguous_stress & set(lexicon.reference_rhymes(info, False))


def test_suspect_pronunciations_are_set_aside():
    lexicon = load_lexicon()
    assert "tern" in lexicon.suspect_prons and "tern" not in lexicon.prons
    assert ("L", "AE1", "S") in lexicon.suspect_prons["last"] and ("L", "AE1", "S") not in lexicon.prons["last"]
    assert "tern" not in lexicon.targets and "tern" not in lexicon.eligible


def test_heteronyms_are_not_targets():
    targets = load_lexicon().targets
    for word in ["read", "live", "wind", "lead", "tear"]:
        assert word not in targets


def test_deterministic():
    a = RhymeDataset(RhymeConfig(seed=123, size=20))
    b = RhymeDataset(RhymeConfig(seed=123, size=20))
    assert [a[i] for i in range(20)] == [b[i] for i in range(20)]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_num_rhymes": 0},
        {"min_num_rhymes": 4, "max_num_rhymes": 3},
        {"max_scarcity": 0},
        {"max_scarcity": 101},
        {"max_target_band": 5},
        {"max_target_band": 70},
        {"spelling_rule_share": -0.1},
        {"spelling_rule_share": 1.5},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(AssertionError):
        RhymeConfig(**kwargs).validate()


def test_impossible_config_raises():
    with pytest.raises(ValueError):
        RhymeDataset(RhymeConfig(min_num_rhymes=20, max_num_rhymes=20, max_scarcity=1, max_target_band=10))


def test_create_dataset():
    dataset = reasoning_gym.create_dataset("rhyme", size=5, seed=9)
    assert isinstance(dataset, RhymeDataset) and len(list(dataset)) == 5


def test_curriculum():
    curriculum = RhymeCurriculum()
    base = {"size": 50, "seed": 3}

    config = curriculum.generate_configuration(base)
    assert isinstance(config, RhymeConfig)
    assert (config.min_num_rhymes, config.max_num_rhymes) == (2, 2)
    assert (config.max_scarcity, config.max_target_band, config.spelling_rule_share) == (20, 20, 0.0)

    curriculum.increment_attr_level("num_rhymes")
    assert curriculum.generate_configuration(base).max_num_rhymes == 3
    curriculum.decrement_attr_level("num_rhymes")
    assert curriculum.generate_configuration(base).max_num_rhymes == 2

    curriculum.set_global_level(8)
    config = curriculum.generate_configuration(base)
    assert (config.min_num_rhymes, config.max_num_rhymes) == (2, 8)
    assert (config.max_scarcity, config.max_target_band, config.spelling_rule_share) == (100, 60, 1.0)


@pytest.mark.parametrize("level", range(9))
def test_every_curriculum_level_generates(level):
    curriculum = RhymeCurriculum()
    curriculum.set_global_level(level)
    dataset = RhymeDataset(curriculum.generate_configuration({"size": 40, "seed": level}))
    for entry in dataset:
        assert dataset.score_answer(entry["answer"], entry) == 1.0

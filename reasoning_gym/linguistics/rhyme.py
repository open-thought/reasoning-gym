"""Rhyme generation under an explicit General American pronunciation standard.

The model is given a target word and must list words that rhyme with it. Rhymes are checked against the
CMU Pronouncing Dictionary, so the verifier is deterministic and needs no LLM.

Rhyme rule: two words rhyme when their pronunciations match from the last primary-stressed vowel to the end
of the word. Unstressed weak vowels (AH0, IH0, UH0) are treated as the same sound, because CMUdict
transcribes them inconsistently (e.g. "mobility" vs "profitability").

Each answer word is judged as one of:
  * valid    - rhymes under the rule above,
  * invalid  - the target itself, a homophone of it, or a word that does not rhyme,
  * neutral  - cannot be judged fairly: the word is not in the lexicon, the pair only rhymes for speakers
               with the cot/caught merger (e.g. "dawn"/"con"), CMUdict writes the same vowel before R in two
               ways (e.g. "steer" IH1 R, "hear" IY1 R), it only matches if a word is stressed on a
               different syllable (e.g. "moonlight" for "light", "narrator" for "skater"), or it only matches
               under a pronunciation that looks like a CMUdict typo. Neutral words neither earn nor lose credit.

Word frequency comes from SCOWL size bands (10 = most common ... 80 = rarest kept).
"""

import gzip
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from random import Random
from typing import Any, NamedTuple, Optional

from ..coaching import BaseCurriculum, RangeAttributeDefinition, ScalarAttributeDefinition
from ..data import get_data_file_path
from ..factory import ProceduralDataset, register_dataset

DATASET_NAME = "rhyme"
DATA_FILE = "rhyme_lexicon.txt.gz"

VALID, NEUTRAL, INVALID = "valid", "neutral", "invalid"
WEAK_VOWELS = {"AH0": "@", "IH0": "@", "UH0": "@", "ER0": "@R"}
MIN_TARGET_LENGTH = 3

QUESTION_TEMPLATE = """List at least {k} English words that rhyme with "{target}".

Rules:
- Pronunciation follows the CMU Pronouncing Dictionary (General American English).
- Two words rhyme when they sound the same from the last stressed vowel to the end of the word. For example, "tough" rhymes with "cuff" but not with "cough".
- If a word has more than one listed pronunciation, any of them can be used.
- Do not use "{target}" itself or any word that sounds exactly like it.
- Some pairs are not counted for or against you: words that are not in the dictionary, pairs that only rhyme in some American accents (such as "dawn" and "con"), and pairs that only rhyme if a word is stressed on a different syllable (such as "moonlight" for "light").{spelling_rule}
- You may list up to {max_words} words. Every word that breaks a rule lowers your score.

Answer with the words only, in lowercase, separated by commas."""

SPELLING_RULE = """
- Words ending in the letters "{ending}" do not count, because they share the target's spelling. Find rhymes that are spelled differently."""


def _band_weight(band: int) -> float:
    """g(F): how readily a rhyme of this SCOWL band comes to mind (1.0 for band 10, 0.125 for band 80)."""
    return (90 - band) / 80


def _stress_tail(phones: tuple[str, ...], stresses: str) -> Optional[tuple[str, ...]]:
    for i in range(len(phones) - 1, -1, -1):
        if phones[i][-1] in stresses:
            return phones[i:]
    return None


def _normalize_tail(tail: tuple[str, ...]) -> tuple[str, ...]:
    """Drop stress digits after the stressed vowel and merge weak vowels."""
    rest = (WEAK_VOWELS.get(p, p.rstrip("012")) for p in tail[1:])
    return (tail[0].rstrip("012"), *rest)


def _merge_cot_caught(tail: tuple[str, ...]) -> tuple[str, ...]:
    return tuple("AA" if p == "AO" and (i + 1 == len(tail) or tail[i + 1] != "R") else p for i, p in enumerate(tail))


PRE_R_VOWELS = {"IY": "IH", "EY": "EH", "AE": "EH", "UW": "UH", "OW": "AO"}


def _merge_pre_r(tail: tuple[str, ...]) -> tuple[str, ...]:
    """Collapse vowel spellings that CMUdict uses interchangeably before R.

    CMUdict writes the same General American sound in different ways, e.g. "steer" S T IH1 R but "hear" HH IY1 R,
    and "squire" S K W AY1 R but "tire" T AY1 ER0.
    """
    out: list[str] = []
    for i, p in enumerate(tail):
        nxt = tail[i + 1] if i + 1 < len(tail) else None
        if p == "@R" and out and out[-1] not in ("R", "@R"):
            p = "R"
        elif nxt in ("R", "@R"):
            p = PRE_R_VOWELS.get(p, p)
        out.append(p)
    return tuple(out)


def _strip(phones: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(p.rstrip("012") for p in phones)


def _unstressed_match(tail: tuple[str, ...], phones: tuple[str, ...]) -> bool:
    """True if `phones` ends with `tail` once stress is ignored, starting at a vowel."""
    n = len(tail)
    return len(phones) >= n and phones[-n][-1].isdigit() and _strip(phones[-n:]) == _strip(tail)


def _final_letter(word: str) -> str:
    return word[:-1][-1:] if word.endswith("e") and len(word) > 3 else word[-1:]


def _suspect_pronunciations(prons: dict[str, tuple[tuple[str, ...], ...]]) -> dict[str, set[tuple[str, ...]]]:
    """Pronunciations whose last sound occurs after the word's last letter in under 0.2% of the lexicon."""
    counts: dict[str, dict[str, int]] = {}
    for word, ps in prons.items():
        letter = counts.setdefault(_final_letter(word), {})
        for p in ps:
            letter[p[-1].rstrip("012")] = letter.get(p[-1].rstrip("012"), 0) + 1
    suspect: dict[str, set[tuple[str, ...]]] = {}
    for word, ps in prons.items():
        letter = counts[_final_letter(word)]
        total = sum(letter.values())
        for p in ps:
            if letter[p[-1].rstrip("012")] < 0.002 * total:
                suspect.setdefault(word, set()).add(p)
    return suspect


def spelled_ending(word: str) -> str:
    """The last vowel letters of a word plus what follows them, e.g. tough -> ough, light -> ight."""
    match = re.search(r"[aeiouy]+[^aeiouy]*e?$", word)
    return match.group(0) if match else word


class TargetInfo(NamedTuple):
    word: str
    band: int
    tail: tuple[str, ...]
    excluded: frozenset[str]  # the target and its homophones
    total_rhymes: int
    rhyme_mass: float
    scarcity: float
    num_common: int
    num_spelled_differently: int


class RhymeLexicon:
    """Pronunciations, frequency bands and the rhyme checker."""

    def __init__(self, lines: list[str]):
        self.prons: dict[str, tuple[tuple[str, ...], ...]] = {}
        self.band: dict[str, int] = {}
        self.eligible: set[str] = set()
        for line in lines:
            word, band, eligible, prons = line.split(" ", 3)
            self.prons[word] = tuple(tuple(map(sys.intern, p.split())) for p in prons.split("|"))
            self.band[word] = int(band)
            if eligible == "1":
                self.eligible.add(word)

        # A pronunciation whose last sound is very unusual for the word's last letter is likely a CMUdict typo
        # (e.g. "tern" T ER1 N Z, "modernization" ... SH AH0). It is set aside: it can turn a verdict into neutral
        # but never makes a word valid. A word left with no other pronunciation is treated as unknown.
        self.suspect_prons = _suspect_pronunciations(self.prons)
        for word, bad in self.suspect_prons.items():
            clean = tuple(p for p in self.prons[word] if p not in bad)
            if clean:
                self.prons[word] = clean
            else:
                del self.prons[word]
                self.eligible.discard(word)

        self._tails = {w: {_normalize_tail(_stress_tail(p, "1")) for p in ps} for w, ps in self.prons.items()}
        # Some CMUdict entries mark two primary stresses, often by mistake (e.g. "tootsie" T UW1 T S IY1), so the
        # rhyme cannot be located reliably. These words are judged neutral and never used as targets or answers.
        self.ambiguous_stress = {
            w for w, ps in self.prons.items() if any(sum(x.endswith("1") for x in p) > 1 for p in ps)
        }
        index: dict[tuple[str, ...], list[str]] = {}
        for word in sorted(self.prons.keys() - self.ambiguous_stress):
            for tail in self._tails[word]:
                index.setdefault(tail, []).append(word)

        # each rhyme group is stored once; a target's reference rhymes are its group minus itself and homophones
        self._common = {tail: tuple(w for w in words if w in self.eligible) for tail, words in index.items()}
        targets = []
        for word in sorted(self.eligible - self.ambiguous_stress):
            if len(word) < MIN_TARGET_LENGTH or len(self._tails[word]) != 1:
                continue  # too short, or a heteronym such as "read" whose variants rhyme differently
            (tail,) = self._tails[word]
            own = set(self.prons[word])
            excluded = frozenset(c for c in index[tail] if c == word or own & set(self.prons[c]))
            rhymes = [c for c in index[tail] if c not in excluded]
            common = [c for c in self._common[tail] if c not in excluded]
            if len(common) < 2:
                continue
            ending = spelled_ending(word)
            targets.append(
                TargetInfo(
                    word=word,
                    band=self.band[word],
                    tail=tail,
                    excluded=excluded,
                    total_rhymes=len(rhymes),
                    rhyme_mass=round(sum(_band_weight(self.band[c]) for c in rhymes), 3),
                    scarcity=0.0,
                    num_common=len(common),
                    num_spelled_differently=sum(not c.endswith(ending) for c in common),
                )
            )

        # scarcity: percentile rank of rhyme mass, 0 = most accessible rhymes, 100 = fewest
        ranked = sorted(targets, key=lambda t: (-t.rhyme_mass, t.word))
        last = max(len(ranked) - 1, 1)
        self.targets = {t.word: t._replace(scarcity=round(100 * i / last, 2)) for i, t in enumerate(ranked)}

    def reference_rhymes(self, info: TargetInfo, spelled_differently: bool) -> list[str]:
        """Common words that rhyme with the target (optionally only those spelled differently)."""
        ending = spelled_ending(info.word)
        return [
            c
            for c in self._common[info.tail]
            if c not in info.excluded and not (spelled_differently and c.endswith(ending))
        ]

    def _primary_tails(self, word: str) -> set[tuple[str, ...]]:
        """Rhyme tails from the last primary stress; for double-stressed words, from every primary stress."""
        if word not in self.ambiguous_stress:
            return self._tails[word]
        return {_normalize_tail(p[i:]) for p in self.prons[word] for i, x in enumerate(p) if x.endswith("1")}

    def classify(self, target: str, candidate: str) -> str:
        if candidate not in self.prons or target not in self.prons:
            return NEUTRAL
        if candidate == target or set(self.prons[target]) & set(self.prons[candidate]):
            return INVALID
        if self._primary_tails(target) & self._primary_tails(candidate):
            return NEUTRAL if {target, candidate} & self.ambiguous_stress else VALID
        all_target = self.prons[target] + tuple(self.suspect_prons.get(target, ()))
        all_candidate = self.prons[candidate] + tuple(self.suspect_prons.get(candidate, ()))
        for a in all_target:
            for b in all_candidate:
                ta, tb = _stress_tail(a, "1"), _stress_tail(b, "1")
                if ta is None or tb is None:
                    continue
                if a in self.suspect_prons.get(target, ()) or b in self.suspect_prons.get(candidate, ()):
                    if _normalize_tail(ta) == _normalize_tail(tb):
                        return NEUTRAL  # rhymes only under a pronunciation we do not trust
                if _merge_cot_caught(_normalize_tail(ta)) == _merge_cot_caught(_normalize_tail(tb)):
                    return NEUTRAL
                if _merge_pre_r(_normalize_tail(ta)) == _merge_pre_r(_normalize_tail(tb)):
                    return NEUTRAL  # same sound before R, written differently in CMUdict
                if _normalize_tail(_stress_tail(a, "12")) == _normalize_tail(_stress_tail(b, "12")):
                    return NEUTRAL
                # Matches if the stress fell elsewhere in either word (e.g. "narrator" for "skater", or the verb
                # "adduct" for "lucked", which CMUdict only lists as the noun). Stress varies, so do not penalize.
                if _unstressed_match(ta, b) or _unstressed_match(tb, a):
                    return NEUTRAL
        return INVALID


@lru_cache(maxsize=1)
def load_lexicon() -> RhymeLexicon:
    with get_data_file_path(DATA_FILE).open("rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as f:
        return RhymeLexicon(f.read().splitlines())


@dataclass
class RhymeConfig:
    """Configuration for the rhyme dataset.

    - min_num_rhymes / max_num_rhymes: how many rhymes the question asks for (K).
    - max_scarcity: upper bound on the target's scarcity percentile (0 = most accessible rhymes, 100 = fewest).
    - max_target_band: rarest SCOWL band the target word may come from (10 = most common, 60 = least).
    - spelling_rule_share: fraction of questions that only accept rhymes spelled differently from the target.
    """

    min_num_rhymes: int = 2
    max_num_rhymes: int = 3
    max_scarcity: float = 40.0
    max_target_band: int = 35
    spelling_rule_share: float = 0.0
    seed: Optional[int] = None
    size: int = 500

    def validate(self) -> None:
        assert 1 <= self.min_num_rhymes <= self.max_num_rhymes <= 20, "need 1 <= min_num_rhymes <= max_num_rhymes <= 20"
        assert 0 < self.max_scarcity <= 100, "max_scarcity must be in (0, 100]"
        assert 10 <= self.max_target_band <= 60, "max_target_band must be between 10 and 60"
        assert 0 <= self.spelling_rule_share <= 1, "spelling_rule_share must be in [0, 1]"


class RhymeDataset(ProceduralDataset):
    """Asks for K words that rhyme with a target word, checked against CMUdict."""

    def __init__(self, config: RhymeConfig):
        super().__init__(config=config, seed=config.seed, size=config.size)
        self.lexicon = load_lexicon()
        candidates = [
            t
            for _, t in sorted(self.lexicon.targets.items())
            if t.scarcity <= config.max_scarcity and t.band <= config.max_target_band
        ]
        modes = [
            m for m, used in ((False, config.spelling_rule_share < 1), (True, config.spelling_rule_share > 0)) if used
        ]
        self._pools: dict[tuple[int, bool], list[TargetInfo]] = {}
        for k in range(config.min_num_rhymes, config.max_num_rhymes + 1):
            for spelling in modes:
                pool = [t for t in candidates if (t.num_spelled_differently if spelling else t.num_common) >= k]
                if not pool:
                    raise ValueError(f"no target words satisfy this config for {k} rhymes (spelling rule: {spelling})")
                self._pools[(k, spelling)] = pool

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = Random(self.seed + idx)
        cfg = self.config
        k = rng.randint(cfg.min_num_rhymes, cfg.max_num_rhymes)
        spelling = rng.random() < cfg.spelling_rule_share
        info = rng.choice(self._pools[(k, spelling)])
        answers = rng.sample(self.lexicon.reference_rhymes(info, spelling), k)
        ending = spelled_ending(info.word)

        question = QUESTION_TEMPLATE.format(
            k=k,
            target=info.word,
            max_words=2 * k,
            spelling_rule=SPELLING_RULE.format(ending=ending) if spelling else "",
        )
        return {
            "question": question,
            "answer": ", ".join(answers),
            "metadata": {
                "source_dataset": DATASET_NAME,
                "source_index": idx,
                "target": info.word,
                "num_rhymes": k,
                "max_words": 2 * k,
                "spelling_rule": spelling,
                "forbidden_ending": ending if spelling else None,
                "target_band": info.band,
                "total_rhymes": info.total_rhymes,
                "common_rhymes": info.num_common,
                "rhyme_mass": info.rhyme_mass,
                "scarcity": info.scarcity,
                "difficulty": {
                    "num_rhymes": (cfg.min_num_rhymes, cfg.max_num_rhymes),
                    "max_scarcity": cfg.max_scarcity,
                    "max_target_band": cfg.max_target_band,
                    "spelling_rule_share": cfg.spelling_rule_share,
                },
            },
        }

    def judge(self, word: str, metadata: dict[str, Any]) -> str:
        verdict = self.lexicon.classify(metadata["target"], word)
        ending = metadata.get("forbidden_ending")
        if verdict == VALID and metadata.get("spelling_rule") and ending and word.endswith(ending):
            return INVALID
        return verdict

    def score_answer(self, answer: Optional[str], entry: dict[str, Any]) -> float:
        """Score = min(valid, K) / max(K, min(valid, K) + invalid).

        Neutral words are ignored, and correct words beyond K are free. Repeated words count as invalid.
        Listing more than 2K words scores 0.
        """
        if not isinstance(answer, str):
            return 0.0
        metadata = entry["metadata"]
        k = metadata["num_rhymes"]
        words = [_clean_word(w) for w in re.split(r"[,;\n]+", answer)]
        words = [w for w in words if w]
        if not words or len(words) > 2 * k:
            return 0.0

        seen: set[str] = set()
        valid = invalid = 0
        for word in words:
            if word in seen:
                invalid += 1
                continue
            seen.add(word)
            verdict = self.judge(word, metadata)
            if verdict == VALID:
                valid += 1
            elif verdict == INVALID:
                invalid += 1
        credited = min(valid, k)
        return credited / max(k, credited + invalid)


def _clean_word(text: str) -> str:
    text = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", text)
    return text.strip().strip("\"'`.!?*").strip().lower()


class RhymeCurriculum(BaseCurriculum):
    """Four dials, staggered so each level changes one or two of them."""

    def __init__(self):
        super().__init__(RhymeCurriculum.__name__, RhymeConfig)
        self._define_attributes(
            RangeAttributeDefinition(
                name="num_rhymes",
                levels=[2, 3, 3, 4, 4, 5, 5, 8, 8],
                description="How many rhymes the question asks for",
                lower_field_name="min_num_rhymes",
                upper_field_name="max_num_rhymes",
            ),
            ScalarAttributeDefinition(
                name="max_scarcity",
                field_name="max_scarcity",
                levels=[20, 20, 40, 40, 60, 60, 80, 80, 100],
                description="Highest scarcity percentile of the target's rhyme pool",
            ),
            ScalarAttributeDefinition(
                name="max_target_band",
                field_name="max_target_band",
                levels=[20, 20, 20, 35, 35, 50, 50, 60, 60],
                description="Rarest SCOWL band the target word may come from",
            ),
            ScalarAttributeDefinition(
                name="spelling_rule_share",
                field_name="spelling_rule_share",
                levels=[0.0, 0.0, 0.0, 0.0, 0.3, 0.3, 0.6, 0.6, 1.0],
                description="Share of questions that require rhymes spelled differently from the target",
            ),
        )


register_dataset(DATASET_NAME, RhymeDataset, RhymeConfig, RhymeCurriculum)

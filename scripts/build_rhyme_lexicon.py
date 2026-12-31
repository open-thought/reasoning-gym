"""Build reasoning_gym/data/rhyme_lexicon.txt.gz for the rhyme dataset.

Inputs (pinned versions):
  * CMU Pronouncing Dictionary, cmusphinx/cmudict commit 74790861f652b15e4ac49015a90074ad62a27690
    https://raw.githubusercontent.com/cmusphinx/cmudict/74790861f652b15e4ac49015a90074ad62a27690/cmudict.dict
  * SCOWL 2020.12.07 (the `final/` directory of the release tarball)
    https://downloads.sourceforge.net/project/wordlist/SCOWL/2020.12.07/scowl-2020.12.07.tar.gz
  * Optional: a list of offensive words, one per line. We used the English list from
    https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words (CC BY 4.0).
    It only decides which words may be used as prompt targets or reference answers; it is not shipped.

Output format, one line per word:
    <word> <scowl_band> <eligible> <pronunciation>[|<pronunciation>...]
where scowl_band is the smallest SCOWL size list containing the word (10 = most common, 80 = rarest kept)
and eligible is 1 if the word may appear as a target or in a reference answer.

Usage:
    python scripts/build_rhyme_lexicon.py CMUDICT SCOWL_FINAL_DIR [--offensive FILE] [--out PATH]
"""

import argparse
import gzip
import re
from pathlib import Path

WORD_LISTS = {"english-words", "american-words"}
MAX_ANSWER_BAND = 80  # words a model may answer with
MAX_ELIGIBLE_BAND = 60  # words that may be a target or part of a reference answer
WORD_RE = re.compile(r"[a-z]+")


def load_scowl_bands(final_dir: Path) -> dict[str, int]:
    bands: dict[str, int] = {}
    for path in final_dir.iterdir():
        kind, _, size = path.name.rpartition(".")
        if kind not in WORD_LISTS or not size.isdigit() or int(size) > MAX_ANSWER_BAND:
            continue
        for word in path.read_text(encoding="latin-1").split():
            if WORD_RE.fullmatch(word):
                bands[word] = min(bands.get(word, 999), int(size))
    return bands


def load_cmudict(path: Path) -> dict[str, list[str]]:
    prons: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        word, *phones = line.split()
        word = re.sub(r"\(\d+\)$", "", word)
        if WORD_RE.fullmatch(word) and any(p.endswith("1") for p in phones):
            prons.setdefault(word, []).append(" ".join(phones))
    return prons


def is_offensive(word: str, offensive: set[str]) -> bool:
    stems = {word, re.sub(r"(es|s|ed|ing|er|ers)$", "", word)}
    return bool(stems & offensive)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmudict", type=Path)
    parser.add_argument("scowl_final", type=Path)
    parser.add_argument("--offensive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("reasoning_gym/data/rhyme_lexicon.txt.gz"))
    args = parser.parse_args()

    bands = load_scowl_bands(args.scowl_final)
    prons = load_cmudict(args.cmudict)
    offensive = set()
    if args.offensive:
        offensive = {w.strip().lower() for w in args.offensive.read_text(encoding="utf-8").splitlines() if w.strip()}

    lines = []
    for word in sorted(prons.keys() & bands.keys()):
        eligible = int(bands[word] <= MAX_ELIGIBLE_BAND and not is_offensive(word, offensive))
        lines.append(f"{word} {bands[word]} {eligible} {'|'.join(prons[word])}")

    data = ("\n".join(lines) + "\n").encode("utf-8")
    args.out.write_bytes(gzip.compress(data, compresslevel=9, mtime=0))
    print(f"wrote {len(lines)} words to {args.out} ({args.out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()

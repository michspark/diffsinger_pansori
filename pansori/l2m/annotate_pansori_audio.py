#!/usr/bin/env python3
"""Append confidently identified jangdan labels to Pansori audio filenames.

The source lyric files contain many section-level markers, while a number of
audio files span more than one marked section.  This script therefore uses an
explicit, reviewed mapping of audio UUID prefixes to one marker.  Files that
are already labelled or are not in the mapping are left untouched.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


LYRICS_DIR = Path("/home/sangheon/Desktop/Pansori_Data/Lyrics")
AUDIO_DIR = Path("/home/sangheon/Desktop/Pansori_Data/Audio")


# The prefix is the UUID-like part at the start of each audio filename.
# Labels are copied from the corresponding lyric marker, with spaces removed
# where needed so they are safe and readable in a filename.
OVERRIDES: dict[str, str] = {
    # 춘향가
    "01ed19bb": "자진모리",
    "1930d2b7": "진양조",
    "1c617b0e": "중중모리",
    "237b8ba9": "진양조",
    "4b60971a": "자진모리",
    "828e5688": "중모리",
    "8a8f46f7": "중모리",
    "a40c9efd": "자진중모리",
    "a7a58e51": "중중모리",
    "ab3f8f86": "진양조",
    "b90abb2b": "자진모리",
    "c737ded3": "진양조",
    "d19e5ebb": "중모리",
    "d3e50daf": "중모리",
    "e64a9ed2": "중중모리",
    "e8745e61": "진양조",
    "ef2e29ae": "중모리",
    "f1dfa571": "중모리",
    "f227bc1b": "중중모리",
    "f5c7134a": "중모리",
    "f8bb8ae4": "휘모리",
    "fb24a4c1": "진양조",
    "fb34b83f": "중중모리",
    "ff2f07d4": "진양조",

    # 흥보가
    "0b374d66": "중모리",
    "133262b6": "중중모리",
    "27d8a4ab": "중중모리",
    "33cfb289": "중중모리",
    "3fdb5565": "중중모리",
    "44f2e16f": "중중모리",
    "48e0d92c": "진양",
    "7ebfa2ad": "엇모리",
    "80b75385": "진양",
    "9543906e": "진양",
    "a3e4af5c": "진양",
    "aa05b4c6": "휘모리",
    "b5758427": "중중모리",
    "b778b340": "중모리",
    "bec4d5dd": "중중모리",
    "cdff4356": "엇모리",
    "e353ec67": "자진모리",

    # 수궁가
    "02b8fd02": "엇중모리",
    "0b176338": "중모리",
    "2f7c21d8": "중중모리",
    "4dd86e2d": "중중모리",
    "8f9af8df": "자진중모리",
    "970644ca": "중모리",
    "cfc72e4f": "진양",
    "d7ec123c": "중모리",
    "f08ca092": "중모리",
    "f2a9b842": "진양",
    "f3ab80f1": "중모리",

    # 심청가
    "0739e765": "진양조",
    "119a688d": "진양조",
    "13340031": "중모리",
    "428fb198": "중중머리",
    "45791293": "느린중중머리",
    "46e3f027": "진양조",
    "50137793": "진양조",
    "52bdc9fb": "중중머리",
    "558e77e5": "휘모리",
    "5be7b760": "진양조",
    "8b922b07": "중중머리",
    "8d9e1dbf": "잦은머리",
    "91e56d99": "진양조",
    "91fbb766": "중머리",
    "9c46dae2": "중머리",
    "a136031e": "잦은머리",
    "a1cdf41e": "중모리",
    "a3bce692": "중머리",
    "a81aa138": "진양조",
    "aa52cff6": "엇중머리",
    "b839d8da": "느린중중머리",
    "b9153262": "중중머리",
    "c3c28013": "엇중머리",
    "c9f91d52": "진양조",
    "d3bd63a4": "중중머리",
    "d44ce510": "잦은머리",
    "d673eedb": "휘모리",
    "f3bd2bc7": "중중머리",
    "f99bf5e1": "세마치",
    "fe9992ba": "늦은중머리",

    # 적벽가
    "03abdd70": "중머리",
    "04e5069a": "엇머리",
    "05a99d1c": "자진머리",
    "0781e3a9": "중머리",
    "13d30d2c": "자진머리",
    "1439bccf": "엇중머리",
    "14f0079f": "중머리",
    "1c55c3a4": "중중머리",
    "1f44fa97": "중머리",
    "2506a6f7": "중중머리",
    "295f3bef": "진양조",
    "30a42ae8": "진양조",
    "312f75a1": "엇머리",
    "31972604": "자진머리",
    "36953a13": "중중머리",
    "3a220190": "중중머리",
    "3c7f503a": "중중머리",
    "4597caf5": "엇머리",
    "4ddc32d8": "중중머리",
    "55906ae9": "진양조",
    "5749655c": "중중머리",
    "608e81d1": "중머리",
    "634e2b30": "엇머리",
    "64689dfe": "중중머리",
    "6ca563de": "중머리",
    "7cdb0758": "중머리",
    "7d25a081": "중머리",
    "86d70db5": "중중머리",
    "9d2e4f01": "중머리",
    "a03578c2": "자진머리",
    "a70704c9": "진양조",
    "abd9258f": "자진머리",
    "ac57aff1": "중머리",
    "ad9a7d4e": "중머리",
    "af8ca23c": "자진머리",
    "b547b7f4": "자진머리",
    "b7b86430": "진양조",
    "b8984760": "엇머리",
    "be7debf2": "진양조",
    "bf61270b": "중머리",
    "bfdf4192": "중머리",
    "c642cab9": "중머리",
    "cb8652a8": "중머리",
    "d850e000": "중머리",
    "dabbff5f": "자진머리",
    "e08e1f1e": "중머리",
    "e4338e78": "중머리",
    "e7c45f5c": "엇머리",
    "eac8fad9": "엇머리",
    "ede43ba5": "중머리",
    "f5c3b554": "진양조",
    "f69775a1": "중머리",
    "fe30b83c": "진양조",
}


# Existing labels in the audio corpus.  We intentionally do not treat plain
# "중" or "창조" as a jangdan marker.
EXISTING_LABEL_RE = re.compile(
    r"(?:아니리|진양|세마치|"
    r"(?:늦은|느린|잦은|자진|엇|단|평)?중(?:중)?(?:모리|머리|몰이)|"
    r"(?:늦은|느린|잦은|자진|엇|단|평)?(?:모리|머리|몰이)|"
    r"휘(?:모리|몰이))"
)


def already_labelled(path: Path) -> bool:
    return bool(EXISTING_LABEL_RE.search(path.stem))


def prefix_for(path: Path) -> str:
    return path.stem[:8].lower()


def build_plan() -> list[tuple[Path, Path, str]]:
    if not LYRICS_DIR.is_dir():
        raise FileNotFoundError(f"Lyrics directory not found: {LYRICS_DIR}")
    if not AUDIO_DIR.is_dir():
        raise FileNotFoundError(f"Audio directory not found: {AUDIO_DIR}")

    plan: list[tuple[Path, Path, str]] = []
    for source in sorted(AUDIO_DIR.glob("*.wav")):
        if already_labelled(source):
            continue
        label = OVERRIDES.get(prefix_for(source))
        if not label:
            continue
        destination = source.with_name(f"{source.stem}_{label}{source.suffix}")
        plan.append((source, destination, label))
    return plan


def validate_plan(plan: list[tuple[Path, Path, str]]) -> None:
    destinations: set[Path] = set()
    for source, destination, _ in plan:
        if destination in destinations:
            raise RuntimeError(f"Duplicate destination in plan: {destination.name}")
        destinations.add(destination)
        if destination.exists():
            raise RuntimeError(
                f"Destination already exists; refusing to overwrite: {destination.name}"
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually rename files. Without this flag, only print the plan.",
    )
    args = parser.parse_args()

    plan = build_plan()
    validate_plan(plan)

    print(f"Lyrics source: {LYRICS_DIR}")
    print(f"Audio target:  {AUDIO_DIR}")
    print(f"Planned renames: {len(plan)}")
    for source, destination, label in plan:
        print(f"{source.name} -> {destination.name} [{label}]")

    if not args.apply:
        print("Dry run only. Re-run with --apply to rename these files.")
        return 0

    for source, destination, _ in plan:
        source.rename(destination)
    print(f"Renamed {len(plan)} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

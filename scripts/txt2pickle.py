#!/usr/bin/env python3
import argparse
import pickle
from pathlib import Path
from typing import Iterable, Set

def txt_to_pickle(txt_files: Iterable[Path], pkl_file: Path) -> None:
    words: Set[str] = set()
    for txt_file in txt_files:
        with open(txt_file, "r", encoding="utf-8") as f:
            for line in f:
                word = line.strip()
                if word:
                    words.add(word)

    with open(pkl_file, "wb") as f:
        pickle.dump(words, f)

    print(f"✅ Saved {len(words):,} unique words to {pkl_file}")

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert one or more TXT wordlist files to a single Pickle set."
    )
    parser.add_argument(
        "txt_files", nargs="+", type=Path, help="Input text files (one word per line)"
    )
    parser.add_argument(
        "-o", "--output", type=Path, required=True, help="Output pickle file"
    )

    args = parser.parse_args()
    txt_to_pickle(args.txt_files, args.output)

if __name__ == "__main__":
    main()

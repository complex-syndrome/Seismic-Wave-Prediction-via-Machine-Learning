#!/usr/bin/env python3

# DISCLAIMER:
# This is considered external and not related to the program flow itself, for convenience use only
# Check if your dependencies exist before running this
# This script is meant to pair with generate_submissions.fish, needs some fixes before directly using on out/submissions/*

import argparse
import json
from pathlib import Path


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "-t", "--target", help="Directory to recursively convert", default="out/plot/"
    )
    ap.add_argument(
        "--dry",
        help="Dry run the program",
        action="store_true",
    )
    ap.add_argument(
        "--out",
        help="Program output file",
    )
    ap.add_argument("-n", help="How many N largest features", type=int, default=15)
    return ap.parse_args()


def get_best_features(p: Path) -> set[str]:
    if p.suffix != ".json":
        raise NotImplementedError

    if args.dry:
        print(f"Fetching best features from: {p.resolve()}")
        return set()

    with open(p, "r") as f:
        imp = json.load(f)["feature_importance"]

        if args.n:
            return set(
                sorted(imp.keys(), key=lambda kv: kv[1], reverse=True)[: int(args.n)]
            )
        else:
            return set(imp.keys())


def main():
    s = set()
    files = list(target.rglob("export.json"))
    for f in files:
        bf = get_best_features(f)
        s.update(bf)

    r = "\n".join(s)

    if args.out:
        Path(args.out).write_text(r)
        print(f"Best features are saved into {args.out}")
    else:
        print("The best features are:")
        print(r)
        print(f"{len(s)} features can be used")


if __name__ == "__main__":
    args = parse_args()
    target = Path(args.target)
    if not target.exists():
        raise FileNotFoundError(f"Path `{target.resolve()}` not found.")
    main()

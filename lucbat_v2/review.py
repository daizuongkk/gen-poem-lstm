"""Aggregate independently completed blind human-review sheets without imputing missing ratings."""
from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from .common import read_json, write_json

DIMENSIONS = ("fluency_1_5", "coherence_1_5", "theme_1_5", "imagery_1_5")


def aggregate(key_path: Path, sheets: list[Path]) -> dict:
    key = read_json(key_path)
    ratings: dict = {}
    for sheet in sheets:
        with sheet.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"id", "reviewer", *DIMENSIONS}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing review columns: {sheet}")
            for row in reader:
                item = row["id"]
                if item not in key:
                    raise ValueError(f"Unknown blind ID: {item}")
                raw = [row[d].strip() for d in DIMENSIONS]
                if not any(raw):
                    continue
                reviewer = row["reviewer"].strip()
                if not reviewer or not all(v in {"1", "2", "3", "4", "5"} for v in raw):
                    raise ValueError(f"Provide reviewer ID and all four integer scores 1–5: {item}")
                if key[item]["error"]:
                    raise ValueError(f"Do not rate a failed generation: {item}")
                pair = (item, reviewer)
                if pair in ratings:
                    raise ValueError(f"Duplicate item/reviewer: {pair}")
                ratings[pair] = tuple(map(int, raw))
    if not ratings:
        raise ValueError("No completed human ratings. Do not invent or impute ratings.")

    by_item = defaultdict(list)
    for (item, reviewer), values in ratings.items():
        by_item[item].append(values)
    by_mode = defaultdict(list)
    for item, meta in key.items():
        by_mode[meta["mode"]].append(item)

    result = {
        "completed_item_reviewer_records": len(ratings),
        "unique_reviewers": len({r for _, r in ratings}),
        "rating_unit": "mean per poem, then aggregate poem means equally; failures/missing reported separately",
        "modes": {},
    }
    for mode, items in sorted(by_mode.items()):
        scored = [item for item in items if item in by_item]
        eligible = [item for item in items if not key[item]["error"]]
        entry = {
            "attempts": len(items),
            "generation_failures": len(items) - len(eligible),
            "scored_poems": len(scored),
            "unscored_successful_poems": len(eligible) - len(scored),
            "poems_with_at_least_three_reviewers": sum(len(by_item[i]) >= 3 for i in scored),
            "dimensions": {},
        }
        for idx, dim in enumerate(DIMENSIONS):
            means = [statistics.mean(r[idx] for r in by_item[i]) for i in scored]
            diffs = []
            for item in scored:
                scores = [r[idx] for r in by_item[item]]
                diffs.extend(abs(a - b) for j, a in enumerate(scores) for b in scores[j+1:])
            entry["dimensions"][dim] = {
                "mean": statistics.mean(means) if means else None,
                "median": statistics.median(means) if means else None,
                "stdev": statistics.stdev(means) if len(means) > 1 else None,
                "mean_absolute_pairwise_reviewer_difference": statistics.mean(diffs) if diffs else None,
                "paired_ratings": len(diffs),
            }
        result["modes"][mode] = entry
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--key", required=True, type=Path)
    p.add_argument("--sheets", nargs="+", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    result = aggregate(a.key, a.sheets)
    write_json(a.output, result)
    print("Human-review summary:", a.output)


if __name__ == "__main__":
    main()

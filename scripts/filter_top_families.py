import argparse
from collections import Counter
import json
from pathlib import Path


def records(paths):
    for path in paths:
        print(f"Reading {path.name}", flush=True)
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                try:
                    yield json.loads(line), line
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from error


def eligible(row):
    family = row.get("family")
    return (
        row.get("file_type") == "Win32"
        and row.get("label") == 1
        and isinstance(family, str)
        and bool(family.strip())
    )


def build(data_dir, output_dir, top_k=10, validation_weeks=8):
    train_paths = sorted(data_dir.glob("*_Win32_train.jsonl"))
    test_paths = sorted(data_dir.glob("*_Win32_test.jsonl"))
    if not test_paths or not 0 < validation_weeks < len(train_paths):
        raise ValueError("Need Win32 train/test shards and fewer validation weeks than training weeks")
    fit_paths = train_paths[:-validation_weeks]
    val_paths = train_paths[-validation_weeks:]
    # ISO dates in official filenames sort chronologically.
    if train_paths[-1].name[:10] >= test_paths[0].name[:10]:
        raise ValueError("Training and test shard dates overlap")
    counts = Counter(row["family"] for row, _ in records(fit_paths) if eligible(row))
    families = sorted(counts, key=lambda name: (-counts[name], name))[:top_k]
    if top_k < 1 or len(families) < top_k:
        raise ValueError(f"Need {top_k} labeled families; found {len(counts)}")
    family_to_id = {family: index for index, family in enumerate(families)}
    # Refuse to overwrite an existing result, including an interrupted run.
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "selection": "Top families by malicious Win32 count in fitting split only",
        "validation_weeks": validation_weeks,
        "family_to_id": family_to_id,
        "fitting_family_counts": dict(counts.most_common()),
        "splits": {},
    }
    for split, paths in (("train", fit_paths), ("validation", val_paths), ("test", test_paths)):
        retained = Counter()
        scanned = 0
        with (output_dir / f"{split}.jsonl").open("w", encoding="utf-8") as destination:
            for row, line in records(paths):
                scanned += 1
                if eligible(row) and row["family"] in family_to_id:
                    destination.write(line if line.endswith("\n") else line + "\n")
                    retained[row["family"]] += 1
        manifest["splits"][split] = {
            "source_files": [path.name for path in paths],
            "scanned": scanned,
            "retained": sum(retained.values()),
            "per_family": {family: retained[family] for family in families},
        }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({split: info["per_family"] for split, info in manifest["splits"].items()}, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/win32_top10"))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--validation-weeks", type=int, default=8)
    args = parser.parse_args()
    build(args.data_dir, args.output_dir, args.top_k, args.validation_weeks)


if __name__ == "__main__":
    main()

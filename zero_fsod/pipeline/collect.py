#!/usr/bin/env python
"""CLI: collect the best per-domain alias-search pickles into one aggregate.zip.

Pure file-shuffling: reads each domain's alias-search result JSON, follows its
``best_metrics_path`` to the winning ``.pkl``, copies them into one directory and
zips them flat. No detector involved.
"""
import argparse
import json
import shutil
import zipfile
from pathlib import Path

DEFAULT_SEARCH_PATH = Path("alias_search_runs/results/zero2_2")
DEFAULT_COLLECT_PATH = Path("submit/zero2.2/text_with_alias_search")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect the best per-domain alias-search submission pickles and "
            "build a flat aggregate.zip."
        )
    )
    parser.add_argument(
        "--search-path", type=Path, default=DEFAULT_SEARCH_PATH,
        help="Directory containing per-domain alias-search result JSON files.",
    )
    parser.add_argument(
        "--collect-path", type=Path, default=DEFAULT_COLLECT_PATH,
        help="Directory where copied .pkl files and aggregate.zip are written.",
    )
    parser.add_argument(
        "--clean", action="store_true",
        help="Remove existing .pkl files and aggregate.zip from --collect-path before writing.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def domain_from_result(path: Path, payload: dict) -> str:
    if payload.get("domain"):
        return payload["domain"]
    stem = path.stem
    if "_k" in stem:
        stem = stem.rsplit("_k", 1)[0]
    return stem


def resolve_best_pickle(result_path: Path, payload: dict, domain: str) -> Path:
    metrics_value = payload.get("best_metrics_path")
    if not metrics_value:
        raise ValueError(f"{result_path} is missing best_metrics_path")

    metrics_path = Path(metrics_value)
    if not metrics_path.is_absolute():
        metrics_path = result_path.parent / metrics_path

    best_dir = metrics_path.parent
    expected_pickle = best_dir / f"{domain}.pkl"
    if expected_pickle.is_file():
        return expected_pickle

    pickle_paths = sorted(best_dir.glob("*.pkl"))
    if len(pickle_paths) == 1:
        return pickle_paths[0]
    if not best_dir.exists():
        raise FileNotFoundError(f"Best metrics directory does not exist: {best_dir}")
    raise FileNotFoundError(
        f"Could not find exactly one best pickle for {domain} under {best_dir}"
    )


def collect_best_pickles(results_dir: Path) -> list[tuple[str, Path]]:
    result_paths = sorted(results_dir.glob("*.json"))
    if not result_paths:
        raise FileNotFoundError(f"No result JSON files found under {results_dir}")

    selected: list[tuple[str, Path]] = []
    seen_domains: set[str] = set()
    for result_path in result_paths:
        payload = load_json(result_path)
        domain = domain_from_result(result_path, payload)
        if domain in seen_domains:
            raise ValueError(f"Duplicate domain in result JSON files: {domain}")
        seen_domains.add(domain)
        selected.append((domain, resolve_best_pickle(result_path, payload, domain)))
    return selected


def clean_output_dir(output_dir: Path) -> None:
    if not output_dir.exists():
        return
    for pickle_path in output_dir.glob("*.pkl"):
        pickle_path.unlink()
    zip_path = output_dir / "aggregate.zip"
    if zip_path.exists():
        zip_path.unlink()


def copy_pickles(selected: list[tuple[str, Path]], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    copied_paths = []
    for domain, source_path in selected:
        destination_path = output_dir / f"{domain}.pkl"
        shutil.copy2(source_path, destination_path)
        copied_paths.append(destination_path)
    return copied_paths


def write_aggregate_zip(pickle_paths: list[Path], output_dir: Path) -> Path:
    zip_path = output_dir / "aggregate.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for pickle_path in sorted(pickle_paths, key=lambda path: path.name):
            archive.write(pickle_path, pickle_path.name)
    return zip_path


def main() -> None:
    args = parse_args()
    selected = collect_best_pickles(args.search_path)
    if args.clean:
        clean_output_dir(args.collect_path)
    copied_paths = copy_pickles(selected, args.collect_path)
    zip_path = write_aggregate_zip(copied_paths, args.collect_path)
    print(f"Copied {len(copied_paths)} pickle files to {args.collect_path}")
    print(f"Wrote {zip_path}")


if __name__ == "__main__":
    main()

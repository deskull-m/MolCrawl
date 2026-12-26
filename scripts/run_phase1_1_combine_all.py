"""Build the OrganiX13 input for the packed BERT and GPT-2 datasets."""

import argparse
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from molcrawl.data.compounds.dataset.dataset_config import CompoundDatasetType, get_dataset_info

OUTPUT = "OrganiX13.parquet"


def check_inputs(root: Path) -> None:
    sources = [
        get_dataset_info(kind).get_raw_path(root)
        for kind in CompoundDatasetType
        if kind != CompoundDatasetType.GUACAMOL
    ]
    missing = [str(path) for path in sources if not path.is_file() or not path.stat().st_size]
    if missing:
        raise FileNotFoundError("Missing or empty OrganiX13 inputs:\n" + "\n".join(missing))


def build(root: Path, destination: Path) -> None:
    import pyarrow.parquet as pq

    from molcrawl.data.compounds.dataset.organix13.combine_all import combine_all

    destination.mkdir(parents=True, exist_ok=True)
    # Keep incomplete output out of the packer's input path.
    with TemporaryDirectory(dir=destination) as staging:
        combine_all(str(root), staging)
        result = Path(staging) / OUTPUT
        meta = pq.read_metadata(result)
        if not meta.num_rows or "smiles" not in meta.schema.names:
            raise ValueError("Expected a nonempty OrganiX13 table with a smiles column")
        # Publish only if no concurrent job has claimed the target.
        if os.name == "nt":
            result.rename(destination / OUTPUT)  # Windows rename refuses an existing file.
        else:
            os.link(result, destination / OUTPUT)
        logging.info("Wrote %s rows to %s", meta.num_rows, destination / OUTPUT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Check source files without loading them")
    args = parser.parse_args()
    source = os.environ.get("LEARNING_SOURCE_DIR")
    if not source:
        parser.error("Set LEARNING_SOURCE_DIR to the parent of compounds/")
    root = Path(source).resolve() / "compounds"
    destination = Path(os.environ.get("ORGANIX13_DIR") or root / "organix13").resolve()
    logging.basicConfig(level=logging.INFO)
    try:
        check_inputs(root)
    except FileNotFoundError as error:
        parser.error(str(error))
    if args.check_only:
        logging.info("Found all source files under %s", root / "data")
        return
    if (destination / OUTPUT).exists():
        parser.error(f"{destination / OUTPUT} exists. Choose a fresh ORGANIX13_DIR.")
    build(root, destination)


if __name__ == "__main__":
    main()

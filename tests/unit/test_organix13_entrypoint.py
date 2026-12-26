"""Exercise the merge preflight without downloading datasets."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from molcrawl.data.compounds.dataset.dataset_config import CompoundDatasetType, get_dataset_info
from scripts.run_phase1_1_combine_all import build

REPO = Path(__file__).resolve().parents[2]


class MergePreflightTest(unittest.TestCase):
    def invoke(self, source, *args):
        env = dict(os.environ, LEARNING_SOURCE_DIR=str(source), ORGANIX13_DIR="", PYTHONPATH=str(REPO))
        return subprocess.run(
            [sys.executable, str(REPO / "scripts/run_phase1_1_combine_all.py"), *args],
            env=env, capture_output=True, text=True, check=False,
        )

    def test_missing_root(self):
        self.assertIn("Set LEARNING_SOURCE_DIR", self.invoke("").stderr)

    def test_inputs_and_existing_output(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "compounds"
            result = self.invoke(temp, "--check-only")
            self.assertIn("zinc_processed.parquet", result.stderr)
            self.assertIn("opv.parquet", result.stderr)
            for kind in CompoundDatasetType:
                if kind != CompoundDatasetType.GUACAMOL:
                    path = get_dataset_info(kind).get_raw_path(root)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"fixture")
            result = self.invoke(temp, "--check-only")
            self.assertEqual(result.returncode, 0, result.stderr)
            output = root / "organix13" / "OrganiX13.parquet"
            self.assertFalse(output.parent.exists())
            output.parent.mkdir()
            output.write_bytes(b"original")
            self.assertIn("exists", self.invoke(temp).stderr)
            self.assertEqual(output.read_bytes(), b"original")

    def test_publish_validated_output_only(self):
        parquet = Mock()
        merge = Mock()
        modules = {
            "pyarrow": Mock(parquet=parquet),
            "pyarrow.parquet": parquet,
            "molcrawl.data.compounds.dataset.organix13.combine_all": merge,
        }

        def write_fixture(root, staging):
            (Path(staging) / "OrganiX13.parquet").write_bytes(b"fixture")

        merge.combine_all.side_effect = write_fixture
        with TemporaryDirectory() as temp, patch.dict(sys.modules, modules):
            root = Path(temp)
            target = root / "custom output"
            output = target / "OrganiX13.parquet"
            metadata = parquet.read_metadata.return_value
            metadata.schema.names = ["smiles"]
            metadata.num_rows = 0
            with self.assertRaises(ValueError):
                build(root, target)
            self.assertEqual(list(target.iterdir()), [])
            metadata.num_rows = 1
            build(root, target)
            self.assertEqual(output.read_bytes(), b"fixture")
            with self.assertRaises(FileExistsError):
                build(root, target)

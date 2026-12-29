import tempfile
import unittest
from pathlib import Path

import model_integrity


class ModelIntegrityTests(unittest.TestCase):
    def test_manifest_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.onnx").write_bytes(b"onnx-data")
            (root / "b.onnx").write_bytes(b"other-data")
            manifest_path = model_integrity.write_manifest(root, root / "manifest.json")
            self.assertEqual(model_integrity.verify_manifest(root, manifest_path), [])

    def test_detects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.onnx").write_bytes(b"onnx-data")
            manifest_path = model_integrity.write_manifest(root, root / "manifest.json")
            (root / "a.onnx").write_bytes(b"tampered")
            problems = model_integrity.verify_manifest(root, manifest_path)
            self.assertEqual(len(problems), 1)
            self.assertIn("checksum mismatch", problems[0])


if __name__ == "__main__":
    unittest.main()
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from inference import load_metadata, open_rgb, predict_image, sha256_file, top_predictions


class InferenceTests(unittest.TestCase):
    def test_rgb_conversion(self):
        buffer = io.BytesIO()
        Image.new("RGBA", (7, 11), (23, 34, 45, 255)).save(buffer, format="PNG")
        buffer.seek(0)
        image = open_rgb(buffer)
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (7, 11))

    def test_scores_sorted(self):
        scores = top_predictions([0.2, 0.7, 0.1], ["Bean", "Carrot", "Papaya"])
        self.assertEqual([name for name, _ in scores], ["Carrot", "Bean", "Papaya"])
        self.assertEqual(scores[0][1], 0.7)

    def test_wrong_shape_rejected(self):
        with self.assertRaises(ValueError):
            top_predictions([1.0], ["A", "B"])

    def test_invalid_softmax_rejected(self):
        with self.assertRaises(ValueError):
            top_predictions([0.9, 0.8], ["A", "B"])

    def test_metadata_pairing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model_file = root / "model.keras"
            model_file.write_bytes(b"model-checksum-test-fixture")
            meta = {"class_names": ["Carrot", "Papaya"], "image_size": [160, 160],
                    "input_range": [0, 255], "model_sha256": sha256_file(model_file)}
            (root / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            self.assertEqual(load_metadata(root)["class_names"], ["Carrot", "Papaya"])
            model_file.write_bytes(b"wrong-model")
            with self.assertRaisesRegex(ValueError, "do not match"):
                load_metadata(root)

    def test_preprocessing_contract_with_fake_runtime(self):
        class FakeTF:
            float32 = np.float32
            @staticmethod
            def convert_to_tensor(array, dtype):
                return np.asarray(array, dtype=dtype)
            class image:
                @staticmethod
                def resize(tensor, size, method):
                    assert method == "bilinear"
                    assert tensor.max() == 255
                    return np.full((*size, 3), tensor.max(), dtype=np.float32)
            @staticmethod
            def expand_dims(tensor, axis):
                return np.expand_dims(tensor, axis)
        def model(tensor, training):
            self.assertEqual(tensor.shape, (1, 160, 160, 3))
            self.assertEqual(float(tensor.max()), 255.0)
            self.assertFalse(training)
            return [[0.1, 0.9]]
        response = predict_image(model, Image.new("RGB", (8, 9), (255, 0, 0)),
                                 {"image_size": [160, 160], "class_names": ["A", "B"]}, FakeTF())
        self.assertEqual(response[0][0], "B")


if __name__ == "__main__":
    unittest.main()

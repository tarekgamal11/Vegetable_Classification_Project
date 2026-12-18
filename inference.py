from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MAX_PIXELS = 25_000_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_metadata(folder: Path) -> dict:
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    names = metadata.get("class_names")
    size = metadata.get("image_size")
    if not isinstance(names, list) or len(names) < 2 or not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names):
        raise ValueError("Class names are missing, duplicated or invalid.")
    if not isinstance(size, list) or len(size) != 2 or not all(type(n) is int and n > 0 for n in size):
        raise ValueError("Invalid image size in metadata.")
    if metadata.get("input_range") != [0, 255]:
        raise ValueError("Unexpected model preprocessing contract.")
    if metadata.get("model_sha256") != sha256_file(folder / "model.keras"):
        raise ValueError("The model and metadata do not match. Extract them from the same Colab export.")
    return metadata


def open_rgb(file) -> Image.Image:
    with Image.open(file) as image:
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Please choose an image smaller than 25 megapixels.")
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")


def top_predictions(probabilities, class_names, k=3):
    scores = np.asarray(probabilities, dtype=float)
    if scores.shape != (len(class_names),) or not np.all(np.isfinite(scores)):
        raise ValueError("Model outputs do not match the saved classes.")
    if np.any(scores < -1e-6) or np.any(scores > 1.000001) or not np.isclose(scores.sum(), 1.0, atol=1e-4):
        raise ValueError("The model did not return valid softmax probabilities.")
    indices = np.argsort(-scores, kind="stable")[:min(k, len(scores))]
    return [(class_names[i], float(scores[i])) for i in indices]


def predict_image(model, image: Image.Image, metadata: dict, tf):
    # Matches image_dataset_from_directory(..., interpolation='bilinear').
    tensor = tf.convert_to_tensor(np.asarray(image), dtype=tf.float32)
    resized = tf.image.resize(tensor, metadata["image_size"], method="bilinear")
    # Model contains its own Rescaling(1/255). Do not divide here.
    output = model(tf.expand_dims(resized, 0), training=False)
    scores = np.asarray(output)[0]
    return top_predictions(scores, metadata["class_names"])

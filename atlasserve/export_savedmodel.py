from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from .config import DEFAULT_MODEL_DIR, DEFAULT_SAVED_MODEL_DIR


class RerankerModule(tf.Module):
    def __init__(self, model: tf.keras.Model):
        super().__init__()
        self.model = model

    @tf.function(input_signature=[tf.TensorSpec(shape=[None, 6], dtype=tf.float32, name="features")])
    def serving_default(self, features: tf.Tensor) -> dict[str, tf.Tensor]:
        return {"scores": self.model(features, training=False)}


def export(model_dir: str | Path = DEFAULT_MODEL_DIR, export_dir: str | Path = DEFAULT_SAVED_MODEL_DIR) -> None:
    model = tf.keras.models.load_model(Path(model_dir) / "keras_model.keras")
    module = RerankerModule(model)
    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)
    tf.saved_model.save(module, export_path, signatures={"serving_default": module.serving_default})


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the reranker to TensorFlow SavedModel format.")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--export-dir", default=str(DEFAULT_SAVED_MODEL_DIR))
    args = parser.parse_args()
    export(args.model_dir, args.export_dir)
    print(f"Exported SavedModel to {args.export_dir}")


if __name__ == "__main__":
    main()

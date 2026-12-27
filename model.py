"""MNIST-12 from https://huggingface.co/onnxmodelzoo/mnist-12."""
from hashlib import sha256
from pathlib import Path
from threading import Lock

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

WEIGHTS = Path(__file__).parent / "artifacts" / "mnist-12.onnx"
CHECKSUM = "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd"
INPUT = {"name": "image", "shape": [1, 1, 28, 28], "datatype": "FP32"}
OUTPUT = {"name": "logits", "shape": [1, 10], "datatype": "FP32"}
NAME, VERSION = "mnist", "1"


class MNIST:
    def __init__(self):
        raw = WEIGHTS.read_bytes()
        if sha256(raw).hexdigest() != CHECKSUM:
            raise RuntimeError("MNIST-12 checksum mismatch")
        graph = onnx.load_model_from_string(raw)
        onnx.checker.check_model(graph)
        self.runner = ReferenceEvaluator(graph)
        self.input_name, = self.runner.input_names
        self.lock = Lock()
        self.predict([0.0] * 784)

    def predict(self, pixels):
        with np.errstate(over="ignore", invalid="ignore"):
            x = np.asarray(pixels, dtype=np.float32).reshape(INPUT["shape"])
            if not np.isfinite(x).all():
                raise ValueError("Invalid FP32 input")
            with self.lock:
                scores, = self.runner.run(None, {self.input_name: x})
        if list(scores.shape) != OUTPUT["shape"] or scores.dtype != np.float32:
            raise RuntimeError("Unexpected MNIST output signature")
        if not np.isfinite(scores).all():
            raise ValueError("Input causes FP32 overflow")
        return scores.ravel().tolist()

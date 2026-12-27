from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator


def main():
    path = Path(__file__).resolve().parents[1] / "artifacts" / "mnist-12.onnx"
    model = onnx.load(path)
    onnx.checker.check_model(model)
    runner = ReferenceEvaluator(model)
    name, = runner.input_names
    blank = np.zeros((1, 1, 28, 28), dtype=np.float32)
    stroke = blank.copy()
    stroke[0, 0, 4:24, 13:16] = 1.0
    outputs = []
    for label, pixels in (("Пустой фон", blank), ("Вертикальная черта", stroke)):
        scores, = runner.run(None, {name: pixels})
        if scores.shape != (1, 10) or scores.dtype != np.float32 or not np.isfinite(scores).all():
            raise ValueError(f"Неожиданный выход модели: {scores.shape}, {scores.dtype}, {scores}")
        outputs.append(scores.copy())
        print(f"{label} → класс {scores.argmax()}, форма {scores.shape}, тип {scores.dtype}")
    if np.allclose(*outputs):
        raise ValueError("На двух разных входах получены одинаковые оценки")


if __name__ == "__main__":
    main()

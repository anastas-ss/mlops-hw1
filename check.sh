#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

echo '1/4  Проверка Docker Engine'
if ! docker info --format 'Docker Engine {{.ServerVersion}} · {{.OSType}}/{{.Architecture}} · CPU {{.NCPU}}'; then
    echo 'Не удалось подключиться к Docker. Дождись запуска Docker Desktop и повтори команду.' >&2
    exit 1
fi

echo '2/4  Проверка модели MNIST-12'
mkdir -p artifacts
model=artifacts/mnist-12.onnx
sha=5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd
revision=1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5
if [[ ! -f "$model" ]]; then
    temp=$(mktemp "$model.part.XXXXXX")
    trap 'rm -f "$temp"' EXIT
    curl -fsSL --retry 2 --max-time 60 "https://huggingface.co/onnxmodelzoo/mnist-12/resolve/$revision/mnist-12.onnx" -o "$temp"
    echo "$sha  $temp" | shasum -a 256 -c -
    mv "$temp" "$model"
fi
echo "$sha  $model" | shasum -a 256 -c -

echo '3/4  Установка зависимостей в окружение проекта'
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.13
fi
uv pip compile --python .venv/bin/python --generate-hashes --universal requirements.in -o requirements.txt
uv pip install --python .venv/bin/python --require-hashes -r requirements.txt

echo '4/4  Проверка предсказаний на двух входах'
.venv/bin/python tests/check_model.py
echo 'ГОТОВО — Docker отвечает, модель работает.'

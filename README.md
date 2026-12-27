# Распознавание рукописных цифр · MLOps ДЗ1

Сервис принимает тензор одного изображения 28 × 28 и возвращает десять оценок классов до softmax. Индекс максимального значения соответствует предсказанной цифре. Модель выдаёт оценку даже для пустого фона.

| API | Имя модели | Версия модели | Порт контейнера |
|---|---|---|---|
| Open Inference Protocol v2, REST | `mnist` | `1` | `8000` |

## Запуск опубликованной версии

```bash
docker pull --platform linux/amd64 ghcr.io/anastas-ss/mlops-hw1:v1.0.0
docker run --rm --platform linux/amd64 -p 127.0.0.1:8000:8000 \
  ghcr.io/anastas-ss/mlops-hw1:v1.0.0
```

| Образ | Тип | Имя-модели | Порт |
|---|---|---|---|
| `ghcr.io/anastas-ss/mlops-hw1:v1.0.0` | REST | mnist | 8000 |

Сборку для Linux AMD64 и публикацию выполнил [GitHub Actions](https://github.com/anastas-ss/mlops-hw1/actions/runs/52040444970). В артефактах запуска доступен SBOM. Размер слоёв образа и конфигурации в реестре — 75 329 059 байт. Идентификатор манифеста — `sha256:0d3f09fdbe7c14a7e31d2c6676c8ff4540c130822b143b22e24b2b1050c5e3a2`.

## Сборка из исходного кода

Для запуска требуется Docker. Команды выполняются из корня репозитория.

```bash
docker build -t mlops-hw1:local .
docker run --rm --cpus=4 --memory=1g -p 127.0.0.1:8000:8000 mlops-hw1:local
```

Контейнер загружает веса с диска при старте и выполняет прогрев. Скачивать дополнительные файлы при запуске не требуется.

## Пример вызова

В другом терминале проверь готовность и получи описание входа.

```bash
curl -fsS http://127.0.0.1:8000/v2/health/ready
curl -fsS http://127.0.0.1:8000/v2/models/mnist
```

Пример формирует изображение вертикальной черты, отправляет его и выводит предсказанную цифру.

```bash
python3 - <<'PY'
import json
from urllib.request import Request, urlopen

url = "http://127.0.0.1:8000/v2/models/mnist"
with urlopen(url, timeout=10) as response:
    tensor, = json.load(response)["inputs"]
pixels = [float(4 <= row < 24 and 13 <= col < 16)
          for row in range(28) for col in range(28)]
payload = {"id": "stroke", "inputs": [{**tensor, "data": pixels}]}
request = Request(url + "/infer", json.dumps(payload).encode(),
                  {"Content-Type": "application/json"})
with urlopen(request, timeout=10) as response:
    scores = json.load(response)["outputs"][0]["data"]
print("Предсказанная цифра", scores.index(max(scores)))
PY
```

## HTTP-контракт

| Метод | Путь | Результат |
|---|---|---|
| GET | `/v2` | Имя сервера, версия и расширения |
| GET | `/v2/health/live` | Состояние процесса |
| GET | `/v2/health/ready` | Готовность сервера после прогрева |
| GET | `/v2/models/mnist` | Сигнатура модели |
| GET | `/v2/models/mnist/ready` | Готовность модели |
| POST | `/v2/models/mnist/infer` | Оценки для классов 0–9 |

Сервис также поддерживает три пути модели с префиксом `/v2/models/mnist/versions/1`. Вход `image` имеет тип FP32 и форму `[1,1,28,28]`. Данные передаются плоским массивом из 784 чисел по строкам или вложенным массивом той же формы, что у тензора. Рекомендуется белая цифра на чёрном фоне с яркостью от 0 до 1. Выход `logits` имеет тип FP32 и форму `[1,10]`. Переданный идентификатор `id` возвращается в ответе. Ошибки входа дают HTTP 400, неизвестная модель или версия — HTTP 404. Текст ошибки находится в поле `error`.

## Проверки и выпуск

Тестам нужны Python 3.13 и Docker с Buildx. Для воспроизведения окружения используй зафиксированные зависимости.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --require-hashes -r requirements.txt
.venv/bin/python tests/check_model.py
.venv/bin/python tests/smoke.py --in-process
PLATFORM=linux/amd64 TEST_CPUS=2 bash check-docker.sh
```

На Mac с Apple Silicon можно выбрать `PLATFORM=linux/arm64`. Проверка временно запускает контейнер на свободном порту localhost. Тесты сверяют все десять оценок с прямым вызовом ONNX, проверяют форматы входа, ошибки и доступность после ошибок.

GitHub Actions запускает проверки на Linux AMD64 для pull request, push в main и ручного запуска. Состав образа сохраняется в артефактах запуска в формате SPDX JSON. При отправке тега вида `v1.0.0` тот же процесс после тестов публикует проверенный образ в GHCR и сверяет размер слоёв и конфигурации с лимитом 1 ГБ. Строка для сдачи появляется в сводке запуска. Перед сдачей проверь доступность пакета без авторизации.

## Источники

- [Модель ONNX Model Zoo MNIST-12](https://huggingface.co/onnxmodelzoo/mnist-12), [ревизия весов](https://huggingface.co/onnxmodelzoo/mnist-12/blob/1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5/mnist-12.onnx). Контрольная сумма SHA-256 — `5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd`.
- [Описание REST API Open Inference Protocol](https://github.com/kserve/open-inference-protocol/blob/main/specification/protocol/inference_rest.md).

## Нагрузочное тестирование версии v1.0.0

- [Методика и таблицы замеров](reports/load-test.md)
- [Результаты 12 прогонов в JSON](reports/benchmark.json)
- [Контрольная серия со счётчиками cgroup v2](reports/resources.json)
- [Основной запуск](https://github.com/anastas-ss/mlops-hw1/actions/runs/52041597974) и [контрольный запуск](https://github.com/anastas-ss/mlops-hw1/actions/runs/52043103832)

За основной запуск выполнен 133 071 запрос без ошибок API. Медиана пропускной способности составила от 179,4 до 192,2 успешного запроса в секунду. После завершения 12 измерений процесс docker stats не завершился по сигналу, поэтому GitHub отметил задание как неуспешное. Для измерения ресурсов выполнен отдельный контрольный запуск по 15 секунд на ступень. Все показатели хранятся раздельно.

В GitHub Actions выбери **Benchmark published MNIST image** и нажми **Run workflow**. На стандартном Linux-раннере запуск с 15 секундами на ступень занимает около 4 минут. Для основной серии выбери 60 секунд на ступень (около 13 минут). Сценарий скачивает публичный образ без авторизации и проверяет его digest. Для теста используется только временный контейнер на локальном интерфейсе раннера. После теста контейнер удаляется. Результаты попадут в сводку запуска и журнал в виде строк `BENCH_INFO`, `BENCH_ROW`, `BENCH_READY`.

Прогрев занимает 15 секунд. В каждой из трёх серий запускаются 1, 4, 8 и 16 клиентов, с выбранной длительностью ступени. Генератор проверяет все 10 оценок и метаданные ответа. Методика сравнивает работу сервиса под нагрузкой, точность распознавания цифр на размеченных данных здесь не оценивается.

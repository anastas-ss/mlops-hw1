"""Run identical OIP checks against the ASGI app or a local Docker container."""
import argparse
import asyncio
import json
import math
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from onnx.reference import ReferenceEvaluator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


async def asgi(app, path, body):
    messages = []
    sent = False

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": body or b"", "more_body": False}

    async def send(message):
        messages.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": "POST" if body is not None else "GET",
             "scheme": "http", "path": path, "query_string": b"",
             "headers": [(b"content-type", b"application/json")]}
    await app(scope, receive, send)
    return messages[0]["status"], b"".join(m.get("body", b"") for m in messages)


async def http(base, path, body):
    req = urllib.request.Request(base + path, data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as result:
            assert result.url == req.full_url, result.url
            return result.status, result.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


async def checks(transport):
    total = 0

    async def call(path, body=None, expected=200):
        nonlocal total
        if body is not None and not isinstance(body, bytes):
            body = json.dumps(body).encode()
        code, raw = await transport(path, body)
        assert code == expected, (path, code, raw[:200])
        response = json.loads(raw)
        if expected != 200:
            assert isinstance(response.get("error"), str) and response["error"]
        total += 1
        return response

    for path in ("/v2", "/v2/"):
        assert {"name", "version", "extensions"} <= (await call(path)).keys()
    for path in ("/v2/health/live", "/v2/health/ready"):
        assert (await call(path))["live"] is True
    model = "/v2/models/mnist"
    meta = await call(model)
    assert meta["name"] == "mnist" and meta["versions"] == ["1"]
    inp, = meta["inputs"]
    out, = meta["outputs"]
    assert inp["shape"] == [1, 1, 28, 28] and out["shape"] == [1, 10]
    assert inp["datatype"] == out["datatype"] == "FP32"
    ref = ReferenceEvaluator(str(ROOT / "artifacts/mnist-12.onnx"))
    image = np.zeros(inp["shape"], dtype=np.float32)
    stroke = image.copy()
    stroke[:, :, 4:24, 13:16] = 1
    random = np.random.default_rng(42).uniform(-1, 1, image.shape).astype("float32")
    for route in (model, model + "/versions/1"):
        assert await call(route) == meta
        assert await call(route + "/ready") == {"name": "mnist", "ready": True}
        for i, x in enumerate((image, stroke, random)):
            data = x.tolist() if i == 1 else x.ravel().tolist()
            payload = {"inputs": [{**inp, "data": data}]}
            if i:
                payload.update(id=str(i), outputs=[{"name": out["name"]}])
            response = await call(route + "/infer", payload)
            assert response.get("id") == payload.get("id")
            assert response["model_name"] == meta["name"] and response["model_version"] == "1"
            actual, = response["outputs"]
            assert all(actual[key] == value for key, value in out.items())
            assert len(actual["data"]) == math.prod(out["shape"])
            expected, = ref.run(None, {ref.input_names[0]: x})
            np.testing.assert_allclose(actual["data"], expected.ravel(), rtol=1e-4, atol=1e-5)
    print("Оценки API совпали с ONNX на трёх входах для обеих версий URL.")
    predict = model + "/infer"
    valid = {**inp, "data": image.ravel().tolist()}
    for change in ({"shape": [784]}, {"datatype": "INT32"}, {"name": "other"},
                   {"data": [0]}, {"data": [True]*784}, {"data": [[0]*784]},
                   {"data": [1e100]*784}, {"data": ["1"]*784}):
        await call(predict, {"inputs": [{**valid, **change}]}, 400)
    for payload in (b"{", {}, {"inputs": []}, {"inputs": [valid, valid]},
                    {"inputs": [valid], "outputs": [{"name": "other"}]}):
        await call(predict, payload, 400)
    for path in ("/v2/models/other", model + "/versions/2"):
        await call(path, expected=404)
        await call(path + "/ready", expected=404)
        await call(path + "/infer", {"inputs": [valid]}, 404)
    await call(predict, {"inputs": [valid]})
    await call("/v2/health/ready")
    print(f"Пройдено проверок запросов: {total}. Сервис отвечает после ошибочных запросов.")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-process", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.in_process:
        from app import app
        async with app.router.lifespan_context(app):
            await checks(lambda path, body: asgi(app, path, body))
    else:
        await checks(lambda path, body: http(f"http://127.0.0.1:{args.port}", path, body))


if __name__ == "__main__":
    asyncio.run(main())

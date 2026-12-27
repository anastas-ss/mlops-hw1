"""Open Inference Protocol v2, JSON over HTTP."""
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt
from starlette.exceptions import HTTPException as StarletteHTTPException

from model import INPUT, NAME, OUTPUT, VERSION, MNIST


@asynccontextmanager
async def lifespan(app):
    app.state.model = MNIST()
    try:
        yield
    finally:
        app.state.model = None


app = FastAPI(title="MNIST inference", version="1.0.0", lifespan=lifespan)


@app.exception_handler(StarletteHTTPException)
async def http_error(request, exc):
    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    issue = exc.errors()[0]
    location = ".".join(map(str, issue["loc"]))
    return JSONResponse({"error": f"{location}: {issue['msg']}"}, status_code=400)


class Parameters(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    parameters: dict[str, str | int | float | bool] = Field(default_factory=dict)


class InputTensor(Parameters):
    name: str
    shape: list[StrictInt]
    datatype: Literal["FP32"]
    data: list


class RequestedOutput(Parameters):
    name: str


class InferenceRequest(Parameters):
    id: str | None = None
    inputs: Annotated[list[InputTensor], Field(min_length=1, max_length=1)]
    outputs: list[RequestedOutput] | None = None


def flatten(data, dims):
    if not dims:
        if type(data) not in (int, float):
            raise HTTPException(400, "Expected numeric FP32 values")
        yield data
        return
    if not isinstance(data, list) or len(data) != dims[0]:
        raise HTTPException(400, "Data does not match image shape")
    for item in data:
        yield from flatten(item, dims[1:])


def require_model(request: Request):
    path = request.path_params
    if path["name"] != NAME or path.get("version", VERSION) != VERSION:
        raise HTTPException(404, "Unknown model or version")
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(503, "Model is not ready")
    return model


@app.get("/v2/", include_in_schema=False)
@app.get("/v2")
async def server_metadata():
    return {"name": "mlops-hw1", "version": app.version, "extensions": []}


@app.get("/v2/health/live")
async def live():
    return {"live": True}


@app.get("/v2/health/ready")
async def ready(request: Request):
    if getattr(request.app.state, "model", None) is None:
        raise HTTPException(503, "Server is not ready")
    # OIP inference_rest.md uses "live" in the server readiness response.
    return {"live": True}


@app.get("/v2/models/{name}/versions/{version}")
@app.get("/v2/models/{name}")
async def metadata(request: Request, name: str, version: str = VERSION):
    require_model(request)
    return {"name": NAME, "versions": [VERSION], "platform": "onnx_onnxv1",
            "inputs": [INPUT], "outputs": [OUTPUT]}


@app.get("/v2/models/{name}/versions/{version}/ready")
@app.get("/v2/models/{name}/ready")
async def model_ready(request: Request, name: str, version: str = VERSION):
    require_model(request)
    return {"name": NAME, "ready": True}


@app.post("/v2/models/{name}/versions/{version}/infer")
@app.post("/v2/models/{name}/infer")
def infer(request: Request, body: InferenceRequest, name: str, version: str = VERSION):
    model = require_model(request)
    tensor = body.inputs[0]
    if tensor.name != INPUT["name"] or tensor.shape != INPUT["shape"]:
        raise HTTPException(400, "Expected image with shape [1, 1, 28, 28]")
    if body.outputs is not None and [o.name for o in body.outputs] != [OUTPUT["name"]]:
        raise HTTPException(400, "Expected output logits")
    dims = [784] if len(tensor.data) == 784 else INPUT["shape"]
    pixels = list(flatten(tensor.data, dims))
    try:
        data = model.predict(pixels)
    except (ValueError, OverflowError, FloatingPointError) as exc:
        raise HTTPException(400, "Cannot process values as finite FP32") from exc
    response = {"model_name": NAME, "model_version": VERSION,
                "outputs": [{**OUTPUT, "data": data}]}
    if body.id is not None:
        response["id"] = body.id
    return response

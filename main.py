import logging
import time
import uuid

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from schemas import(GenerateRequest, GenerateResponse, ErrorResponse, ErrorDetail)

from llm_service import(generate, LLMServiceError, client)

from config import LOG_LEVEL

logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s %(message)s")

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await client.close()

app = FastAPI(title="Reliable LLM API", description="LLM API with validation, retries and fallbacks", version="1.0.0", lifespan=lifespan)

@app.middleware("http")
async def request_tracking(request:Request, call_next):

    request_id =  str(uuid.uuid4())

    request.state.request_id = request_id

    start_time = time.perf_counter()

    logger.info("request_started request_id=%s method=%s path=%s", request_id, request.method, request.url.path)

    response = await call_next(request)

    latency = time.perf_counter() - start_time

    response.headers["X-Request-ID"] = request_id

    logger.info("request_completed request_id=%s status=%s latency=%.2fs", request_id, response.status_code, latency)

    return response

@app.exception_handler(LLMServiceError)
async def llm_exception_handler(request: Request, exc: LLMServiceError):
    error = ErrorResponse(request_id = request.state.request_id, error = ErrorDetail(code=exc.code, message=exc.message, retryable = exc.retryable))

    return JSONResponse(status_code = exc.status_code, content=error.model_dump())

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request:Request, exc: RequestValidationError):

    error = ErrorResponse(request_id=request.state.request_id, error=ErrorDetail(code="INVALID_INPUT", message=("Provide a non-empty prompt containing no more than 4000 characters."), retryable=False))

    return JSONResponse(status_code=422, content=error.model_dump())

@app.exception_handler(Exception)
async def unexpected_exception_handler(request: Request, exc: Exception):
    logger.error("unexpected_error request_id=%s", request.state.request_id, exc_info=exc)

    error = ErrorResponse(request_id=request.state.request_id, error=ErrorDetail(code="INTERNAL_ERROR", message="An unexpected error occurred.", retryable=False))

    return JSONResponse(status_code=500, content=error.model_dump(),headers={"X-Request-ID":request.state.request_id})

@app.get("/health")
async def health_check():
    return {"status":"healthy"}

@app.post("/api/v1/generate", response_model=GenerateResponse, responses={422:{"model":ErrorResponse}, 500:{"model": ErrorResponse}, 502: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}})
async def generate_response(payload:GenerateRequest, request: Request):
    return await generate(prompt=payload.prompt, request_id=request.state.request_id)


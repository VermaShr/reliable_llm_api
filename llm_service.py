import asyncio
import logging
import random
import time

from openai import (
    AsyncOpenAI,
    APIConnectionError,
    APIStatusError,
    APIResponseValidationError,
    OpenAIError
)

from pydantic import ValidationError

from schemas import ModelOutput, TokenUsage, GenerateResponse

from config import (
    PRIMARY_MODEL,
    FALLBACK_MODEL, 
    MODEL_TIMEOUT,
    TOTAL_TIMEOUT,
    MAX_RETRIES,
    MAX_OUTPUT_TOKENS,
    LOG_CONTENT
)

logger = logging.getLogger(__name__)

client = AsyncOpenAI(
    timeout=MODEL_TIMEOUT,
    max_retries=0
)

class LLMServiceError(Exception):

    def __init__(self,code:str,message:str,status_code:int,retryable:bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.retryable = retryable

class InvalidModelOutput(Exception):
    pass

async def call_model(prompt:str, model:str, request_id:str) -> GenerateResponse:
    start_time = time.perf_counter()
    logger.info("model_call_started request_id=%s model=%s prmpt_length=%s", request_id, model, len(prompt))
    
    if LOG_CONTENT:
        logger.info("model_input request_id=%s prompt=%s", request_id, prompt)
    
    response = await asyncio.wait_for(
        client.responses.parse(
            
            model=model,
            instructions=(
                "You are a helpful assistant."
                "Provide a concise answer and a list of key points."
            ),
            input = prompt,
            text_format=ModelOutput,
            max_output_tokens=MAX_OUTPUT_TOKENS
        ),
    timeout=MODEL_TIMEOUT
    )

    for item in response.output:
        if item.type == "message":
            for content in item.content:
                if content.type == "refusal":
                    raise LLMServiceError(code="MODEL_REFUSAL", message="The model declined this request.", status_code=422)
    
    if response.status!="completed":
        raise InvalidModelOutput("Model did not complete the response.")
    
    parsed_output = response.output_parsed

    if parsed_output is None:
        raise InvalidModelOutput("Model did not return structured output.")

    if not parsed_output.answer.strip():
        raise InvalidModelOutput("Model returned an empty answer.")

    if any(not point.strip() for point in parsed_output.key_points):
        raise InvalidModelOutput("Model returned an empty key point.")
    
    usage = None

    if response.usage:
        usage = TokenUsage(
            input_tokens = response.usage.input_tokens,
            output_tokens = response.usage.output_tokens,
            total_tokens = response.usage.total_tokens
        )

    latency = time.perf_counter() - start_time

    logger.info("model_call_completed request_id=%s model=%s latency=%.2fs tokens=&s", request_id, model, latency, usage.total_tokens if usage else None)

    if LOG_CONTENT:
        logger.info("model_output request_id=%s output=%r", request_id, parsed_output.model_dump())

    return GenerateResponse(request_id = request_id, data=parsed_output, model=model, fallback_used=(model!=PRIMARY_MODEL), usage=usage)

def classify_error(exc: Exception) -> LLMServiceError:

    if isinstance(exc, LLMServiceError):
        return exc
    
    if isinstance(exc, TimeoutError):
        return LLMServiceError(code="MODEL_TIMEOUT", message="The model took too long to respond.", status_code=504, retryable=True)

    if isinstance(exc, APIConnectionError):
        return LLMServiceError(code="MODEL_CONNECTION_ERROR", message="Unable to coonect to the model provider.", status_code=503, retryable=True)
    
    if isinstance(exc, (InvalidModelOutput, ValidationError, APIResponseValidationError)):
        return LLMServiceError(code="INVALID_MODEL_OUTPUT", message="The model returned an invalid response.", status_code=502, retryable=True)
    
    if isinstance(exc, APIStatusError):
        status = exc.status_code

        if status==429:
            if getattr(exc, "code", None) == "insufficient_quota":
                return LLMServiceError(code="MODEL_QUOTA_EXCEEDED", message="Model service quota is exhausted.", status_code=503)

            return LLMServiceError(code="MODEL_RATE_LIMIT", message="Model service is temporarily overloaded.", status_code=503, retryable=True)

        if status in (408, 409) or status >= 500:
            return LLMServiceError(code="MODEL_UNAVAILABLE", message="The model provider is temporarily unavailable,", status_code=503, retryable=True)

        if status==404:
            return LLMServiceError(code="MODEL_NOT_FOUND", message="The configured model is unavailable.", status_code=503)

        return LLMServiceError(code="MODEL_REQUEST_FAILED", message="The model provider rejected the request.", status_code=502)

    if isinstance(exc, OpenAIError):
        return LLMServiceError(code="MODEL_API_ERROR", message="The model request failed.", status_code=502)
    
    return LLMServiceError(code="INTERNAL_ERROR", message="An unexpected internal error occurred.", status_code=500)

async def call_with_retry(prompt:str, model:str, request_id:str, max_retries:int) -> GenerateResponse:
    for attempt in range(max_retries+1):

        try:
            return await call_model(prompt=prompt, model=model, request_id=request_id)
        except Exception as exc:
            error = classify_error(exc)
            logger.warning("model_call_failed request_id=%s model=%s attempt=%s error=%s retryable=%s", request_id, model, attempt+1, error.code, error.retryable)

            if error.status_code == 500:
                logger.exception("unexpected_model_error request_id=%s", request_id)
            
            if not error.retryable or attempt==max_retries:
                raise error from exc
            
            delay = min(2**attempt, 10)
            jitter = random.uniform(0,0.5)
            wait_time = delay+jitter

            logger.info("retry_scheduled request_id=%s delay=%.2fs", request_id, wait_time)

            await asyncio.sleep(wait_time)

async def generate_with_fallback(prompt:str, request_id:str) -> GenerateResponse:

    try:
        return await call_with_retry(prompt=prompt, model=PRIMARY_MODEL, request_id=request_id, max_retries=MAX_RETRIES)

    except LLMServiceError as error:

        can_fallback = (error.retryable or error.code == "MODEL_NOT_FOUND")

        if not can_fallback:
            raise

        if FALLBACK_MODEL == PRIMARY_MODEL:
            raise

        logger.warning("fallback_started request_id=%s primary=%s fallback=%s", request_id, PRIMARY_MODEL, FALLBACK_MODEL)

        return await call_with_retry(prompt=prompt, model=FALLBACK_MODEL, request_id=request_id, max_retries=0)

async def generate(prompt:str, request_id:str) -> GenerateResponse:
    try:
        return await asyncio.wait_for(generate_with_fallback(prompt, request_id), timeout=TOTAL_TIMEOUT)
    
    except TimeoutError as exc:

        raise LLMServiceError(code="REQUEST_DEADLINE_EXCEEDED", message="The service could not respond within the time limit.", status_code=504, retryable=True) from exc







from pydantic import BaseModel, Field, ConfigDict

class GenerateRequest(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        strict=True
    )

    prompt: str=Field(
        min_length=1,
        max_length=4000,
        description="Prompt to send to the model"
    )

class ModelOutput(BaseModel):

    model_config = ConfigDict(extra="forbid", strict=True)

    answer:str
    key_points:list[str]

class TokenUsage(BaseModel):

    input_tokens: int
    output_tokens: int
    total_tokens: int

class GenerateResponse(BaseModel):

    success:bool = True
    request_id: str
    data: ModelOutput
    model: str
    fallback_used: bool
    usage: TokenUsage | None=None

class ErrorDetail(BaseModel):

    code:str
    message:str
    retryable: bool

class ErrorResponse(BaseModel):

    success: bool=False
    request_id:str
    error: ErrorDetail
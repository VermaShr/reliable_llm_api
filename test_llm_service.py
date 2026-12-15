import asyncio

from unittest.mock import AsyncMock, patch

from schemas import GenerateResponse, ModelOutput
from llm_service import call_with_retry

def test_retry_after_timeout():

    result = GenerateResponse(request_id="test-id", data=ModelOutput(answer="Success", key_points=["Recovered after timeout"]), model="gpt-4.1-mini", fallback_used=False)

    with patch("llm_service.call_model", new_callable=AsyncMock) as mock_call:
        mock_call.side_effect = [TimeoutError(), result]
        
        with patch("llm_service.asyncio.sleep", new_callable=AsyncMock):

            response = asyncio.run(call_with_retry(prompt="Test prompt", model="gpt-4.1-mini", request_id="test-id", max_retries=1))

        assert response.success is True
        assert mock_call.call_count == 2
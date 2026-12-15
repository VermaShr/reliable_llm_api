from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch

from main import app
from schemas import GenerateResponse, ModelOutput
from llm_service import LLMServiceError

client = TestClient(app, raise_server_exceptions=False)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200

def test_invalid_input():
    response = client.post("/api/v1/generate", json={"prompt": ""})
    assert response.status_code == 422
    assert response.json()["success"] is False

def test_successful_generation():
    mock_result = GenerateResponse(request_id="test-id", data=ModelOutput(answer="This is a test answer.", key_points=["Point 1"]), model="gpt-4.1-mini", fallback_used=False)

    with patch("main.generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_result
        response = client.post("/api/v1/generate", json={"prompt":"What is Python?"})

        assert response.status_code == 200
        assert response.json()["success"] is True

def test_model_timeout():

    with patch("main.generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.side_effect = LLMServiceError(code="MODEL_TIMEOUT", message="The model took too long to respond.", status_code=504, retryable=True)

        response = client.post("/api/v1/generate", json={"prompt":"What is Python?"})

        assert response.status_code ==504
        assert response.json()["success"] is False
    
    response = client.get("/health")
    assert response.status_code == 200

def test_unexpected_exception():
    with patch("main.generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.side_effect = RuntimeError("Unexpected failure")

        response = client.post("/api/v1/generate", json={"prompt":"What is Python?"})

        assert response.status_code == 500
        assert response.json()["success"] is False
    assert client.get("/health").status_code == 200


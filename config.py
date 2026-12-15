import os
from dotenv import load_dotenv

load_dotenv()

PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "gpt-4.1-mini")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gpt-4.1-nano")

MODEL_TIMEOUT = float(os.getenv("MODEL_TIMEOUT","8"))
TOTAL_TIMEOUT = float(os.getenv("TOTAL_TIMEOUT","30"))

MAX_RETRIES = int(os.getenv("MAX_RETRIES", "1"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS","500"))

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_CONTENT = os.getenv("LOG_CONTENT", "false").lower()=="true"

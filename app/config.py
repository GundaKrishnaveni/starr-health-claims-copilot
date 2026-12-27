"""Application configuration for Starr Health Claims Copilot."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    APP_NAME: str = os.getenv("APP_NAME", "Starr Health Claims Copilot")
    APP_ENV: str = os.getenv("APP_ENV", "development")
    DATA_DIR: Path = Path(os.getenv("DATA_DIR", str(BASE_DIR / "runtime_data")))
    DB_PATH: Path = Path(os.getenv("DB_PATH", str(DATA_DIR / "starr_claims.db")))
    UPLOADS_DIR: Path = Path(os.getenv("UPLOADS_DIR", str(DATA_DIR / "uploads")))
    DATASET_DIR: Path = Path(os.getenv("DATASET_DIR", str(BASE_DIR / "data" / "starr_claims_v1")))
    POLICIES_DIR: Path = Path(os.getenv("POLICIES_DIR", str(DATASET_DIR / "policies")))

    # SOAP Core Service
    SOAP_URL: str = os.getenv("SOAP_URL", "https://d1zpa9eaxy19y4.cloudfront.net/core")
    SOAP_NAMESPACE: str = os.getenv("SOAP_NAMESPACE", "http://starrhealth.example/core/v1")
    SOAP_USERNAME: str = os.getenv("SOAP_USERNAME", "sandbox")
    SOAP_PASSWORD: str = os.getenv("SOAP_PASSWORD", "starr-sandbox")
    SOAP_TIMEOUT_SECONDS: float = float(os.getenv("SOAP_TIMEOUT_SECONDS", "15"))
    SOAP_MAX_RETRIES: int = int(os.getenv("SOAP_MAX_RETRIES", "3"))
    SOAP_SESSION_TTL_SECONDS: int = int(os.getenv("SOAP_SESSION_TTL_SECONDS", "240"))
    SOAP_SESSION_MAX_CALLS: int = int(os.getenv("SOAP_SESSION_MAX_CALLS", "22"))
    MOCK_SOAP: bool = os.getenv("MOCK_SOAP", "false").lower() in ("1", "true", "yes")

    # Eval Hook (required by automated tests)
    ENABLE_EVAL_HOOK: bool = os.getenv("ENABLE_EVAL_HOOK", "true").lower() in ("1", "true", "yes")

    # OCR / Vision
    TESSERACT_CMD: str = os.getenv(
        "TESSERACT_CMD",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.name == "nt"
        else "tesseract",
    )
    OCR_LANG: str = os.getenv("OCR_LANG", "eng")
    OCR_WORKERS: int = int(os.getenv("OCR_WORKERS", "2"))

    # Optional LLM / Vision enhancement (India data residency: disable by default)
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "none")  # none | openai | gemini
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

    # Auth
    JWT_SECRET: str = os.getenv("JWT_SECRET", "change-me-in-production-starr-copilot-local-key")
    SESSION_HOURS: int = int(os.getenv("SESSION_HOURS", "24"))

    # Data Residency flag
    DATA_REGION: str = os.getenv("DATA_REGION", "ap-south-1 (India)")
    LOCAL_ONLY_PROCESSING: bool = os.getenv("LOCAL_ONLY_PROCESSING", "true").lower() in ("1", "true", "yes")


settings = Settings()
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

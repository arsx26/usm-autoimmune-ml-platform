"""
Configuration Management
Loads environment variables and application settings
"""
from pydantic_settings import BaseSettings
from typing import Optional
import os


class Settings(BaseSettings):
    """Application Settings"""
    
    # Project Info
    PROJECT_NAME: str = "USM Autoimmune ML Platform"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    
    # Database
    DATABASE_URL: str = os.getenv("DATABASE_URL", "postgresql://usm_db_admin:password@localhost:5432/usm_autoimmune_registry")
    
    # Security
    JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "change-this-secret-key")
    JWT_ALGORITHM: str = os.getenv("JWT_ALGORITHM", "HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))
    REFRESH_TOKEN_EXPIRE_DAYS: int = int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7"))
    
    # CORS
    TAILSCALE_IP: str = os.getenv("TAILSCALE_IP", "100.106.132.15")

    # Password Reset
    RESET_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("RESET_TOKEN_EXPIRE_MINUTES", "60"))
    # Base URL of the frontend, used to build the reset link in emails
    FRONTEND_URL: str = os.getenv("FRONTEND_URL", "http://100.122.108.118:8080")

    # Email / SMTP (used for password reset). If SMTP_USER/SMTP_PASSWORD are blank,
    # the email service falls back to logging the reset link instead of sending mail.
    SMTP_HOST: str = os.getenv("SMTP_HOST", "smtp.gmail.com")
    SMTP_PORT: int = int(os.getenv("SMTP_PORT", "587"))
    SMTP_USER: str = os.getenv("SMTP_USER", "")
    SMTP_PASSWORD: str = os.getenv("SMTP_PASSWORD", "")
    SMTP_FROM: str = os.getenv("SMTP_FROM", os.getenv("SMTP_USER", ""))
    SMTP_FROM_NAME: str = os.getenv("SMTP_FROM_NAME", "MyAria-i Research Platform")
    
    # File Upload
    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "500"))
    UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", "/data/uploads")
    PROCESSED_DIR: str = os.getenv("PROCESSED_DIR", "/data/processed")
    RAW_DIR: str = os.getenv("RAW_DIR", "/data/raw")
    
    # ML Model Paths
    MODELS_DIR: str = "/models"
    
    # MinIO Storage
    MINIO_ENDPOINT: str = os.getenv("MINIO_ENDPOINT", "localhost:9000")
    MINIO_ACCESS_KEY: str = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
    MINIO_SECRET_KEY: str = os.getenv("MINIO_SECRET_KEY", "minioadmin")
    MINIO_ROOT_USER: str = os.getenv("MINIO_ROOT_USER", os.getenv("MINIO_ACCESS_KEY", "minioadmin"))
    MINIO_ROOT_PASSWORD: str = os.getenv("MINIO_ROOT_PASSWORD", os.getenv("MINIO_SECRET_KEY", "minioadmin"))
    MINIO_SECURE: bool = os.getenv("MINIO_SECURE", "false").lower() == "true"
    
    # GPU Configuration
    CUDA_VISIBLE_DEVICES: str = os.getenv("CUDA_VISIBLE_DEVICES", "0")
    
    # Ethics & Compliance
    ETHICS_CLEARANCE_RECEIVED: bool = os.getenv("ETHICS_CLEARANCE_RECEIVED", "false").lower() == "true"
    NMRR_REGISTRATION_NUMBER: str = os.getenv("NMRR_REGISTRATION_NUMBER", "PENDING_USM_ETHICS_CLEARANCE")
    
    class Config:
        case_sensitive = True


settings = Settings()

# Refuse to start with a missing/weak signing secret (anyone could forge admin JWTs).
# Set ALLOW_INSECURE_DEFAULTS=true for local throwaway dev only.
_INSECURE_JWT = {"change-this-secret-key", "secret", "changeme", ""}
if os.getenv("ALLOW_INSECURE_DEFAULTS", "false").lower() != "true":
    if settings.JWT_SECRET_KEY in _INSECURE_JWT or len(settings.JWT_SECRET_KEY) < 32:
        raise RuntimeError(
            "JWT_SECRET_KEY is unset, a known default, or shorter than 32 chars. "
            "Set a strong value in .env (e.g. `openssl rand -hex 32`)."
        )

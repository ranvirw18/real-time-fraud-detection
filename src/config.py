"""Application configuration loaded from environment variables."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings. Secrets come from `.env`, never from source code."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "fraud-detection-system"
    app_env: str = "development"
    log_level: str = "INFO"

    mysql_host: str = "localhost"
    mysql_port: int = 3306
    mysql_user: str = "fraud_app"
    mysql_password: str = "change_me"
    mysql_database: str = "fraud_detection"

    model_path: Path = PROJECT_ROOT / "models" / "xgb_model.json"
    model_config_path: Path = PROJECT_ROOT / "models" / "model_config.json"
    database_url: str = "sqlite:///./fraud.db"

    data_raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    data_processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    data_reports_dir: Path = PROJECT_ROOT / "data" / "reports"
    raw_dataset_filename: str = "creditcard.csv"

    @property
    def raw_dataset_path(self) -> Path:
        return self.data_raw_dir / self.raw_dataset_filename


def get_settings() -> Settings:
    return Settings()

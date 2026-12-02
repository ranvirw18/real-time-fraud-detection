from src.config import PROJECT_ROOT, get_settings


def test_project_paths_exist() -> None:
    settings = get_settings()
    assert PROJECT_ROOT.name == "real-time-fraud-detection"
    assert settings.data_raw_dir.exists()
    assert settings.data_processed_dir.exists()
    assert settings.data_reports_dir.exists()
    assert (PROJECT_ROOT / "src" / "api").is_dir()
    assert (PROJECT_ROOT / "src" / "ml").is_dir()
    assert (PROJECT_ROOT / "src" / "database").is_dir()

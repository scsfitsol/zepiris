"""Settings / environment behavior."""

from pathlib import Path

import pytest

from zepiris.config import Settings, get_settings


@pytest.fixture(autouse=True)
def clear_settings_cache() -> None:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def storage_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZEPIRIS_MINIO_ACCESS_KEY", "test-access-key")
    monkeypatch.setenv("ZEPIRIS_MINIO_SECRET_KEY", "test-secret-key")


def test_settings_requires_ml_inference_url(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """No .env in cwd so validation depends only on environment variables."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ZEPIRIS_ML_INFERENCE_SERVICE_URL", raising=False)
    monkeypatch.delenv("ML_INFERENCE_SERVICE_URL", raising=False)
    with pytest.raises(ValueError, match="ZEPIRIS_ML_INFERENCE_SERVICE_URL"):
        Settings()


def test_settings_accepts_ml_url_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZEPIRIS_ML_INFERENCE_SERVICE_URL", "http://ml-test:8001")
    s = Settings()
    assert s.ml_inference_service_url == "http://ml-test:8001"


def test_get_settings_cached_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZEPIRIS_ML_INFERENCE_SERVICE_URL", "http://cached:8001")
    get_settings.cache_clear()
    a = get_settings()
    b = get_settings()
    assert a is b


@pytest.mark.parametrize("name", ["ZEPIRIS_MINIO_ACCESS_KEY", "ZEPIRIS_MINIO_SECRET_KEY"])
def test_settings_require_storage_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
) -> None:
    """Storage credentials must be supplied by the operator, not compiled in."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ZEPIRIS_ML_INFERENCE_SERVICE_URL", "http://ml.test")
    monkeypatch.delenv(name)
    with pytest.raises(ValueError, match=name.removeprefix("ZEPIRIS_").lower()):
        Settings(_env_file=None)


@pytest.mark.parametrize("name", ["ZEPIRIS_MINIO_ACCESS_KEY", "ZEPIRIS_MINIO_SECRET_KEY"])
def test_settings_reject_empty_storage_credentials(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    monkeypatch.setenv("ZEPIRIS_ML_INFERENCE_SERVICE_URL", "http://ml.test")
    monkeypatch.setenv(name, "")
    with pytest.raises(ValueError, match=name.removeprefix("ZEPIRIS_").lower()):
        Settings(_env_file=None)


def test_settings_read_milvus_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZEPIRIS_ML_INFERENCE_SERVICE_URL", "http://ml.test")
    monkeypatch.setenv("ZEPIRIS_MILVUS_USER", "test-user")
    monkeypatch.setenv("ZEPIRIS_MILVUS_PASSWORD", "test-password")
    s = Settings(_env_file=None)
    assert (s.milvus_user, s.milvus_password) == ("test-user", "test-password")

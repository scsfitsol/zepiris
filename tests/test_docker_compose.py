"""docker-compose.yml must not ship storage credentials or expose backing services."""

from pathlib import Path

import pytest
import yaml

COMPOSE_FILE = Path(__file__).resolve().parents[1] / "docker-compose.yml"
LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(scope="module")
def services() -> dict:
    return yaml.safe_load(COMPOSE_FILE.read_text())["services"]


def _host_ip(port: object) -> str:
    """Host IP of a compose port mapping; empty means every interface."""
    if isinstance(port, dict):
        return str(port.get("host_ip") or "")
    text = str(port).split("/", 1)[0]
    if text.startswith("["):
        return text[1:].split("]", 1)[0]
    parts = text.split(":")
    return parts[0] if len(parts) >= 3 else ""


def _assert_from_operator_env(value: object) -> None:
    text = str(value)
    assert text.startswith("${") and ":?" in text, f"expected required ${{VAR:?...}}, got {text!r}"


@pytest.mark.parametrize("name", ["minio", "milvus", "ml-inference"])
def test_internal_services_are_published_on_loopback_only(services: dict, name: str) -> None:
    for port in services[name].get("ports") or []:
        assert _host_ip(port).lower() in LOOPBACK, f"{name} publishes {port!r} beyond loopback"


@pytest.mark.parametrize(
    ("service", "key"),
    [
        ("minio", "MINIO_ROOT_USER"),
        ("minio", "MINIO_ROOT_PASSWORD"),
        ("milvus", "MINIO_ACCESS_KEY_ID"),
        ("milvus", "MINIO_SECRET_ACCESS_KEY"),
        ("milvus", "COMMON_SECURITY_DEFAULTROOTPASSWORD"),
        ("api", "ZEPIRIS_MINIO_ACCESS_KEY"),
        ("api", "ZEPIRIS_MINIO_SECRET_KEY"),
        ("api", "ZEPIRIS_MILVUS_PASSWORD"),
    ],
)
def test_credentials_are_required_from_operator_environment(
    services: dict, service: str, key: str
) -> None:
    _assert_from_operator_env(services[service]["environment"][key])


def test_milvus_requires_authentication(services: dict) -> None:
    env = services["milvus"]["environment"]
    assert str(env["COMMON_SECURITY_AUTHORIZATIONENABLED"]).lower() == "true"

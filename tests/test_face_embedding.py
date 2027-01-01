"""FaceEmbeddingService only loads face model files that match their pinned digests."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("insightface")
onnx = pytest.importorskip("onnx")

from fastapi.testclient import TestClient  # noqa: E402
from insightface.app.common import Face  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from zepiris.ml_inference import face_embedding  # noqa: E402
from zepiris.ml_inference.app import create_app, get_ml_settings  # noqa: E402
from zepiris.ml_inference.face_embedding import (  # noqa: E402
    AURAFACE_REPO_ID,
    AURAFACE_REVISION,
    FaceEmbeddingService,
    ModelIntegrityError,
)

_LANDMARKS = np.array(
    [[38.29, 51.69], [73.53, 51.50], [56.02, 71.73], [41.54, 92.36], [70.72, 92.20]],
    dtype=np.float32,
)


def _constant_onnx(input_shape: list[int], outputs: dict[str, np.ndarray]) -> bytes:
    """ONNX graph returning constants; the input shape decides InsightFace's model type."""
    tensors = [
        numpy_helper.from_array(v.astype(np.float32), f"{k}_value") for k, v in outputs.items()
    ]
    graph = helper.make_graph(
        [helper.make_node("Identity", [f"{k}_value"], [k]) for k in outputs],
        "face_model",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, input_shape)],
        [
            helper.make_tensor_value_info(k, TensorProto.FLOAT, list(v.shape))
            for k, v in outputs.items()
        ],
        tensors,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    return model.SerializeToString()


def _raw_embedding(marker: float) -> np.ndarray:
    embedding = np.full(512, marker, dtype=np.float32)
    embedding[0] += 1.0
    return embedding


def _unit_embedding(marker: float) -> np.ndarray:
    embedding = _raw_embedding(marker)
    return embedding / np.linalg.norm(embedding)


def _model_pack(marker: float) -> tuple[bytes, bytes]:
    detection = _constant_onnx(
        [1, 3, 640, 640], {f"out{i}": np.zeros((1, 1), dtype=np.float32) for i in range(6)}
    )
    recognition = _constant_onnx(
        [1, 3, 112, 112], {"embedding": _raw_embedding(marker).reshape(1, -1)}
    )
    return detection, recognition


_PINNED_DET, _PINNED_REC = _model_pack(0.1)
_OTHER_DET, _OTHER_REC = _model_pack(0.9)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    return buffer.getvalue()


def _loaded_bytes(service: FaceEmbeddingService, task: str) -> bytes:
    assert service._face_app is not None
    return Path(service._face_app.models[task].model_file).read_bytes()


def _embedding(service: FaceEmbeddingService) -> np.ndarray:
    face = Face(bbox=np.array([0, 0, 111, 111], dtype=np.float32), kps=_LANDMARKS, det_score=1.0)
    raw, detected = service.predict({"image": np.zeros((112, 112, 3), np.uint8), "face": face})
    return np.asarray(service.postprocess((raw, detected)).embedding)


@pytest.fixture
def model_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Isolated cwd/HOME with face model digests pinned to the small test models."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    pinned = {"detection": _digest(_PINNED_DET), "recognition": _digest(_PINNED_REC)}
    monkeypatch.setitem(
        face_embedding.PINNED_MODEL_FILES,
        "auraface",
        {"scrfd_10g_bnkps.onnx": pinned["detection"], "glintr100.onnx": pinned["recognition"]},
    )
    monkeypatch.setitem(
        face_embedding.PINNED_MODEL_FILES,
        "buffalo_l",
        {"det_10g.onnx": pinned["detection"], "w600k_r50.onnx": pinned["recognition"]},
    )
    return tmp_path


def _fake_hub(monkeypatch: pytest.MonkeyPatch, files: dict[str, bytes]) -> list[dict]:
    calls: list[dict] = []

    def hf_hub_download(repo_id: str, filename: str, **kwargs: object) -> str:
        calls.append({"repo_id": repo_id, "filename": filename, **kwargs})
        path = Path(str(kwargs["local_dir"])) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[filename])
        return str(path)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", hf_hub_download)
    return calls


def _fake_release(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> list[str]:
    urls: list[str] = []

    def download_file(url: str, path: str, overwrite: bool = False) -> str:
        urls.append(url)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(payload)
        return path

    monkeypatch.setattr("insightface.utils.storage.download_file", download_file)
    return urls


def test_auraface_downloads_pinned_revision(
    model_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _fake_hub(
        monkeypatch, {"scrfd_10g_bnkps.onnx": _PINNED_DET, "glintr100.onnx": _PINNED_REC}
    )

    service = FaceEmbeddingService(face_model="auraface")
    service.load_model()

    assert {c["filename"] for c in calls} == {"scrfd_10g_bnkps.onnx", "glintr100.onnx"}
    assert all(c["repo_id"] == AURAFACE_REPO_ID for c in calls)
    assert all(c["revision"] == AURAFACE_REVISION for c in calls)
    assert _loaded_bytes(service, "recognition") == _PINNED_REC


def test_auraface_refuses_weights_with_unpinned_digest(
    model_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_hub(monkeypatch, {"scrfd_10g_bnkps.onnx": _PINNED_DET, "glintr100.onnx": _OTHER_REC})

    service = FaceEmbeddingService(face_model="auraface")
    with pytest.raises(ModelIntegrityError, match="glintr100.onnx"):
        service.load_model()
    assert service._face_app is None


def test_auraface_uses_verified_local_files_and_ignores_extra_onnx(
    model_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = model_env / "models" / "auraface"
    model_dir.mkdir(parents=True)
    (model_dir / "scrfd_10g_bnkps.onnx").write_bytes(_PINNED_DET)
    (model_dir / "glintr100.onnx").write_bytes(_PINNED_REC)
    (model_dir / "det_10g.onnx").write_bytes(_OTHER_DET)
    (model_dir / "a_recognition.onnx").write_bytes(_OTHER_REC)
    calls = _fake_hub(monkeypatch, {})

    service = FaceEmbeddingService(face_model="auraface")
    service.load_model()

    assert calls == []
    assert _loaded_bytes(service, "detection") == _PINNED_DET
    assert _loaded_bytes(service, "recognition") == _PINNED_REC
    assert np.allclose(_embedding(service), _unit_embedding(0.1), atol=1e-5)


def test_auraface_refetches_tampered_local_file(
    model_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = model_env / "models" / "auraface"
    model_dir.mkdir(parents=True)
    (model_dir / "scrfd_10g_bnkps.onnx").write_bytes(_PINNED_DET)
    (model_dir / "glintr100.onnx").write_bytes(_OTHER_REC)
    calls = _fake_hub(monkeypatch, {"glintr100.onnx": _PINNED_REC})

    service = FaceEmbeddingService(face_model="auraface")
    service.load_model()

    assert [c["filename"] for c in calls] == ["glintr100.onnx"]
    assert _loaded_bytes(service, "recognition") == _PINNED_REC


def test_buffalo_l_refuses_release_with_unpinned_digest(
    model_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    urls = _fake_release(
        monkeypatch, _zip({"det_10g.onnx": _OTHER_DET, "w600k_r50.onnx": _OTHER_REC})
    )

    service = FaceEmbeddingService(face_model="buffalo_l")
    with pytest.raises(ModelIntegrityError):
        service.load_model()
    assert urls and urls[0].endswith("/buffalo_l.zip")
    assert service._face_app is None


def test_buffalo_l_replaces_existing_pack_that_fails_digest(
    model_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = model_env / ".insightface" / "models" / "buffalo_l"
    model_dir.mkdir(parents=True)
    (model_dir / "det_10g.onnx").write_bytes(_OTHER_DET)
    (model_dir / "w600k_r50.onnx").write_bytes(_OTHER_REC)
    _fake_release(monkeypatch, _zip({"det_10g.onnx": _PINNED_DET, "w600k_r50.onnx": _PINNED_REC}))

    service = FaceEmbeddingService(face_model="buffalo_l")
    service.load_model()

    assert _loaded_bytes(service, "detection") == _PINNED_DET
    assert _loaded_bytes(service, "recognition") == _PINNED_REC


def test_ml_startup_disables_face_embedding_when_digest_mismatches(
    model_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_hub(monkeypatch, {"scrfd_10g_bnkps.onnx": _OTHER_DET, "glintr100.onnx": _OTHER_REC})
    get_ml_settings.cache_clear()
    try:
        assert get_ml_settings().face_model == "auraface"
        with TestClient(create_app()) as client:
            assert client.app.state.face_embedding_service is None
    finally:
        get_ml_settings.cache_clear()

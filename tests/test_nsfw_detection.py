"""NSFW threshold handling in the ML inference service (requires the ``ml`` extra)."""

import base64
import math

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("insightface")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from zepiris.ml_inference.app import create_app, get_ml_settings  # noqa: E402
from zepiris.ml_inference.blur_detection import BlurDetectionService  # noqa: E402
from zepiris.ml_inference.face_embedding import FaceEmbeddingService  # noqa: E402
from zepiris.ml_inference.image_quality_assessment import (  # noqa: E402
    ImageQualityAssessmentService,
)
from zepiris.ml_inference.nsfw_detection import NSFWDetectionService  # noqa: E402
from zepiris.ml_inference.routes import router as ml_router  # noqa: E402
from zepiris.ml_inference.spoof_detection import SpoofDetectionService  # noqa: E402

# Stricter than the 0.5 code default, like the value shipped in docker-compose.yml.
NSFW_THRESHOLD = 0.03
# Above NSFW_THRESHOLD but below the 0.5 default, so ignoring the configured value is caught.
NSFW_SCORE_UNSAFE = 0.2
NSFW_SCORE_SAFE = 0.01
LIVE_PROBABILITY = 0.9
BLUR_PROBABILITY = 0.05


class _FixedOutput(torch.nn.Module):
    """Model stand-in returning fixed logits; ``predict`` still derives the probability."""

    def __init__(self, value: torch.Tensor) -> None:
        super().__init__()
        self._value = value

    def forward(self, _image: torch.Tensor) -> torch.Tensor:
        return self._value


def _nsfw_logits(nsfw_probability: float) -> torch.Tensor:
    return torch.tensor([math.log(1.0 - nsfw_probability), math.log(nsfw_probability)])


def _live_logit(live_probability: float) -> torch.Tensor:
    return torch.tensor(math.log(live_probability / (1.0 - live_probability)))


def _blur_output(blur_probability: float) -> torch.Tensor:
    return torch.tensor([[blur_probability]])


def _sample_rgb() -> np.ndarray:
    image = np.zeros((48, 48, 3), dtype=np.uint8)
    image[:, :] = (30, 160, 70)
    return image


def _sample_b64() -> str:
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(_sample_rgb(), cv2.COLOR_RGB2BGR))
    assert ok
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _nsfw_service(nsfw_probability: float) -> NSFWDetectionService:
    service = NSFWDetectionService(
        huggingface_repo_id="", model_source="local", nsfw_threshold=NSFW_THRESHOLD
    )
    service._model = _FixedOutput(_nsfw_logits(nsfw_probability))
    return service


def _iqa_service(nsfw_probability: float) -> ImageQualityAssessmentService:
    spoof = SpoofDetectionService(huggingface_repo_id="", model_source="local")
    spoof._model = _FixedOutput(_live_logit(LIVE_PROBABILITY))
    blur = BlurDetectionService(huggingface_repo_id="", model_source="local")
    blur._model = _FixedOutput(_blur_output(BLUR_PROBABILITY))
    return ImageQualityAssessmentService(_nsfw_service(nsfw_probability), spoof, blur)


def _inference_client(nsfw_probability: float) -> TestClient:
    iqa = _iqa_service(nsfw_probability)
    app = FastAPI()
    app.include_router(ml_router)
    app.state.nsfw_service = iqa.nsfw_service
    app.state.spoof_service = iqa.spoof_service
    app.state.blur_service = iqa.blur_service
    app.state.face_embedding_service = None
    app.state.iqa_service = iqa
    return TestClient(app)


@pytest.mark.parametrize(
    ("nsfw_probability", "expected_safe"),
    [(NSFW_SCORE_UNSAFE, False), (NSFW_SCORE_SAFE, True)],
)
def test_nsfw_forward_applies_configured_threshold(
    nsfw_probability: float, expected_safe: bool
) -> None:
    result = _nsfw_service(nsfw_probability).forward(_sample_rgb())

    assert result.is_safe is expected_safe


def test_combined_assessment_fails_when_only_nsfw_exceeds_threshold() -> None:
    assessment = _iqa_service(NSFW_SCORE_UNSAFE).assess(_sample_rgb())

    assert assessment.spoof.is_live is True
    assert assessment.blur.is_sharp is True
    assert assessment.nsfw.is_safe is False
    assert assessment.passed is False


def test_combined_assessment_passes_when_all_checks_pass() -> None:
    assessment = _iqa_service(NSFW_SCORE_SAFE).assess(_sample_rgb())

    assert assessment.nsfw.is_safe is True
    assert assessment.passed is True


def test_nsfw_check_route_reports_unsafe_above_threshold() -> None:
    client = _inference_client(NSFW_SCORE_UNSAFE)

    response = client.post("/v1/iqa/nsfw_check", json={"image_b64": _sample_b64()})

    assert response.status_code == 200
    assert response.json()["is_safe"] is False


def test_assess_route_fails_when_nsfw_exceeds_threshold() -> None:
    client = _inference_client(NSFW_SCORE_UNSAFE)

    response = client.post("/v1/iqa/assess", json={"image_b64": _sample_b64()})

    assert response.status_code == 200
    body = response.json()
    assert body["spoof"]["is_live"] is True
    assert body["blur"]["is_sharp"] is True
    assert body["nsfw"]["is_safe"] is False
    assert body["passed"] is False


def test_inference_app_uses_nsfw_threshold_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ML_SERVICE_NSFW_THRESHOLD", str(NSFW_THRESHOLD))
    get_ml_settings.cache_clear()

    def fixed_loader(output: torch.Tensor):
        def load_model(self):
            self._model = _FixedOutput(output)
            return self._model

        return load_model

    def load_face(self: FaceEmbeddingService) -> object:
        self._face_app = object()
        return self._face_app

    monkeypatch.setattr(
        NSFWDetectionService, "load_model", fixed_loader(_nsfw_logits(NSFW_SCORE_UNSAFE))
    )
    monkeypatch.setattr(
        SpoofDetectionService, "load_model", fixed_loader(_live_logit(LIVE_PROBABILITY))
    )
    monkeypatch.setattr(
        BlurDetectionService, "load_model", fixed_loader(_blur_output(BLUR_PROBABILITY))
    )
    monkeypatch.setattr(FaceEmbeddingService, "load_model", load_face)

    payload = {"image_b64": _sample_b64()}
    try:
        with TestClient(create_app()) as client:
            nsfw_response = client.post("/v1/iqa/nsfw_check", json=payload)
            assess_response = client.post("/v1/iqa/assess", json=payload)
    finally:
        get_ml_settings.cache_clear()

    assert nsfw_response.json()["is_safe"] is False
    assert assess_response.json()["passed"] is False

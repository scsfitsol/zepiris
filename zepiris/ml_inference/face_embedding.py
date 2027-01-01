"""Face embedding service using InsightFace."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from insightface.app import FaceAnalysis
from insightface.app.common import Face
from insightface.model_zoo import model_zoo

from zepiris.ml_inference.base import ModelService, ModelServiceConfig
from zepiris.schemas.ml_inference import FaceEmbeddingResult

SUPPORTED_FACE_MODELS = ("auraface", "buffalo_l")

AURAFACE_REPO_ID = "fal/AuraFace-v1"
AURAFACE_REVISION = "af6d057c9b0ec4071d4c49c80e3539258798b609"
AURAFACE_DIR = Path("models/auraface")

# SHA-256 of the only ONNX files loaded for each model. Files that are missing or
# differ are downloaded again once; a mismatch after that aborts loading.
PINNED_MODEL_FILES: dict[str, dict[str, str]] = {
    "auraface": {
        "scrfd_10g_bnkps.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
        "glintr100.onnx": "a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60",
    },
    "buffalo_l": {
        "det_10g.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
        "w600k_r50.onnx": "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
    },
}
_ALLOWED_MODULES = ("detection", "recognition")


class ModelIntegrityError(RuntimeError):
    """Raised when a face model file does not match its pinned SHA-256 digest."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mismatched_files(model_dir: Path, pinned: Mapping[str, str]) -> list[str]:
    return [
        name
        for name, expected in pinned.items()
        if not (model_dir / name).is_file() or _sha256(model_dir / name) != expected
    ]


def _verified_model_files(model_dir: Path, pinned: Mapping[str, str]) -> list[Path]:
    paths = []
    for name, expected in pinned.items():
        path = model_dir / name
        if not path.is_file():
            raise ModelIntegrityError(f"Face model file {path} is missing")
        actual = _sha256(path)
        if actual != expected:
            raise ModelIntegrityError(
                f"Face model file {path} has SHA-256 {actual}, expected {expected}; "
                "refusing to load it"
            )
        paths.append(path)
    return paths


class _PinnedFaceAnalysis(FaceAnalysis):
    """FaceAnalysis built from an explicit list of verified ONNX files.

    ``FaceAnalysis.__init__`` loads every ``*.onnx`` in the model directory, so any
    extra file placed there could take over detection or recognition.
    """

    def __init__(self, model_files: Sequence[Path], providers: Sequence[str]) -> None:
        self.models = {}
        for path in model_files:
            model = model_zoo.get_model(str(path), providers=list(providers))
            taskname = getattr(model, "taskname", None)
            if taskname not in _ALLOWED_MODULES or taskname in self.models:
                raise ModelIntegrityError(f"Unexpected face model file {path} ({taskname})")
            self.models[taskname] = model
        missing = set(_ALLOWED_MODULES) - self.models.keys()
        if missing:
            raise ModelIntegrityError(f"Face model is missing modules: {sorted(missing)}")
        self.det_model = self.models["detection"]


class FaceEmbeddingService(ModelService):
    """Face embedding service using InsightFace.

    Supports AuraFace (default) and buffalo_l models.
    Uses InsightFace FaceAnalysis for detection + recognition.
    Selects the most central face that exceeds a minimum area threshold.
    Returns a 512-d normalized embedding vector.
    """

    def __init__(
        self,
        embedding_dim: int = 512,
        detection_size: tuple[int, int] = (640, 640),
        facial_area_threshold: float = 0.01,
        device: str = "cpu",
        face_model: str = "auraface",
    ) -> None:
        """Initialize face embedding service.

        Args:
            embedding_dim: Expected embedding dimension (default 512)
            detection_size: Face detection size as (width, height) tuple
            facial_area_threshold: Minimum face area as fraction of image area
            device: Inference device (for now only "cpu" is supported)
            face_model: Model to use from SUPPORTED_FACE_MODELS
        """
        if face_model not in SUPPORTED_FACE_MODELS:
            raise ValueError(
                f"Unsupported face model '{face_model}'. Choose from: {SUPPORTED_FACE_MODELS}"
            )
        self._embedding_dim = embedding_dim
        self._detection_size = detection_size
        self._facial_area_threshold = facial_area_threshold
        self._face_model = face_model
        self._face_app: FaceAnalysis | None = None
        config = ModelServiceConfig(
            model_name="face_embedding",
            device=device,
        )
        super().__init__(config)

    def _download_auraface(self) -> Path:
        """Fetch AuraFace weights at the pinned Hub revision unless verified copies exist."""
        pinned = PINNED_MODEL_FILES["auraface"]
        stale = _mismatched_files(AURAFACE_DIR, pinned)
        if stale:
            from huggingface_hub import hf_hub_download

            for name in stale:
                hf_hub_download(
                    AURAFACE_REPO_ID,
                    name,
                    revision=AURAFACE_REVISION,
                    local_dir=AURAFACE_DIR,
                    force_download=True,
                )
        return AURAFACE_DIR

    def _download_buffalo_l(self) -> Path:
        """Fetch the InsightFace buffalo_l pack unless verified copies exist."""
        model_dir = Path("~/.insightface/models/buffalo_l").expanduser()
        if _mismatched_files(model_dir, PINNED_MODEL_FILES["buffalo_l"]):
            from insightface.utils.storage import download

            download("models", "buffalo_l", force=True)
        return model_dir

    def load_model(self) -> FaceAnalysis:
        """Initialize InsightFace FaceAnalysis with the configured model.

        Only the detection and recognition files whose SHA-256 matches
        ``PINNED_MODEL_FILES`` are loaded.

        Returns:
            FaceAnalysis: Prepared model with detection + recognition only

        Raises:
            ModelIntegrityError: If a model file does not match its pinned digest
        """
        if self._face_app is not None:
            return self._face_app

        ctx_id = 0 if self.config.device != "cpu" else -1

        if self._face_model == "auraface":
            model_dir = self._download_auraface()
        elif self._face_model == "buffalo_l":
            model_dir = self._download_buffalo_l()
        else:
            raise ValueError(
                f"Unsupported face model '{self._face_model}'. Choose from: {SUPPORTED_FACE_MODELS}"
            )

        model_files = _verified_model_files(model_dir, PINNED_MODEL_FILES[self._face_model])
        app = _PinnedFaceAnalysis(model_files, providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=ctx_id, det_size=self._detection_size)

        self._face_app = app
        return self._face_app

    def preprocess(self, image_rgb: np.ndarray) -> dict:
        """Detect faces and select the most central face above area threshold.

        Args:
            image_rgb: Input image in RGB format, shape (H, W, 3), dtype uint8

        Returns:
            dict: {"image": original image, "face": selected Face object or None}
        """
        app = self.load_model()

        bboxes, kpss = app.det_model.detect(image_rgb, max_num=0, metric="default")

        if len(bboxes) == 0:
            return {"image": image_rgb, "face": None}

        h, w = image_rgb.shape[:2]
        img_area = h * w
        img_center = np.array([w / 2.0, h / 2.0])

        filtered_indices = []
        for i, box in enumerate(bboxes):
            x1, y1, x2, y2 = box[:4]
            face_area = (x2 - x1) * (y2 - y1)
            if face_area / img_area > self._facial_area_threshold:
                filtered_indices.append(i)

        candidates = filtered_indices if filtered_indices else list(range(len(bboxes)))

        selected_idx = 0
        min_dist = float("inf")
        for i in candidates:
            x1, y1, x2, y2 = bboxes[i][:4]
            center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])
            dist = np.linalg.norm(center - img_center)
            if dist < min_dist:
                min_dist = dist
                selected_idx = i

        face = Face(
            bbox=bboxes[selected_idx, :4],
            kps=kpss[selected_idx],
            det_score=bboxes[selected_idx, 4],
        )

        return {"image": image_rgb, "face": face}

    def predict(self, preprocessed_data: dict) -> tuple[np.ndarray, bool]:
        """Extract embedding for the detected face using the recognition model.

        Args:
            preprocessed_data: dict with "image" and "face" keys from preprocess()

        Returns:
            tuple[np.ndarray, bool]: Face embedding (shape (512,), dtype float32)
                                     and face_detected flag (True if face was found)
        """
        face = preprocessed_data["face"]
        if face is None:
            return np.zeros(self._embedding_dim, dtype=np.float32), False

        app = self.load_model()
        embedding = app.models["recognition"].get(preprocessed_data["image"], face)

        return np.asarray(embedding, dtype=np.float32), True

    def postprocess(self, output: tuple[np.ndarray, bool]) -> FaceEmbeddingResult:
        """L2-normalize embedding and wrap in result schema.

        Args:
            output: Tuple of (embedding, face_detected) from predict()

        Returns:
            FaceEmbeddingResult: Normalized embedding with face detection status and metadata
        """
        embedding, face_detected = output

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        embedding_list = embedding.astype(np.float32).tolist()
        return FaceEmbeddingResult(
            face_detected=face_detected,
            embedding=embedding_list,
            embedding_dim=len(embedding_list),
        )

    def embed(self, image_rgb: np.ndarray) -> FaceEmbeddingResult:
        """Generate face embedding from image.

        Convenience alias for ``forward()``.

        Args:
            image_rgb: Input face image in RGB format, shape (H, W, 3), dtype uint8

        Returns:
            FaceEmbeddingResult: L2-normalized embedding vector with face detection status and metadata
        """
        return self.forward(image_rgb)

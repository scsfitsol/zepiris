"""ZepIris — face pipeline API (MinIO, IQA, embeddings, Milvus)."""

from zepiris.image_limits import apply_opencv_limits
from zepiris.version import __version__

apply_opencv_limits()

__all__ = ("__version__",)

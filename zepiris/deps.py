import hmac
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from zepiris.config import Settings, get_settings
from zepiris.exceptions import FaceApiUnauthorizedError
from zepiris.services.embedding import FaceEmbeddingProvider
from zepiris.services.iqa import MLInferenceIQAService
from zepiris.services.milvus_store import MilvusFaceStore
from zepiris.services.minio_storage import MinioStorageService

_bearer = HTTPBearer(auto_error=False)


def settings_dep() -> Settings:
    return get_settings()


def minio_dep(request: Request) -> MinioStorageService:
    return request.app.state.minio_storage


def iqa_dep(request: Request) -> MLInferenceIQAService:
    return request.app.state.iqa


def embedding_dep(request: Request) -> FaceEmbeddingProvider:
    return request.app.state.embedding


def milvus_dep(request: Request) -> MilvusFaceStore:
    return request.app.state.milvus


SettingsDep = Annotated[Settings, Depends(settings_dep)]


def tenant_dep(
    settings: SettingsDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    """Return the tenant bound to the caller's bearer credential."""
    if credentials is None or not credentials.credentials:
        raise FaceApiUnauthorizedError()
    presented = credentials.credentials.encode("utf-8")
    tenant: str | None = None
    for credential, candidate in settings.face_api_tenants_by_credential().items():
        if hmac.compare_digest(presented, credential.encode("utf-8")):
            tenant = candidate
    if tenant is None:
        raise FaceApiUnauthorizedError()
    return tenant


MinioDep = Annotated[MinioStorageService, Depends(minio_dep)]
IQADep = Annotated[MLInferenceIQAService, Depends(iqa_dep)]
EmbeddingDep = Annotated[FaceEmbeddingProvider, Depends(embedding_dep)]
MilvusDep = Annotated[MilvusFaceStore, Depends(milvus_dep)]
TenantDep = Annotated[str, Depends(tenant_dep)]

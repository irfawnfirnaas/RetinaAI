from typing import Literal, Optional

from pydantic import BaseModel


class ApiErrorResponse(BaseModel):
    status: int
    code: str
    message: str
    detail: str


class DatabaseHealthInfo(BaseModel):
    status: Literal["connected", "disconnected"]
    database: str
    message: Optional[str] = None


class ModelComponentHealth(BaseModel):
    available: bool
    loaded: bool
    device: str
    weights_configured: bool
    message: Optional[str] = None


class ModelsHealthInfo(BaseModel):
    efficientnet: ModelComponentHealth
    unet: ModelComponentHealth
    gradcam: ModelComponentHealth


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    environment: str
    database: DatabaseHealthInfo
    models: ModelsHealthInfo

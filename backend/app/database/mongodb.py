import logging
from typing import Optional

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo import ASCENDING, DESCENDING
from pymongo.errors import PyMongoError

from app.core.config import Settings

logger = logging.getLogger(__name__)


class MongoDBManager:
    """Manages async Motor MongoDB client lifecycle and collection indexes."""

    def __init__(self) -> None:
        self.client: Optional[AsyncIOMotorClient] = None
        self.db: Optional[AsyncIOMotorDatabase] = None
        self.last_error: Optional[str] = None

    async def connect(self, settings: Settings) -> None:
        try:
            self.client = AsyncIOMotorClient(
                settings.mongodb_uri,
                serverSelectionTimeoutMS=3000,
                connectTimeoutMS=3000,
            )
            await self.client.admin.command("ping")
            self.db = self.client[settings.mongodb_db_name]
            self.last_error = None
            await self._ensure_indexes()
            logger.info(
                "Connected to MongoDB database '%s'.",
                settings.mongodb_db_name,
            )
        except PyMongoError as exc:
            self.last_error = "MongoDB connection failed."
            self.db = None
            logger.error("MongoDB connection unavailable: %s", type(exc).__name__)

    async def _ensure_indexes(self) -> None:
        if self.db is None:
            return
        screenings = self.db["screenings"]
        await screenings.create_index([("screening_id", ASCENDING)], unique=True)
        await screenings.create_index([("created_at", DESCENDING)])
        await screenings.create_index([("processing_status", ASCENDING)])
        await screenings.create_index([("severity_grade", ASCENDING)])

    async def ping(self) -> tuple[bool, Optional[str]]:
        if self.client is None or self.db is None:
            return False, self.last_error or "Database client not initialized."
        try:
            await self.client.admin.command("ping")
            self.last_error = None
            return True, None
        except PyMongoError as exc:
            self.last_error = f"Database ping failed ({type(exc).__name__})."
            return False, self.last_error

    async def disconnect(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
            self.db = None
            logger.info("Closed MongoDB connection.")


mongo_manager = MongoDBManager()

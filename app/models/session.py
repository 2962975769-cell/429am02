"""
数据库会话管理
"""

import os
import logging
from contextlib import contextmanager
from typing import Generator, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import QueuePool

from app.config import settings
from app.models.database import Base

logger = logging.getLogger(__name__)


class DatabaseManager:
    def __init__(
        self,
        database_url: str = None,
        pool_size: int = 5,
        max_overflow: int = 10,
        pool_timeout: int = 30,
        echo: bool = False
    ):
        self.database_url = database_url or settings.DATABASE_URL
        self.pool_size = pool_size
        self.max_overflow = max_overflow
        self.pool_timeout = pool_timeout
        self.echo = echo
        
        self.engine = None
        self.SessionLocal = None
        self._is_initialized = False
    
    def initialize(self):
        if self._is_initialized:
            return
        
        logger.info(f"Initializing database connection: {self.database_url}")
        
        connect_args = {}
        if self.database_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
        
        self.engine = create_engine(
            self.database_url,
            echo=self.echo,
            poolclass=QueuePool,
            pool_size=self.pool_size,
            max_overflow=self.max_overflow,
            pool_timeout=self.pool_timeout,
            pool_pre_ping=True,
            connect_args=connect_args
        )
        
        self.SessionLocal = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=self.engine
        )
        
        self._create_tables()
        
        self._is_initialized = True
        logger.info("Database initialized successfully")
    
    def _create_tables(self):
        try:
            Base.metadata.create_all(bind=self.engine)
            logger.info("Database tables created/verified")
        except Exception as e:
            logger.error(f"Failed to create tables: {e}")
            raise
    
    @contextmanager
    def get_session(self) -> Generator[Session, None, None]:
        if not self._is_initialized:
            self.initialize()
        
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Database session error: {e}")
            raise
        finally:
            session.close()
    
    def test_connection(self) -> bool:
        try:
            with self.get_session() as session:
                result = session.execute(text("SELECT 1"))
                result.scalar()
                return True
        except Exception as e:
            logger.error(f"Database connection test failed: {e}")
            return False
    
    def get_engine(self):
        if not self._is_initialized:
            self.initialize()
        return self.engine
    
    def dispose(self):
        if self.engine:
            self.engine.dispose()
            logger.info("Database engine disposed")


_db_manager: Optional[DatabaseManager] = None


def get_db_manager() -> DatabaseManager:
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
        _db_manager.initialize()
    return _db_manager


def get_db() -> Generator[Session, None, None]:
    db_manager = get_db_manager()
    with db_manager.get_session() as session:
        yield session

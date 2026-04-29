"""
数据访问层 - 基础Repository类
"""

import logging
from typing import TypeVar, Generic, List, Optional, Dict, Any, Type
from datetime import datetime

from sqlalchemy.orm import Session
from sqlalchemy import select, update, delete, func, and_, or_

from app.models.database import Base

logger = logging.getLogger(__name__)

T = TypeVar('T', bound=Base)


class BaseRepository(Generic[T]):
    def __init__(self, session: Session, model_class: Type[T]):
        self.session = session
        self.model_class = model_class
    
    def create(self, **kwargs) -> T:
        instance = self.model_class(**kwargs)
        self.session.add(instance)
        self.session.flush()
        return instance
    
    def get_by_id(self, entity_id: Any) -> Optional[T]:
        stmt = select(self.model_class).where(self.model_class.id == entity_id)
        result = self.session.execute(stmt)
        return result.scalar_one_or_none()
    
    def get_all(self, skip: int = 0, limit: int = 100) -> List[T]:
        stmt = select(self.model_class).offset(skip).limit(limit)
        result = self.session.execute(stmt)
        return result.scalars().all()
    
    def update(self, entity_id: Any, **kwargs) -> Optional[T]:
        instance = self.get_by_id(entity_id)
        if instance:
            for key, value in kwargs.items():
                if hasattr(instance, key):
                    setattr(instance, key, value)
            if hasattr(instance, 'updated_at'):
                instance.updated_at = datetime.utcnow()
            self.session.flush()
        return instance
    
    def delete(self, entity_id: Any) -> bool:
        instance = self.get_by_id(entity_id)
        if instance:
            self.session.delete(instance)
            self.session.flush()
            return True
        return False
    
    def count(self) -> int:
        stmt = select(func.count()).select_from(self.model_class)
        result = self.session.execute(stmt)
        return result.scalar() or 0
    
    def exists(self, entity_id: Any) -> bool:
        return self.get_by_id(entity_id) is not None

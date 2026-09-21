from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from pydantic import BaseModel
import logging
from datetime import datetime
import time

logger = logging.getLogger(__name__)

class AgentResult(BaseModel):
    status: str
    data: Optional[Any] = None
    errors: Optional[list[str]] = None
    execution_time: float

class BaseAgent(ABC):
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    async def run(self, *args, **kwargs) -> AgentResult:
        start_time = time.time()
        logger.info(f"Agent {self.name} started execution.")
        try:
            result_data = await self.execute(*args, **kwargs)
            execution_time = time.time() - start_time
            logger.info(f"Agent {self.name} completed in {execution_time:.2f}s.")
            return AgentResult(
                status="success",
                data=result_data,
                execution_time=execution_time
            )
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"Agent {self.name} failed: {str(e)}")
            return AgentResult(
                status="error",
                errors=[str(e)],
                execution_time=execution_time
            )

    @abstractmethod
    async def execute(self, *args, **kwargs) -> Any:
        pass

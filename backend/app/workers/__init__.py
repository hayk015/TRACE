"""TRACE Background Task Worker Configuration.

Uses Taskiq with Redis as the message broker.
Taskiq is used instead of Celery because Celery has broken Windows support.
Taskiq natively supports async/await and integrates with FastAPI dependencies.

To start the worker:
    cd backend
    taskiq worker app.workers.broker:broker
"""

from taskiq_redis import ListQueueBroker, RedisAsyncResultBackend
from app.config import settings

# Redis-backed broker for task distribution
broker = ListQueueBroker(
    url=settings.REDIS_URL,
).with_result_backend(
    RedisAsyncResultBackend(
        redis_url=settings.REDIS_URL,
    )
)

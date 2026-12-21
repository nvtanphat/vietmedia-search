"""Celery application routing all tasks through CPU workers (GPU owned solely by ai-service)."""
from __future__ import annotations

from celery import Celery

from backend.config import get_settings

settings = get_settings()
celery_app = Celery(
    "vietmedia_search",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["backend.workers.tasks"],
)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_reject_on_worker_lost=True,
    task_routes={
        "backend.workers.tasks.ingest_asset_task": {"queue": "cpu"},
        "backend.workers.tasks.delete_asset_purge_task": {"queue": "cpu"},
        "backend.workers.tasks.dispatch_outbox_task": {"queue": "cpu"},
        "backend.workers.tasks.recover_expired_leases_task": {"queue": "cpu"},
    },
    beat_schedule={
        "dispatch-outbox-every-5s": {
            "task": "backend.workers.tasks.dispatch_outbox_task",
            "schedule": 5.0,
        },
        "recover-expired-leases-every-60s": {
            "task": "backend.workers.tasks.recover_expired_leases_task",
            "schedule": 60.0,
        },
    },
)

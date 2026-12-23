"""Celery application routing all tasks through CPU workers (GPU owned solely by ai-service)."""

from __future__ import annotations

from celery import Celery

from apps.api.config import get_settings

settings = get_settings()
celery_app = Celery(
    "vietmedia_search",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["apps.worker.tasks"],
)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_reject_on_worker_lost=True,
    task_routes={
        "apps.worker.tasks.ingest_asset_task": {"queue": "cpu"},
        "apps.worker.tasks.delete_asset_purge_task": {"queue": "cpu"},
        "apps.worker.tasks.dispatch_outbox_task": {"queue": "cpu"},
        "apps.worker.tasks.recover_expired_leases_task": {"queue": "cpu"},
    },
    beat_schedule={
        "dispatch-outbox-every-5s": {
            "task": "apps.worker.tasks.dispatch_outbox_task",
            "schedule": 5.0,
        },
        "recover-expired-leases-every-60s": {
            "task": "apps.worker.tasks.recover_expired_leases_task",
            "schedule": 60.0,
        },
    },
)

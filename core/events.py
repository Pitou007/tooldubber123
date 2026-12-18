"""Application lifecycle event names and lightweight event constants."""

from __future__ import annotations

from enum import Enum


class AppEvent(str, Enum):
    """Lifecycle and pipeline events emitted across Hakz Tool."""

    APP_STARTED = "app.started"
    APP_SHUTTING_DOWN = "app.shutting_down"
    PROJECT_CREATED = "project.created"
    PROJECT_RECOVERED = "project.recovered"
    JOB_STARTED = "job.started"
    JOB_COMPLETED = "job.completed"
    JOB_FAILED = "job.failed"

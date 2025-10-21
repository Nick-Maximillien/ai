# app/monitor.py

import time
import socket
import os
import logging
from urllib.parse import urlparse
from collections import Counter, defaultdict, deque
from threading import RLock
from functools import wraps

from celery_worker import celery_app  # 👈 Ensure celery_worker.py is importable from root
from celery.app.control import Inspect

logger = logging.getLogger(__name__)

class EngineStats:
    def __init__(self, maxlen=100):
        # Inference
        self.inference_calls = 0
        self.inference_failures = 0

        # LLaMA metrics
        self.llama_success = 0
        self.llama_failures = 0

        # OpenAI metrics
        self.openai_success = 0
        self.openai_fallback = 0

        # Uploads
        self.total_uploads = 0
        self.whatsapp_uploads = 0
        self.web_uploads = 0

        # Health
        self.health_pings = 0

        # Detection tracking
        self.recent_detections = deque(maxlen=maxlen)
        self.class_counter = Counter()

        # Task tracking
        self.task_retries = defaultdict(int)
        self.task_successes = defaultdict(int)
        self.task_failures = defaultdict(int)

        # Latencies
        self.latencies = deque(maxlen=maxlen)
        self.task_latencies = defaultdict(lambda: deque(maxlen=maxlen))
        self.model_latencies = deque(maxlen=maxlen)

        # Exceptions
        self.exception_counter = Counter()
        self.start_time = time.time()
        self._lock = RLock()

    # ---------------------
    # Inference & model
    # ---------------------
    def record_inference(self, result_classes, latency_seconds: float = None):
        with self._lock:
            self.inference_calls += 1
            if result_classes:
                self.recent_detections.append(result_classes)
                self.class_counter.update(result_classes)
            else:
                self.inference_failures += 1
            if latency_seconds is not None:
                self.latencies.append(latency_seconds)

    def record_model_latency(self, seconds: float):
        with self._lock:
            if seconds > 0:
                self.model_latencies.append(seconds)

    def average_model_latency_sec(self):
        with self._lock:
            if not self.model_latencies:
                return 0.0
            return round(sum(self.model_latencies) / len(self.model_latencies), 4)

    def record_latency(self, operation: str, latency_seconds: float):
        with self._lock:
            if latency_seconds >= 0:
                self.task_latencies[operation].append(latency_seconds)

    # ---------------------
    # LLaMA & OpenAI
    # ---------------------
    def record_llama(self, success: bool):
        with self._lock:
            if success:
                self.llama_success += 1
            else:
                self.llama_failures += 1

    def record_openai(self, success: bool):
        with self._lock:
            if success:
                self.openai_success += 1
            else:
                self.openai_fallback += 1

    # ---------------------
    # Uploads & Health
    # ---------------------
    def record_upload(self, source: str):
        with self._lock:
            self.total_uploads += 1
            if source == "whatsapp":
                self.whatsapp_uploads += 1
            elif source == "web":
                self.web_uploads += 1

    def record_ping(self):
        with self._lock:
            self.health_pings += 1

    # ---------------------
    # Tasks & Exceptions
    # ---------------------
    def record_task_retry(self, task_name: str):
        with self._lock:
            self.task_retries[task_name] += 1

    def record_task_success(self, task_name: str, latency_seconds: float = None):
        with self._lock:
            self.task_successes[task_name] += 1
            if latency_seconds is not None:
                self.task_latencies[task_name].append(latency_seconds)

    def record_task_failure(self, task_name: str, latency_seconds: float = None):
        with self._lock:
            self.task_failures[task_name] += 1
            if latency_seconds is not None:
                self.task_latencies[task_name].append(latency_seconds)

    def record_exception(self, exception: Exception):
        with self._lock:
            self.exception_counter[exception.__class__.__name__] += 1

    # ---------------------
    # Logging support
    # ---------------------
    def log_event(self, event: str, **kwargs):
        """Record a generic event and log it."""
        logger.info(f"[{event}] {kwargs}")

    def log_exception(self, event: str, **kwargs):
        """Record a generic exception and log it."""
        logger.error(f"[{event}] {kwargs}")
        with self._lock:
            self.exception_counter[event] += 1

    # ---------------------
    # Celery
    # ---------------------
    def celery_status(self):
        redis_url = os.getenv("REDIS_URL")
        if not redis_url:
            return False
        try:
            parsed = urlparse(redis_url)
            redis_host = parsed.hostname
            redis_port = parsed.port or 6379
            sock = socket.create_connection((redis_host, redis_port), timeout=3)
            sock.close()
            return True
        except (socket.timeout, ConnectionRefusedError, OSError):
            return False

    def celery_task_status(self):
        try:
            inspector: Inspect = celery_app.control.inspect()
            return {
                "active": inspector.active() or {},
                "reserved": inspector.reserved() or {},
                "scheduled": inspector.scheduled() or {},
                "stats": inspector.stats() or {},
            }
        except Exception as e:
            logger.warning(f"Failed to inspect Celery workers: {e}")
            return {"active": {}, "reserved": {}, "scheduled": {}, "stats": {}}

    # ---------------------
    # Averages
    # ---------------------
    def average_latency(self):
        try:
            acquired = self._lock.acquire(timeout=0.5)
            if not acquired or not self.latencies:
                return 0.0
            return round(sum(self.latencies) / len(self.latencies), 4)
        except Exception:
            return 0.0
        finally:
            if acquired:
                self._lock.release()

    def average_latency_per_task(self):
        acquired = False
        try:
            acquired = self._lock.acquire(timeout=0.5)
            total = sum(sum(latencies) for latencies in self.task_latencies.values())
            count = sum(len(latencies) for latencies in self.task_latencies.values())
            return round(total / count, 4) if count else 0.0
        except Exception:
            return 0.0
        finally:
            if acquired:
                self._lock.release()

    # ---------------------
    # Snapshot
    # ---------------------
    def snapshot(self):
        with self._lock:
            uptime = time.time() - self.start_time
            return {
                "uptime_seconds": round(uptime, 2),
                "inference_total": self.inference_calls,
                "inference_failures": self.inference_failures,
                "llama_success": self.llama_success,
                "llama_failures": self.llama_failures,
                "openai_success": self.openai_success,
                "openai_fallback": self.openai_fallback,
                "total_uploads": self.total_uploads,
                "whatsapp_uploads": self.whatsapp_uploads,
                "web_uploads": self.web_uploads,
                "health_pings": self.health_pings,
                "recent_classes": list(self.class_counter.most_common(10)),
                "celery_reachable": self.celery_status(),
                "celery_tasks": self.celery_task_status(),
                "task_successes": dict(self.task_successes),
                "task_failures": dict(self.task_failures),
                "task_retries": dict(self.task_retries),
                "average_inference_latency_sec": self.average_latency(),
                "average_task_latency_sec": self.average_latency_per_task(),
                "average_model_latency_sec": self.average_model_latency_sec(),
                "exceptions": dict(self.exception_counter),
            }

# ---------------------
# Singleton
# ---------------------
monitor = EngineStats()

# ---------------------
# Decorator
# ---------------------
def trace_request():
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            start = time.time()
            try:
                return await func(*args, **kwargs)
            except Exception as e:
                monitor.record_exception(e)
                raise
            finally:
                duration = time.time() - start
                monitor.record_latency(func.__name__, duration)
        return wrapper
    return decorator

# ---------------------
# Logging shortcuts
# ---------------------
def log_event(event: str, **kwargs):
    logger.info(f"[{event}] {kwargs}")

def log_exception(event: str, **kwargs):
    logger.error(f"[{event}] {kwargs}")

def monitor_startup():
    log_event("monitor.startup", timestamp=time.time())

# ---------------------
# Aliases (backward-compatible)
# ---------------------
record_inference = monitor.record_inference
record_model_latency = monitor.record_model_latency
record_latency = monitor.record_latency
record_openai = monitor.record_openai
record_openai_call = monitor.record_openai
record_llama = monitor.record_llama
record_upload = monitor.record_upload
record_ping = monitor.record_ping
record_task_retry = monitor.record_task_retry
record_task_success = monitor.record_task_success
record_task_failure = monitor.record_task_failure
record_exception = monitor.record_exception
average_latency = monitor.average_latency
average_latency_per_task = monitor.average_latency_per_task
snapshot = monitor.snapshot
celery_status = monitor.celery_status

import os
from celery import Celery
from urllib.parse import urlparse
import ssl

# ✅ Load .env ONLY in development environments
if os.getenv("ENVIRONMENT", "development") != "production":
    from dotenv import load_dotenv
    load_dotenv()

# 🔑 Redis broker URL
REDIS_URL = os.getenv("REDIS_URL")
parsed_url = urlparse(REDIS_URL)

# 🚀 Create Celery app
celery_app = Celery(
    "app",  # Name of your FastAPI app package
    broker=REDIS_URL,
    include=["app.tasks"]
)

# 🔒 If using rediss://, enable SSL
if parsed_url.scheme == "rediss":
    celery_app.conf.broker_use_ssl = {
        "ssl_cert_reqs": ssl.CERT_NONE  # You can change to ssl.CERT_REQUIRED in production
    }

# ⚙️ Celery configuration
celery_app.conf.update(
    task_time_limit=120,
    task_soft_time_limit=90,
    worker_concurrency=2,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    broker_connection_retry_on_startup=True,
    broker_connection_retry=True,
    timezone='UTC',
    enable_utc=True,
    accept_content=["json"],
    task_serializer="json",
    # ✅ Task event tracking
    worker_send_task_events=True,
    task_send_sent_event=True,
)

# 🎯 Route specific tasks to custom queues
celery_app.conf.task_routes = {
    'app.tasks.background_insight_and_save': {'queue': 'insights'},
}

# 🖨️ Log broker info
print("🔌 Celery Redis broker:", REDIS_URL)
print("🔒 SSL enabled:", parsed_url.scheme == "rediss")

# 🖨️ Local run entry
if __name__ == '__main__':
    celery_app.start()

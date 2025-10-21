import logging
import os
import time
import uuid
import shutil
import requests
import sys
from pathlib import Path
from pydantic import BaseModel
from typing import List, Optional
from fastapi import FastAPI, Request, UploadFile, File, HTTPException, Header, Form
from fastapi.responses import PlainTextResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from jose import jwt, JWTError, ExpiredSignatureError
from app.routes import observe
from typing import Dict, Any, Union
from app.utils import download_image, analyze_image, generate_llama_insight, generate_openai_insight, generate_ai_insight, save_to_django, template_insight
import asyncio

# --------------------------
# OFFLINE TESTINGAND TASKS MODE FLAG
# --------------------------
OFFLINE_MODE = False
CELERY_MODE = False

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stderr)]
)
logger = logging.getLogger(__name__)
logger.info("🟢 Bootstrapping FastAPI main.py...")

# Monitoring support
try:
    from app.monitor import trace_request, log_event, log_exception, monitor_startup, monitor
    if not hasattr(monitor, "record_llama"):
        def record_llama(success: bool):
            monitor.record_openai(success)
        monitor.record_llama = record_llama
except Exception:
    logger.warning("⚠️ Monitoring not active.")
    def trace_request(): return lambda x: x
    def log_event(*args, **kwargs): pass
    def log_exception(*args, **kwargs): pass
    def monitor_startup(): pass
    class DummyMonitor:
        def record_upload(self, *args, **kwargs): pass
        def record_llama(self, *args, **kwargs): pass
        def record_ping(self, *args, **kwargs): pass
    monitor = DummyMonitor()

# Background health ping
async def health_ping_loop():
    while True:
        try:
            monitor.record_ping()
        except Exception as e:
            logger.warning(f"⚠️ Health ping failed: {e}")
        await asyncio.sleep(60)


# Celery
try:
    from celery_worker import celery_app
except Exception as e:
    logger.warning(f"⚠️ Celery import failed: {e}")
    celery_app = None

# Cloudinary
try:
    import cloudinary.uploader, cloudinary
    cloudinary.config(
        cloud_name=os.getenv("CLOUDINARY_CLOUD_NAME"),
        api_key=os.getenv("CLOUDINARY_API_KEY"),
        api_secret=os.getenv("CLOUDINARY_API_SECRET"),
        secure=True
    )
except Exception as e:
    logger.warning(f"⚠️ Cloudinary config failed: {e}")

# Twilio
try:
    from twilio.rest import Client
    twilio_client = Client(os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN"))
    TWILIO_AUTH = (os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN"))
except Exception as e:
    logger.warning(f"⚠️ Twilio client init failed: {e}")
    TWILIO_AUTH = None
    twilio_client = None

logger.info("✅ All safe imports completed.")

# Environment setup
ENVIRONMENT = os.getenv("ENVIRONMENT", "production")
MEDIA_DIR = Path("app/media")
MEDIA_DIR.mkdir(parents=True, exist_ok=True)
MAX_MEDIA = int(os.getenv("MAX_MEDIA", 10))
DJANGO_API_URLS = os.getenv("DJANGO_API_URLS")
ALLOWED_ORIGINS = [origin.strip() for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")]

logger.info(f"🔧 ENVIRONMENT: {ENVIRONMENT}")
logger.info(f"🔧 DJANGO_API_URL: {DJANGO_API_URLS}")
logger.info(f"🔧 ALLOWED_ORIGINS: {ALLOWED_ORIGINS}")
logger.info(f"🔧 MAX_MEDIA: {MAX_MEDIA}")

for var in ["DJANGO_API_URL", "CLOUDINARY_CLOUD_NAME", "TWILIO_ACCOUNT_SID", "DJANGO_SECRET_KEY"]:
    if not os.getenv(var):
        logger.warning(f"⚠️ ENV var '{var}' is not set!")

SECRET_KEY = os.getenv("DJANGO_SECRET_KEY")
ALGORITHM = "HS256"

logger.info(f"🚀 Starting FastAPI in {ENVIRONMENT.upper()} mode")

@asynccontextmanager
async def lifespan(app: FastAPI):
    if celery_app:
        try:
            response = celery_app.control.ping(timeout=1)
            if response:
                logger.info("✅ Celery is reachable.")
            else:
                logger.warning("⚠️ Celery did not respond to ping.")
        except Exception as e:
            logger.warning(f"⚠️ Celery connection issue at startup: {e}")
    else:
        logger.warning("⚠️ Celery is not available.")
    monitor_startup()
    asyncio.create_task(health_ping_loop())
    yield

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def safe_send_task(task_name, args=None, kwargs=None, retries=3, delay=2):
    args = args or []
    kwargs = kwargs or {}
    for attempt in range(1, retries + 1):
        try:
            if celery_app:
                celery_app.send_task(task_name, args=args, kwargs=kwargs)
                log_event("celery.task_sent", task=task_name, args=args, attempt=attempt)
                return True
        except Exception as e:
            log_exception("celery.task_send_failed", error=str(e), task=task_name, attempt=attempt)
            time.sleep(delay)
    log_exception("celery.task_send_aborted", task=task_name, retries=retries)
    return False

def decode_token(token: str, refresh_token: Optional[str] = None):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return {"username": payload.get("username"), "email": payload.get("email")}
    except ExpiredSignatureError:
        if refresh_token:
            try:
                response = requests.post(f"{DJANGO_API_URLS}/token/refresh/", json={"refresh": refresh_token})
                if response.status_code == 200:
                    new_access = response.json().get("access")
                    payload = jwt.decode(new_access, SECRET_KEY, algorithms=[ALGORITHM])
                    return {"username": payload.get("username"), "email": payload.get("email")}
                else:
                    logger.error(f"❌ Refresh failed: {response.text}")
            except Exception as e:
                logger.error(f"❌ Refresh error: {e}")
        raise HTTPException(status_code=401, detail="Token has expired.")
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token.")

# Helper to log LLaMA vs OpenAI source
def log_llama_result(source: str, image_id: Optional[str] = None):
    success = source != "llama-fail"
    monitor.record_llama(success)
    log_event("llama.insight",
              source=source,
              success=success,
              image_id=image_id)

# Copilot endpoint using unified insight + auth + weather context
@trace_request()
@app.post("/copilot/")
async def copilot_entry(
    request: Request,
    image: Optional[UploadFile] = File(None),
    authorization: Optional[str] = Header(None),
    x_refresh_token: Optional[str] = Header(None)
):
    llama_context = ""
    detections, raw_result = None, None
    user_message = None
    cloudinary_url = None
    weather_context = None
    location_context = None  

    # ---- AUTH ----
    token = authorization.replace("Bearer ", "") if authorization else None
    identity = decode_token(token, x_refresh_token) if token else {}
    username = identity.get("username") if identity else None
    email = identity.get("email") if identity else None
    phone_number = username if username else "web_user"
    profile_name = username or "Web App User"

    # ---- PARSE FORM DATA ----
    if request.headers.get("content-type", "").startswith("multipart/"):
        try:
            data = await request.form()
            user_message = data.get("message")
            weather_context = data.get("weather")
            location_context = data.get("location") 
        except Exception as e:
            logger.error(f"❌ Failed to parse multipart/form-data: {e}")
            log_exception("copilot.multipart_parse_failed", error=str(e))
            return {"reply": "Invalid form submission."}

    # ---- PARSE JSON BODY ----
    else:
        try:
            data = await request.json()
            user_message = data.get("message")
            weather_context = data.get("weather")
            location_context = data.get("location") 
        except Exception as e:
            logger.error(f"❌ Failed to parse JSON body: {e}")
            log_exception("copilot.json_parse_failed", error=str(e))
            return {"reply": "Invalid JSON submission."}

    try:
        if image:
            img_id = str(uuid.uuid4())
            img_path = MEDIA_DIR / f"copilot_{img_id}_{image.filename}"
            with open(img_path, "wb") as f:
                shutil.copyfileobj(image.file, f)
            detections, raw_result, _ = analyze_image(img_path)
            llama_context += f"\nDetected crop condition: {raw_result}" if raw_result else "\nNo clear detection was made."
            if not OFFLINE_MODE:
                upload_result = cloudinary.uploader.upload(str(img_path))
                cloudinary_url = upload_result.get("secure_url")
            else:
                cloudinary_url = str(img_path) # local fallback for development
        if user_message:
            llama_context += f"\nFarmer says: {user_message}"
            raw_result = raw_result or user_message
        if weather_context:
            llama_context += f"\nWeather context: {weather_context}"   
        if location_context:
            llama_context += f"\nFarmer location: {location_context}"

        logger.info(f"Flattened context for NLP: {llama_context}") 

        if not llama_context.strip():
            return {"reply": "No input provided (text, image, or weather)."}
        try:
            if image:
                insight, source = generate_llama_insight(llama_context)
            else:
                insight, source = generate_ai_insight(raw_result)
        except Exception as e:
            logger.warning(f"❌ Insight generation failed")
            logger.warning("copilot.insight_failed")
            insight = template_insight(raw_result)
            source = "template"
        log_llama_result(source)
        if not insight:
            insight = "No advice available"
        payload = {
            "cloudinary_url": cloudinary_url,
            "raw_result": raw_result,
            "phone_number": phone_number,
            "profile_name": profile_name,
            "email": email,
            "insight": insight,
            "source": source, 
        }
        
        if CELERY_MODE:
            # Enqueue tasks
            safe_send_task("app.tasks.background_insight_and_save", args=[payload])
        else:
            # Direct backend save
            if DJANGO_API_URLS:
                headers = {"Authorization": f"Bearer {token}"} if token else {}
                try:
                    response = save_to_django(f"{DJANGO_API_URLS}/diagnosis/",  payload, headers=headers, timeout=(5, 15))
                    if response is None:
                        logger.warning("Django save failed: No response received")
                    elif response.status_code not in [200, 201, 202]:
                        logger.warning(f"Django save failed: {response.status_code} | {response.text}")
                except Exception as e:
                    logger.warning(f"Django save error: {e}")

        return {
            "reply": insight,
            "detections": detections if image else None,
            "raw_result": raw_result,
            "cloudinary_url": cloudinary_url,
            "source": source
        }
    except Exception as e:
        logger.error(f"❌ Copilot unexpected error: {e}")
        log_exception("copilot.unexpected_error", error=str(e))
        raise HTTPException(status_code=500, detail="Copilot failed")
        

# WhatsApp webhook
@trace_request()
@app.post("/whatsapp-webhook/")
async def whatsapp_webhook(request: Request):
    form = await request.form()
    from_number = form.get("From")
    profile_name = form.get("ProfileName", "Unknown")
    user_message = form.get("Body")
    detections_all = []

    # --- handle upto MAX_MEDIA images ---
    for i in range(MAX_MEDIA):
        media_url = form.get(f"MediaUrl{i}")
        media_type = form.get(f"MediaContentType{i}")
        if not media_url or not media_type or not media_type.startswith("image/"):
            continue
        
        image_id = str(uuid.uuid4())
        image_path = MEDIA_DIR / f"whatsapp_{image_id}.jpg"

        try:
            # download (download_image)
            download_image(media_url, image_path, auth=TWILIO_AUTH)
            log_event("image.downloaded", source="whatsapp", index=i, image_id=image_id)

            # upload to cloudinary unless OFFLINE_MODE; if offline, use local path as fallback
            if not OFFLINE_MODE:
                upload_result = cloudinary.uploader.upload(str(image_path))
                cloudinary_url = upload_result.get("secure_url")
            else:
                cloudinary_url = str(image_path) # local fallback for development
            
            detections, raw_result, _ = analyze_image(image_path)
            if not raw_result:
                # nothing useful from inference - skip this media item
                continue

            payload = {
                "cloudinary_url": cloudinary_url,
                "raw_result": raw_result,
                "phone_number": from_number,
                "profile_name": profile_name,
                "email": None,
            } 

            if CELERY_MODE:
                # # Enqueue tasks
                try:
                    safe_send_task(
                        'app.tasks.background_insight_and_save',
                        args=[payload]
                        )
                except Exception as e:
                    logger.warning(f"Task dispatch failed: {e}")
            else:
                # Generate insight and save synchronously
                try:
                    insight, source = generate_llama_insight(raw_result)
                except Exception as e:
                    logger.warning(f"Insight generation failed: {e}")
                    insight, source = "Insight could not be generated.", "fail"

                payload["insight"] = insight
                payload["source"] = source

                if DJANGO_API_URLS:
                    try:
                        res = save_to_django(f"{DJANGO_API_URLS.rstrip('/')}/diagnosis/", payload, timeout=(5, 15))
                        if hasattr(res, "status_code") and res.status_code not in (200, 201, 202):
                            logger.warning(f"Django save failed: {res.status_code} | {getattr(res, 'text', '')}")
                    except Exception as e:
                        logger.warning(f"Failed to save Whatsapp diagnosis: {e}")

            detections_all.append((cloudinary_url, raw_result))

        except Exception as e:
            logger.exception(f"Failed processing Whatsapp media {media_url}: {e}")

    # text only case
    if not detections_all and user_message:
        raw_result = user_message.strip()
        payload = {
                "cloudinary_url": None,
                "raw_result": raw_result,
                "phone_number": from_number,
                "profile_name": profile_name,
                "email": None,
            }

        if CELERY_MODE:
            # Enque tasks
            try:
                safe_send_task(
                    'app.tasks.background_insight_and_save',
                    args=[payload]
                    )
            except Exception as e:
                    logger.warning(f"Task dispatch failed: {e}") 
        else:
            try:
                insight, source = generate_llama_insight(raw_result) 
            except Exception as e:
                logger.warning(f"Insight generation failed")
                

            payload["insight"] = template_insight(raw_result)
            payload["source"] = "template"

            if DJANGO_API_URLS:
                try:
                    save_to_django(f"{DJANGO_API_URLS.strip('/')}/diagnosis/", payload, timeout=(5, 15))
                except Exception as e:
                    logger.warning(f"Failed to save text-only Whatsapp diagnosis: {e}")

            # Return insight in sync mode
            return PlainTextResponse(insight)
        
        return PlainTextResponse("🧠 Insight generation in progress... (check back shortly)")

    if not detections_all:
        return PlainTextResponse("Please send a sick plant photo or a text description for AI advice.")

    response_lines = ["🧠 Crop Detection: Insight generation in progress..."]
    for url, result in detections_all:
        response_lines.append(f"{url}: {result}")
        
    # append insight in celery_mode false
    if not CELERY_MODE:
        response_lines.append(f"\n🧠 Insight:\n{insight}")

    return PlainTextResponse("\n".join(response_lines))        


# Clean CV + Templates endpoint
@trace_request()
@app.post("/uploader/")
async def uploader(
    request: Request,
    image: Optional[UploadFile] = File(None),
    authorization: Optional[str] = Header(None),
    x_refresh_token: Optional[str] = Header(None)
):
    llama_context = ""
    detections, raw_result = None, None
    user_message = None
    cloudinary_url = None
    weather_context = None
    location_context = None  

    # ---- AUTH ----
    token = authorization.replace("Bearer ", "") if authorization else None
    identity = decode_token(token, x_refresh_token) if token else {}
    username = identity.get("username") if identity else None
    email = identity.get("email") if identity else None
    phone_number = username if username else "web_user"
    profile_name = username or "Web App User"

    # ---- PARSE FORM DATA ----
    if request.headers.get("content-type", "").startswith("multipart/"):
        try:
            data = await request.form()
            user_message = data.get("message")
            weather_context = data.get("weather")
            location_context = data.get("location") 
        except Exception as e:
            logger.error(f"❌ Failed to parse multipart/form-data: {e}")
            log_exception("uploader.multipart_parse_failed", error=str(e))
            return {"reply": "Invalid form submission."}

    # ---- PARSE JSON BODY ----
    else:
        try:
            data = await request.json()
            user_message = data.get("message")
            weather_context = data.get("weather")
            location_context = data.get("location") 
        except Exception as e:
            logger.error(f"❌ Failed to parse JSON body: {e}")
            log_exception("uploader.json_parse_failed", error=str(e))
            return {"reply": "Invalid JSON submission."}

    try:
        if image:
            img_id = str(uuid.uuid4())
            img_path = MEDIA_DIR / f"uploader_{img_id}_{image.filename}"
            with open(img_path, "wb") as f:
                shutil.copyfileobj(image.file, f)
            detections, raw_result, _ = analyze_image(img_path)
            llama_context += f"\nDetected crop condition: {raw_result}" if raw_result else "\nNo clear detection was made."
            if not OFFLINE_MODE:
                upload_result = cloudinary.uploader.upload(str(img_path))
                cloudinary_url = upload_result.get("secure_url")
            else:
                cloudinary_url = str(img_path) # local fallback for development
        if user_message:
            llama_context += f"\nFarmer says: {user_message}"
            raw_result = raw_result or user_message
        if weather_context:
            llama_context += f"\nWeather context: {weather_context}"   
        if location_context:
            llama_context += f"\nFarmer location: {location_context}"

        logger.info(f"Flattened context for NLP: {llama_context}") 

        if not llama_context.strip():
            return {"reply": "No input provided (text, image, or weather)."}
        source = "template"
        try:
            if image:
                insight = template_insight(raw_result)
            else:
                insight = template_insight(raw_result)
        except Exception as e:
            logger.error(f"❌ Insight generation failed: {e}")
            log_exception("copilot.insight_failed", error=str(e))
            insight, source = "⚠️ Insight could not be generated.", "fail"
        log_llama_result(source)
        if not insight:
            insight = "No advice available"
        payload = {
            "cloudinary_url": cloudinary_url,
            "raw_result": raw_result,
            "phone_number": phone_number,
            "profile_name": profile_name,
            "email": email,
            "insight": insight,
           # "source": "template", 
        }
        
        if CELERY_MODE:
            # Enqueue tasks
            safe_send_task("app.tasks.background_insight_and_save", args=[payload])
        else:
            # Direct backend save
            if DJANGO_API_URLS:
                headers = {"Authorization": f"Bearer {token}"} if token else {}
                try:
                    response = save_to_django(f"{DJANGO_API_URLS}/diagnosis/",  payload, headers=headers, timeout=(5, 15))
                    if response is None:
                        logger.warning("Django save failed: No response received")
                    elif response.status_code not in [200, 201, 202]:
                        logger.warning(f"Django save failed: {response.status_code} | {response.text}")
                except Exception as e:
                    logger.warning(f"Django save error: {e}")

        return {
            "reply": insight,
            "detections": detections if image else None,
            "raw_result": raw_result,
            "cloudinary_url": cloudinary_url,
            "source": "template"
        }
    except Exception as e:
        logger.error(f"❌ Copilot unexpected error: {e}")
        log_exception("copilot.unexpected_error", error=str(e))
        raise HTTPException(status_code=500, detail="Copilot failed")


class InsightRequest(BaseModel):
    raw_result: str
    weather: Optional[Union[Dict[str, Any], str]] = None
    location: Optional[Union[Dict[str, Any], str]] = None


@app.post("/generate_insight/")
async def generate_insight(payload: InsightRequest):
    raw_result = payload.raw_result
    weather_context = payload.weather
    location_context = payload.location
    if not raw_result:
        return JSONResponse(
            {"error": "raw_result is required"}, status_code=400
        )
    llama_context = raw_result
    if weather_context:
        llama_context += f"\nWeather context: {weather_context}"
    if location_context:
        llama_context += f"\nFarmer location: {location_context}"

    logger.info(f"Flattened context for NLP: {llama_context}") 
            
    try:
        insight, source = generate_llama_insight(llama_context)
    except Exception as e:
        monitor.log_exception("generate_insight_failed", error=str(e))
        insight = template_insight(raw_result)
        source = "template"
    if source == "fail" and generate_openai_insight:
        try:
            insight, source = generate_openai_insight(llama_context)
        except Exception as e:
            monitor.log_exception("generate_insight_openai_failed", error=str(e))
            insight = template_insight(raw_result)
            source = "template"
    return {"insight": insight, "source": source}

@app.post("/generate_template_insight/")
async def generate_template_insight(payload: InsightRequest):
    raw_result = payload.raw_result
    if not raw_result:
        return JSONResponse(
            {"error": "raw_result is required"}, status_code=400
        )
    llama_context = raw_result

            
    try:
        insight = template_insight(raw_result)
    except Exception as e:
        monitor.log_exception("generate_template_insight_failed", error=str(e))
        insight = template_insight(raw_result)

    return {"insight": insight}    


# Health
@trace_request()
@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    monitor.record_ping()
    return JSONResponse(content={"status": "ok"})

# Include existing observe routes
app.include_router(observe.router, prefix="/observe")
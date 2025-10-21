import os
import json
import time
import shutil
import requests
from pathlib import Path
from typing import Tuple, Optional
from app.inference import run_inference
from app.monitor import monitor  # Observability

# Load .env in dev
if os.getenv("ENVIRONMENT") != "production":
    from dotenv import load_dotenv
    load_dotenv()  


# Check if the secret file exists (Render mounts automatically)
sa_path = Path("/etc/secrets/gcp_sa.json")
if sa_path.exists():
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(sa_path)


# Optional OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai_client = None
if OPENAI_API_KEY:
    try:
        from openai import OpenAI
        openai_client = OpenAI(api_key=OPENAI_API_KEY, base_url="https://api.openai.com/v1")
        print("OpenAI client initialized")
    except Exception as e:
        print(f"OpenAI client init failed: {e}")
        openai_client = None

# Optional Hugging Face
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")
HF_MODEL = os.getenv("HF_MODEL", "meta-llama/Llama-2-7b-chat-hf")

# ✅ Render NLP Server
NLP_SERVER_URL = os.getenv("NLP_SERVER_URL", "https://nlp-server-8k8j.onrender.com/generate")

# ✅ Structured fallback templates
TEMPLATES = {
    "Maize Blight": "1. Crop impact: Leaves turn brown and may reduce yield.\n2. Treatment: Remove affected leaves and apply copper fungicide.\n3. Prevention: Rotate maize varieties and avoid overwatering.",
    "Fall Armyworm": "1. Crop impact: Larvae eat leaves, reducing photosynthesis.\n2. Treatment: Handpick larvae or use neem oil.\n3. Prevention: Interplant maize with legumes and maintain clean fields.",
    "no valid disease detected": "1. Crop impact: No disease detected.\n2. Treatment: Keep monitoring crops, remove weeds, and water appropriately.\n3. Prevention: Maintain good field hygiene and crop rotation."
}

def template_insight(raw_result: str) -> str:
    """Return curated template-based advice as last fallback"""
    if not raw_result or raw_result.lower() in ["no detections", "none"]:
        key = "no valid disease detected"
    else:
        key = raw_result.split(",")[0].strip()
    return TEMPLATES.get(key, TEMPLATES["no valid disease detected"])

def download_image(url: str, save_path: Path, auth=None):
    """Download image from Twilio or web uploads"""
    try:
        response = requests.get(url, stream=True, auth=auth, timeout=10)
        response.raise_for_status()
        with open(save_path, "wb") as f:
            shutil.copyfileobj(response.raw, f)
        print(f"✅ Image downloaded successfully to: {save_path}")
    except Exception as e:
        print(f"❌ Error downloading image: {e}")
        monitor.log_exception("image_download_failed", url=str(url), error=str(e))


def generate_ai_insight(raw_result: str, user_message: Optional[str] = None, weather: Optional[str] = None, location: Optional[str] = None) -> Tuple[str, str]:
    """
    Unified insight generation with graceful degradation:
    Tries Gemini → NLP server → Hugging Face → Local LLaMA → OpenAI → Templates
    """

    # --- Clean raw_result ---
    disease_name = raw_result.split(",")[0].strip() if raw_result else ""
    if not disease_name or disease_name.lower() in ["no detections", "none"]:
        disease_name = "no valid disease detected"

    # --- Construct structured prompt ---
    prompt = f"""
You are an experienced Kenyan agricultural extension officer.

Detected crop issue: {disease_name}

Instructions:
1. Explain clearly what this problem means for the crop in simple terms.
2. Provide one practical treatment or control step, ideally using local and affordable methods.
3. Give one prevention tip for future crops.
4. If no valid crop disease is detected, reply as a friendly assistant giving general crop care advice.
5. Keep your response structured in three numbered points.
6. Max 100 words, warm and practical tone.
7. Avoid repeating the detection name unnecessarily.

Context:
{f'Weather: {weather}' if weather else ''}
{f'Farmer message: {user_message}' if user_message else ''}
{f'Location: {location}' if location else ''}
"""

    # --- Gemini (Vertex AI) ---
    try:
        from vertexai import init as vertex_init
        from vertexai.generative_models import GenerativeModel, GenerationConfig

        gcp_project = os.getenv("GCP_PROJECT_ID")
        vertex_init(project=gcp_project, location="us-central1")
        gemini_model = GenerativeModel("gemini-2.5-flash")

        gen_cfg = GenerationConfig(temperature=0.6, top_p=0.9, max_output_tokens=300)  # more consistent output
        start_time = time.time()
        response = gemini_model.generate_content([prompt], generation_config=gen_cfg)
        latency = time.time() - start_time
        content = getattr(response, "text", "").strip()
        if content:
            monitor.log_event("ai_insight_generated", source="gemini", latency=latency, raw_result=raw_result)
            monitor.record_model_latency(latency)
            return content[:1400], "gemini"
    except Exception as e:
        monitor.log_exception("ai_insight_failed", source="gemini", error=str(e))
        print(f"❌ Gemini failed: {e}")

    # --- NLP Server ---
    try:
        resp = requests.post(NLP_SERVER_URL, json={"prompt": prompt, "max_tokens": 200}, timeout=60)
        resp.raise_for_status()
        content = resp.json().get("response", "").strip()
        if content:
            monitor.log_event("ai_insight_generated", source="nlp-server", raw_result=raw_result)
            return content[:1400], "nlp-server"
    except Exception as e:
        monitor.log_exception("ai_insight_failed", source="nlp-server", error=str(e))
        print(f"❌ NLP Server failed: {e}")

    # --- Hugging Face ---
    if HUGGINGFACE_API_KEY:
        try:
            headers = {"Authorization": f"Bearer {HUGGINGFACE_API_KEY}"}
            response = requests.post(
                f"https://api-inference.huggingface.co/models/{HF_MODEL}",
                headers=headers,
                json={"inputs": prompt, "parameters": {"max_new_tokens": 200}},
                timeout=60,
            )
            response.raise_for_status()
            data = response.json()
            content = ""
            if isinstance(data, list) and len(data) > 0:
                content = data[0].get("generated_text", "").strip()
            elif isinstance(data, dict) and "generated_text" in data:
                content = data["generated_text"].strip()
            if content:
                monitor.log_event("ai_insight_generated", source="huggingface", raw_result=raw_result)
                return content[:1400], "huggingface"
        except Exception as e:
            monitor.log_exception("ai_insight_failed", source="huggingface", error=str(e))
            print(f"❌ Hugging Face failed: {e}")

    # --- Local LLaMA ---
    try:
        response = requests.post("http://localhost:11434/api/generate", json={"model": "llama3", "prompt": prompt}, timeout=3000)
        response.raise_for_status()
        content_chunks = []
        for line in response.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line.decode("utf-8"))
                if "response" in data:
                    content_chunks.append(data["response"])
                if data.get("done"):
                    break
            except:
                continue
        content = "".join(content_chunks).strip()
        if content:
            monitor.record_llama(True)
            monitor.log_event("ai_insight_generated", source="llama3-local", raw_result=raw_result)
            return content[:1400], "llama3-local"
    except Exception as e:
        monitor.record_llama(False)
        monitor.log_exception("ai_insight_failed", source="llama3-local", error=str(e))
        print(f"❌ Local LLaMA failed: {e}")

    # --- OpenAI ---
    if openai_client:
        try:
            response = openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0.7,
            )
            content = response.choices[0].message.content.strip()
            if content:
                monitor.record_openai(True)
                monitor.log_event("ai_insight_generated", source="openai", raw_result=raw_result)
                return content[:1400], "openai"
        except Exception as e:
            monitor.record_openai(False)
            monitor.log_exception("ai_insight_failed", source="openai", error=str(e))
            print(f"❌ OpenAI failed: {e}")

    # --- Template fallback ---
    content = template_insight(raw_result)
    monitor.log_event("ai_insight_generated", source="template", raw_result=raw_result)
    return content, "template"


# -----------------------------
# The rest of your functions remain unchanged
# -----------------------------
def analyze_image(file_path: Path) -> Tuple[Optional[list], Optional[str], Optional[bytes]]:
    try:
        with open(file_path, "rb") as f:
            image_bytes = f.read()
        detections = run_inference(image_bytes)
        raw_result = "No detections" if not detections else ", ".join([d["class_name"] for d in detections])
        class_list = [d["class_name"] for d in detections] if detections else []
        monitor.record_inference(class_list)
        return detections, raw_result, image_bytes
    except Exception as e:
        monitor.log_exception("inference_failed", error=str(e))
        return None, None, None

def save_to_django(api_url: str, data: dict, headers: Optional[dict] = None, timeout: Tuple[int, int] = (5, 15)) -> Optional[dict]:
    try:
        response = requests.post(api_url, json=data, headers=headers, timeout=timeout)
        response.raise_for_status()
        monitor.log_event("data_posted_to_django", url=api_url, payload_keys=list(data.keys()))
        return response
    except Exception as e:
        monitor.log_exception("data_post_failed", url=api_url, error=str(e))
        return None

def generate_llama_insight(raw_result: str, user_message: Optional[str] = None, weather: Optional[str] = None, location: Optional[str] = None, use_nlp_server: bool = False) -> Tuple[str, str]:
    if use_nlp_server:
        try:
            resp = requests.post(NLP_SERVER_URL, json={"prompt": raw_result, "max_tokens": 200}, timeout=3100)
            resp.raise_for_status()
            return resp.json().get("response", ""), "nlp-server"
        except:
            pass
    return generate_ai_insight(raw_result, user_message=user_message, weather=weather, location=location)

def generate_openai_insight(raw_result: str, user_message: Optional[str] = None, weather: Optional[str] = None, location: Optional[str] = None, use_nlp_server: bool = False) -> Tuple[str, str]:
    if use_nlp_server:
        try:
            resp = requests.post(NLP_SERVER_URL, json={"prompt": raw_result, "max_tokens": 200}, timeout=3100)
            resp.raise_for_status()
            return resp.json().get("response", ""), "nlp-server"
        except:
            pass
    return generate_ai_insight(raw_result, user_message=user_message, weather=weather, location=location)

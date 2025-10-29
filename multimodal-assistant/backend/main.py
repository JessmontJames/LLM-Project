from fastapi import FastAPI, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import requests
import base64
import io
import json
import traceback

app = FastAPI(title="Multi-Modal Assistant API")

# Allow frontend (Streamlit) to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"


# Function to call Ollama API
def call_ollama(payload):
    try:
        print("\n[INFO] Sending payload to Ollama...")
        response = requests.post(OLLAMA_URL, json=payload)
        print(f"[DEBUG] Ollama HTTP {response.status_code}")
        print(f"[DEBUG] Ollama raw response: {response.text[:500]}...")  # limit for readability

        response.raise_for_status()
        data = response.json()

        if "response" in data:
            return data["response"]
        else:
            return f"No 'response' field found in Ollama output. Raw: {data}"

    except requests.RequestException as e:
        print("[ERROR] Request to Ollama failed:", str(e))
        traceback.print_exc()
        return f"Request failed: {e}"

    except json.JSONDecodeError:
        print("[ERROR] Failed to decode JSON from Ollama.")
        return f"Failed to decode JSON from Ollama. Raw text: {response.text[:300]}"

    except Exception as e:
        print("[ERROR] Unexpected exception in call_ollama:", str(e))
        traceback.print_exc()
        return f"Unexpected error: {e}"


@app.post("/multimodal-query")
async def multimodal_query(
    question: str = Form(None),
    image: UploadFile = None
):
    if not question and not image:
        return {"error": "Please provide a question or an image."}

    image_base64 = None

    # Convert image to base64 PNG (works with webp/jpg/png)
    if image:
        try:
            print(f"[INFO] Processing uploaded image: {image.filename}")
            img = Image.open(io.BytesIO(await image.read())).convert("RGB")
            buffer = io.BytesIO()
            img.save(buffer, format="PNG")
            image_bytes = buffer.getvalue()
            image_base64 = base64.b64encode(image_bytes).decode("utf-8")
            print("[INFO] Image successfully encoded to base64.")
        except Exception as e:
            print("[ERROR] Failed to process image:", str(e))
            traceback.print_exc()
            return {"error": f"Failed to process image: {e}"}

    payload = {
        "model": "llava:latest",  # ✅ must include full tag
        "prompt": question or "Describe the uploaded image in detail.",
        "stream": False,          # ✅ disable streaming for stability
    }

    if image_base64:
        payload["images"] = [image_base64]

    print(f"[INFO] Sending to Ollama model: {payload['model']}")
    result = call_ollama(payload)

    print("[INFO] Response from Ollama complete.")
    return {"response": result}

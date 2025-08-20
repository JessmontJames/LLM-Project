# backend/main.py

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import ollama
import uuid
import logging
from typing import Optional

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

app = FastAPI(
    title="LocalGenius Chat API",
    description="Backend for a real-time chat application using Ollama local LLMs."
)

# --- CORS Configuration ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- In-memory Chat History Storage ---
chat_histories = {}

# --- Pydantic Model for Request Body ---
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    model: str = "llama3"

# --- Chat Endpoint ---
@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    """
    Handles incoming chat messages, interacts with Ollama, and returns the LLM's response.
    Maintains in-memory chat history based on session_id.
    """
    # Generate a new session_id if not provided
    session_id = request.session_id if request.session_id else str(uuid.uuid4())
    logging.info(f"Received request for session_id: {session_id}")

    # Initialize chat history for the session if it doesn't exist
    if session_id not in chat_histories:
        chat_histories[session_id] = []
        logging.info(f"New session created: {session_id}")

    # Add the user's message to the history
    chat_histories[session_id].append({"role": "user", "content": request.message})

    try:
        # Call Ollama with the full chat history for context
        response = ollama.chat(
            model=request.model,
            messages=chat_histories[session_id]
        )

        # Extract the assistant's response
        assistant_message_content = response['message']['content']
        logging.info(f"Ollama response for session {session_id}: {assistant_message_content[:50]}...")

        # Add the assistant's response to the history
        chat_histories[session_id].append({"role": "assistant", "content": assistant_message_content})

        # Return the response along with the session_id
        return {
            "session_id": session_id,
            "response": assistant_message_content
        }

    except ollama.ResponseError as e:
        logging.error(f"Ollama Response Error for session {session_id}: {e}")
        # Change e.message to str(e) to correctly get the error message from ResponseError
        raise HTTPException(status_code=500, detail=f"Ollama Error: {str(e)}")
    except Exception as e:
        logging.error(f"An unexpected error occurred for session {session_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")

# --- Root Endpoint (Optional, for testing if API is alive) ---
@app.get("/")
async def read_root():
    return {"message": "LocalGenius Chat API is running!"}

# --- How to Run this FastAPI application ---
# 1. Save this code as `main.py` inside your `backend` directory.
# 2. Open your terminal, navigate to the `backend` directory.
# 3. Run the command: `uvicorn main:app --host 0.0.0.0 --port 8000 --reload`

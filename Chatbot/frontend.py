# frontend/streamlit_app.py

import streamlit as st
import requests
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Configuration ---
# URL of your FastAPI backend. Make sure this matches where your FastAPI app is running.
FASTAPI_URL = "http://localhost:8000/chat"
APP_TITLE = "LocalGenius Chat"
APP_DESCRIPTION = "Real-time AI conversation powered by local LLMs via Ollama and FastAPI."

# --- Streamlit Page Configuration ---
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🤖",
    layout="centered", # Can be "wide" for more space
    initial_sidebar_state="auto"
)

# --- Initialize Session State ---
# This is crucial for maintaining chat history across Streamlit reruns.
if "messages" not in st.session_state:
    st.session_state.messages = [] # Stores [{"role": "user/assistant", "content": "message"}]
if "session_id" not in st.session_state:
    st.session_state.session_id = None # Unique ID for the current chat session with FastAPI

# --- UI Elements ---
st.title(APP_TITLE)
st.markdown(APP_DESCRIPTION)

# Display existing chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# --- Chat Input ---
# This widget automatically handles user input and triggers a rerun when submitted.
if prompt := st.chat_input("Say something to LocalGenius..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    # Display the user message immediately
    with st.chat_message("user"):
        st.write(prompt)

    # Prepare data to send to FastAPI
    payload = {
        "message": prompt,
        "session_id": st.session_state.session_id, # Send current session_id or None for new
        "model": "llama3" # For Sprint 1, we hardcode the model. Will be configurable later.
    }
    logging.info(f"Sending payload to FastAPI: {payload}")

    try:
        # Make a POST request to the FastAPI backend
        response = requests.post(FASTAPI_URL, json=payload)
        response.raise_for_status() # Raise an HTTPError for bad responses (4xx or 5xx)

        # Parse the JSON response
        response_data = response.json()
        assistant_response = response_data.get("response", "Error: No response from LLM.")
        new_session_id = response_data.get("session_id")

        # Update session_id if it's new (first message)
        if new_session_id and st.session_state.session_id is None:
            st.session_state.session_id = new_session_id
            logging.info(f"New session_id received and set: {new_session_id}")

        # Add assistant message to chat history
        st.session_state.messages.append({"role": "assistant", "content": assistant_response})

        # Display the assistant message
        with st.chat_message("assistant"):
            st.write(assistant_response)

    except requests.exceptions.ConnectionError:
        error_message = "Could not connect to the FastAPI backend. Is it running?"
        st.error(error_message)
        logging.error(error_message)
    except requests.exceptions.HTTPError as e:
        error_message = f"HTTP Error from backend: {e.response.status_code} - {e.response.text}"
        st.error(error_message)
        logging.error(error_message)
    except json.JSONDecodeError:
        error_message = "Failed to decode JSON response from backend."
        st.error(error_message)
        logging.error(error_message)
    except Exception as e:
        error_message = f"An unexpected error occurred: {e}"
        st.error(error_message)
        logging.error(error_message)

# --- How to Run this Streamlit application ---
# 1. Save this code as `streamlit_app.py` inside your `frontend` directory.
# 2. Open your terminal, navigate to the `frontend` directory.
# 3. Run the command: `streamlit run frontend.py`

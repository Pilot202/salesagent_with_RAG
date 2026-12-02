"""Streamlit chat interface for the sales agent API."""
import os

import requests
import streamlit as st


st.set_page_config(page_title="Bola | GadgetHub")
st.title("Chat with Bola")
st.caption("GadgetHub Demo Store - Ask about products, prices, delivery, and store policies.")

with st.sidebar:
    api_url = st.text_input(
        "Agent API URL",
        value=os.environ.get("SALES_AGENT_API_URL", "http://localhost:8000"),
        help="The base URL of the FastAPI service.",
    ).rstrip("/")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("What would you like to know?")
if question:
    previous_messages = st.session_state.messages.copy()
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Bola is checking the shop information..."):
            try:
                response = requests.post(
                    f"{api_url}/chat",
                    json={"question": question, "history": previous_messages[-30:]},
                    timeout=(5, 180),
                )
                response.raise_for_status()
                body = response.json()
                if not isinstance(body, dict) or not isinstance(body.get("answer"), str):
                    raise ValueError("Expected an object with a string 'answer'.")
                answer = body["answer"]
            except ValueError as error:
                st.error(f"The agent API returned an invalid response: {error}")
            except requests.exceptions.RequestException as error:
                st.error(f"Could not reach the agent API: {error}")
            else:
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})

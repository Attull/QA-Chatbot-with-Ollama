import streamlit as st

from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import os
from dotenv import load_dotenv


# =========================================================
# Load Environment Variables
# =========================================================

load_dotenv()


# =========================================================
# LangSmith Tracking
# =========================================================

os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Q&A Chatbot with Ollama"


# =========================================================
# Page Configuration
# =========================================================

st.set_page_config(
    page_title="Q&A Chatbot",
    page_icon="🤖",
    layout="centered"
)


# =========================================================
# Prompt Template
# =========================================================

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. Please respond to the user's queries."
        ),
        (
            "user",
            "Question: {question}"
        )
    ]
)


# =========================================================
# Generate Response
# =========================================================

def generate_response(
    question,
    model_name,
    temperature,
    max_tokens
):

    # Create Ollama LLM
    llm = ChatOllama(
        model=model_name,
        temperature=temperature,
        num_predict=max_tokens
    )

    # Output Parser
    output_parser = StrOutputParser()

    # Create Chain
    chain = prompt | llm | output_parser

    # Invoke Chain
    answer = chain.invoke(
        {
            "question": question
        }
    )

    return answer


# =========================================================
# Sidebar Settings
# =========================================================

with st.sidebar:

    st.header("⚙️ Model Settings")

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.1,
        help="Controls the randomness of the model response."
    )

    max_tokens = st.slider(
        "Maximum Tokens",
        min_value=50,
        max_value=2048,
        value=512,
        step=50,
        help="Controls the maximum length of the response."
    )


# =========================================================
# Main UI
# =========================================================

st.title("🤖 Q&A Chatbot")

st.caption("Ask questions using a local Ollama model.")


# =========================================================
# Model Selection
# =========================================================

model_name = st.selectbox(
    "Select Model",
    [
        "llama3.2",
        "mistral",
        "gemma3"
    ],
    label_visibility="collapsed"
)


# =========================================================
# Chat Input
# =========================================================

question = st.chat_input(
    "Ask your question..."
)


# =========================================================
# Generate Answer
# =========================================================

if question:

    # Display User Question
    with st.chat_message("user"):
        st.write(question)

    # Generate AI Response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                answer = generate_response(
                    question=question,
                    model_name=model_name,
                    temperature=temperature,
                    max_tokens=max_tokens
                )

                st.write(answer)

            except Exception as e:

                st.error(
                    f"Error generating response: {str(e)}"
                )
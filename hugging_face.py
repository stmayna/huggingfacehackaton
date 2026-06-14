import os
from dotenv import load_dotenv
import gradio as gr
from huggingface_hub import InferenceClient

load_dotenv()
api_key = os.getenv("HF_API_TOKEN")

client = InferenceClient(api_key=api_key)

MODEL = "meta-llama/Llama-3.1-8B-Instruct"  # ← confirmed chat model

def chat_with_llm(prompt, history):
    messages = []
    for user_msg, assistant_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": assistant_msg})
    messages.append({"role": "user", "content": prompt})

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            max_tokens=1024,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"

demo = gr.ChatInterface(
    fn=chat_with_llm,
    title="HF LLM Chatbot",
    description=f"Powered by {MODEL}",
)
demo.launch()
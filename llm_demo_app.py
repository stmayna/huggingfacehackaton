import modal

app = modal.App("gradio-sentiment-app")

# Main image with all dependencies
web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "fastapi[standard]",
        "gradio",
        "transformers",
        "torch",
        "accelerate",
    )
)

with web_image.imports():
    import gradio as gr
    from fastapi import FastAPI
    from gradio.routes import mount_gradio_app
    from transformers import pipeline


# Separate class to load the model on GPU
@app.cls(
    image=web_image,
    gpu="T4",
)
class SentimentModel:

    @modal.enter()
    def load_model(self):
        self.pipe = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
        )

    @modal.method()
    def predict(self, text: str) -> dict:
        result = self.pipe(text)[0]
        return {"label": result["label"], "score": round(result["score"], 4)}


# Gradio UI wrapped in FastAPI, served by Modal
@app.function(
    image=web_image,
    max_containers=1,
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def ui():

    model = SentimentModel()

    def analyze(text: str) -> str:
        result = model.predict.remote(text)
        label = result["label"]
        score = result["score"]
        return f"{label} (confidence: {score:.1%})"

    demo = gr.Interface(
        fn=analyze,
        inputs=gr.Textbox(
            label="Enter text",
            placeholder="Type something...",
            lines=3,
        ),
        outputs=gr.Textbox(label="Sentiment Result"),
        title="Sentiment Analysis",
        description="DistilBERT from Hugging Face, running on Modal GPU.",
        examples=[
            ["I love this, it's absolutely amazing!"],
            ["This was a terrible and frustrating experience."],
            ["The weather is okay I guess."],
        ],
    )

    return mount_gradio_app(
        app=FastAPI(),
        blocks=demo,
        path="/",
    )
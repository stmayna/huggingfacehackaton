import modal

app = modal.App("gradio-app")

web_image = modal.Image.debian_slim(
    python_version="3.12"
).uv_pip_install(
    "fastapi[standard]",
    "gradio",
)

with web_image.imports():
    import gradio as gr
    import random
    from fastapi import FastAPI
    from gradio.routes import mount_gradio_app


@app.function(
    image=web_image,
    max_containers=1,
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def ui():

    def greet(name):
        return f"Hello {name}!"

    demo = gr.Interface(
        fn=greet,
        inputs="text",
        outputs="text",
    )

    return mount_gradio_app(
        app=FastAPI(),
        blocks=demo,
        path="/",
    )
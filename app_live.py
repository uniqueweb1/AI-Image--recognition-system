import gradio as gr
from material_clip import classify


def predict(img):
    if img is None:
        return {}
    return dict(classify(img)[:5])


with gr.Blocks(title="House Material Recognizer") as demo:
    gr.Markdown("## House Material Recognizer\nPoint the camera at one surface and hold steady.")
   cam = gr.Image(
    sources=["webcam"],
    type="pil",
    streaming=True,
    label="Camera",
    webcam_options=gr.WebcamOptions(
        constraints={"video": {"facingMode": {"ideal": "environment"}}}
    ),
)
    out = gr.Label(num_top_classes=3, label="Material")
    cam.stream(predict, cam, out, stream_every=1.5, time_limit=120)

# share=False: we use a Cloudflare tunnel for HTTPS instead of Gradio's share link
demo.launch(share=False)
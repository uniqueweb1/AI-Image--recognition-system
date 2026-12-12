import gradio as gr
from material_clip import classify

def predict(img):
    if img is None:
        return {}
    return dict(classify(img)[:5])

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(sources=["upload"], type="pil", label="Tap to take or choose a photo"),
    outputs=gr.Label(num_top_classes=3),
    title="House Material Recognizer",
)

demo.launch(server_name="0.0.0.0", share=False)
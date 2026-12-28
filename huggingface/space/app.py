import gradio as gr
from PIL import Image

from iris_vision import IrisScanner

scanner = IrisScanner(".")


def analyze(front: Image.Image | None, extra_front: Image.Image | None):
    if front is None:
        return None, {}, {}, {}
    extras = [extra_front] if extra_front is not None else []
    cropped = scanner.crop_card(front)
    res = scanner.scan(front, extra_fronts=extras)
    art_scores = {h["title"]: h["score"] for h in res.get("art_top5", [])}
    rar_scores = {h["rarity"]: h["probability"] for h in res.get("rarity_top5", [])}
    summary = {
        "cropped": res["cropped"],
        "number": res["number"],
        "number_score": res["number_score"],
        "rotated_180": res["rotated"],
        "edition": res["edition"],
    }
    return cropped or front, summary, art_scores, rar_scores


with gr.Blocks(title="Iris Yu-Gi-Oh! Card Vision") as demo:
    gr.Markdown("# Iris Yu-Gi-Oh! Card Vision\nDrop a card photo to detect corners, read the set number, match artwork, and classify rarity/edition — running 100% locally on CPU ONNX models (~24 MB total).")
    with gr.Row():
        front_in = gr.Image(type="pil", label="Front Photo (required)")
        extra_in = gr.Image(type="pil", label="Tilted Front Photo (optional, boosts foil accuracy)")
    run_btn = gr.Button("Analyze Card", variant="primary")
    with gr.Row():
        crop_out = gr.Image(type="pil", label="Straightened Card")
        summary_out = gr.JSON(label="Number & Edition")
    with gr.Row():
        art_out = gr.Label(label="Top Artwork Matches", num_top_classes=5)
        rar_out = gr.Label(label="Top Rarity Probabilities", num_top_classes=5)
    run_btn.click(analyze, [front_in, extra_in], [crop_out, summary_out, art_out, rar_out])

if __name__ == "__main__":
    demo.launch()

"""Gradio demo:  python app.py  then open http://127.0.0.1:7860"""
import hashlib

import config  # first: sets the model cache path and TLS fix
import gradio as gr
import models
import pipeline

OURS = "Ours (CLIP + geometry)"
BASELINE = "Baseline (CLIP only)"

_last = {"key": None, "analysis": None}  # lets the method toggle re-rank instantly


def _analyse_cached(image, task, override):
    key = (hashlib.sha1(image.tobytes()).hexdigest(), image.shape, task, override)
    if _last["key"] != key:
        analysis = pipeline.analyze(image, task, override)
        _last.update(key=key if analysis.ok else None, analysis=analysis)
    return _last["analysis"]


def run(image, task, override, method, alpha):
    if image is None:
        return None, None, None, None, "Upload an image first.", []
    if not (task or "").strip():
        return None, None, None, None, "Type a task, e.g. *pick up the screwdriver*.", []

    analysis = _analyse_cached(image, task.strip(), (override or "").strip())
    if not analysis.ok:
        views = pipeline.render(analysis)
        return views["box"], views["mask"], None, None, f"**Failed:** {analysis.error}", []

    used_alpha = config.BASELINE_ALPHA if method == BASELINE else alpha
    prediction = pipeline.predict(analysis, used_alpha)
    views = pipeline.render(analysis, prediction)

    lines = [f"**Action:** {analysis.task.action} | **Object:** {analysis.task.obj} | "
             f"**alpha:** {used_alpha:.2f}",
             f"**Grasp point (x, y):** {prediction.point} on the {analysis.image.shape[1]} x "
             f"{analysis.image.shape[0]} image | **Latency:** {prediction.latency_ms:.0f} ms"]
    lines += [f"Warning: {w}" for w in analysis.warnings]
    table = [[r["rank"], r["part"], r["source"], round(r["final"], 3),
              round(r["semantic"], 3), round(r["geometry"], 3)] for r in prediction.ranking[:8]]
    return (views["box"], views["mask"], views["heatmap"], views["grasp"],
            "\n\n".join(lines), table)


def build_ui():
    with gr.Blocks(title="Task-aware grasp affordance", analytics_enabled=False) as demo:
        gr.Markdown("## Task-aware affordance segmentation for robotic grasping")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="numpy", label="Input image")
            with gr.Column():
                task = gr.Textbox(label="Task", placeholder="pick up the screwdriver")
                override = gr.Textbox(label="Object name (optional, overrides the parser)")
                method = gr.Radio([OURS, BASELINE], value=OURS, label="Method")
                alpha = gr.Slider(0, 1, value=config.DEFAULT_ALPHA, step=0.05,
                                  label="alpha for ours (1 = CLIP only, 0 = geometry only)")
                button = gr.Button("Run", variant="primary")
                status = gr.Markdown()
        with gr.Row():
            box = gr.Image(label="Detection")
            mask = gr.Image(label="Object mask")
        with gr.Row():
            heatmap = gr.Image(label="Affordance heatmap")
            grasp = gr.Image(label="Grasp region and point")
        table = gr.Dataframe(headers=["rank", "part", "source", "final", "semantic", "geometry"],
                             label="Ranked parts")

        inputs = [image, task, override, method, alpha]
        outputs = [box, mask, heatmap, grasp, status, table]
        button.click(run, inputs, outputs)
        task.submit(run, inputs, outputs)
        method.input(run, inputs, outputs)
        alpha.release(run, inputs, outputs)
    return demo


if __name__ == "__main__":
    print("Loading models...")
    models.load_all()
    build_ui().queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", inbrowser=True)

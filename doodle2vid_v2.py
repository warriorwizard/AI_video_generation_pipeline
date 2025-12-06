#!/usr/bin/env python3
"""
doodle2vid.py - updated resilient version

Behavior:
- If SDXL Adapter pipeline is available (CUDA + diffusers + adapter), uses it to generate a detailed image.
- If adapter/pipeline is NOT available, falls back to a fast local colorized enhancement of the sketch
  and synthesizes a 3-4s MP4 by applying small affine + color jitter to create motion frames.
- Designed to run on Windows with Gradio 5.x (uses gr.Sketchpad).
- Requires ffmpeg on PATH for MP4 creation (imageio).
"""

import os
import random
import tempfile
from typing import Optional, Tuple

import gradio as gr
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
import torchvision.transforms.functional as TF
import imageio

# Optional imports for SDXL adapter pipeline
try:
    from diffusers import (
        AutoencoderKL,
        EulerAncestralDiscreteScheduler,
        StableDiffusionXLAdapterPipeline,
        T2IAdapter,
    )

    SD_AVAILABLE = True
except Exception:
    SD_AVAILABLE = False

# Optional: modelscope image->video (not used by default)
try:
    from modelscope.pipelines import pipeline as ms_pipeline
    from modelscope.outputs import OutputKeys

    MS_AVAILABLE = True
except Exception:
    MS_AVAILABLE = False

# ---- Config / styles ----
STYLE_PROMPTS = {
    "(No style)": ("{prompt}", ""),
    "Cinematic": (
        "cinematic still {prompt} . emotional, harmonious, vignette, highly detailed, high budget, bokeh, cinemascope, moody, epic, gorgeous, film grain, grainy",
        "anime, cartoon, graphic, text, painting, crayon, graphite, abstract, glitch, deformed, mutated, ugly, disfigured",
    ),
    "Photographic": (
        "cinematic photo {prompt} . 35mm photograph, film, bokeh, professional, 4k, highly detailed",
        "drawing, painting, crayon, sketch, graphite, impressionist, noisy, blurry, soft, deformed, ugly",
    ),
}
STYLE_NAMES = list(STYLE_PROMPTS.keys())
DEFAULT_STYLE = "(No style)"

# ---- Device and model loading ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

pipe = None
# If you have diffusers and adapter model installed and CUDA available, this will attempt to load them.
if SD_AVAILABLE and torch.cuda.is_available():
    SD_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
    ADAPTER_ID = "TencentARC/t2i-adapter-sketch-sdxl-1.0"
    VAE_ID = "madebyollin/sdxl-vae-fp16-fix"

    try:
        adapter = T2IAdapter.from_pretrained(ADAPTER_ID, torch_dtype=torch.float16, variant="fp16")
        scheduler = EulerAncestralDiscreteScheduler.from_pretrained(SD_MODEL_ID, subfolder="scheduler")
        vae = AutoencoderKL.from_pretrained(VAE_ID, torch_dtype=torch.float16)
        pipe = StableDiffusionXLAdapterPipeline.from_pretrained(
            SD_MODEL_ID,
            vae=vae,
            adapter=adapter,
            scheduler=scheduler,
            torch_dtype=torch.float16,
            variant="fp16",
        )
        pipe.to(device)
        print("SDXL adapter pipeline loaded.")
    except Exception as e:
        print("Warning: failed to initialize SDXL adapter pipeline:", e)
        pipe = None
else:
    pipe = None

# ModelScope video pipeline (optional)
video_pipe_ms = None
if MS_AVAILABLE:
    try:
        video_pipe_ms = ms_pipeline(task="image-to-video", model="damo/Image-to-Video", model_revision="v1.1.0")
    except Exception:
        video_pipe_ms = None


# ---- Helpers ----
def apply_style_prompts(style_name: str, positive: str, negative: str = "") -> Tuple[str, str]:
    p, n = STYLE_PROMPTS.get(style_name, STYLE_PROMPTS[DEFAULT_STYLE])
    return p.replace("{prompt}", positive), (n + (" " + negative if negative else "")).strip()


def randomize_seed(seed: int, randomize: bool) -> int:
    if randomize:
        return random.randint(0, 2**31 - 1)
    return int(seed)


def _fallback_colorize_sketch(sketch_image: Image.Image) -> Image.Image:
    """
    Quick local fallback: convert sketch to a pleasant colorized image.
    This is inexpensive and runs without any ML model.
    """
    # Ensure L mode (grayscale) for posterize/colorize
    img_l = sketch_image.convert("L").resize((1024, 1024), Image.LANCZOS)

    # Invert so black lines become foreground if user draws dark on light
    inverted = ImageOps.invert(img_l)

    # Apply posterize-like effect: multiply and contrast boost
    enhanced = ImageEnhance.Contrast(inverted).enhance(1.8)
    enhanced = ImageEnhance.Brightness(enhanced).enhance(1.05)

    # Colorize: map dark->deep blue, light->warm yellow (tweak to taste)
    colorized = ImageOps.colorize(enhanced, black="#0B3D91", white="#FFD27F")

    # Slightly boost saturation and sharpness
    colorized = ImageEnhance.Color(colorized).enhance(1.1)
    colorized = ImageEnhance.Sharpness(colorized).enhance(1.05)

    return colorized


def generate_image_from_sketch(
    sketch_image: Image.Image,
    prompt: str,
    negative_prompt: str,
    style_name: str,
    seed: int,
    num_steps: int = 25,
    guidance_scale: float = 5.0,
    adapter_conditioning_scale: float = 0.8,
    adapter_conditioning_factor: float = 0.8,
) -> Image.Image:
    """
    Primary generation function.
    - If SDXL adapter pipeline is available, use it.
    - Otherwise, return a fast colorized fallback image generated locally.
    """

    def to_pil(img):
        """Convert numpy array, dict(layers), or PIL to clean PIL.Image."""
        # Case 1: new Gradio format → numpy array (H,W,4)
        if isinstance(img, np.ndarray):
            return Image.fromarray(img.astype("uint8"))

        # Case 2: dict with 'layers'
        if isinstance(img, dict):
            if "layers" in img and isinstance(img["layers"], list) and len(img["layers"]) > 0:
                layer = img["layers"][0]
                if isinstance(layer, np.ndarray):
                    return Image.fromarray(layer.astype("uint8"))
                return layer
            raise ValueError("Sketchpad returned dict but has no usable layers")

        # Case 3: already a PIL Image
        if isinstance(img, Image.Image):
            return img

        raise ValueError("Unsupported sketch format: " + str(type(img)))
    
    sketch_image = to_pil(sketch_image)


    # If pipeline exists, use SDXL Adapter to generate a high-quality image
    if pipe is not None:
        # preprocess sketch: keep linework
        im = sketch_image.convert("RGB")
        im = TF.to_tensor(im) > 0.5
        im = TF.to_pil_image(im.to(torch.float32)).resize((1024, 1024))

        prompt_text, neg_text = apply_style_prompts(style_name, prompt, negative_prompt)

        gen = torch.Generator(device=device).manual_seed(int(seed))
        out = pipe(
            prompt=prompt_text,
            negative_prompt=neg_text,
            image=im,
            num_inference_steps=int(num_steps),
            generator=gen,
            guidance_scale=float(guidance_scale),
            adapter_conditioning_scale=float(adapter_conditioning_scale),
            adapter_conditioning_factor=float(adapter_conditioning_factor),
        )
        result_image = out.images[0]
        return result_image

    # Gradio Sketchpad returns a dict in new versions:
    # { "layers": [PIL.Image, ...], "mask": PIL.Image, ... }
    if isinstance(sketch_image, dict):
        if "layers" in sketch_image and isinstance(sketch_image["layers"], list) and len(sketch_image["layers"]) > 0:
            sketch_image = sketch_image["layers"][0]  # first layer is the actual drawing
        else:
            raise ValueError("Sketchpad returned no drawable layers.")

    return _fallback_colorize_sketch(sketch_image)



def synthesize_video_from_image(
    base_image: Image.Image,
    out_path: str,
    fps: int = 8,
    duration_seconds: float = 4.0,
    max_translation: float = 8,
    max_rotation: float = 2.0,
    color_jitter_strength: float = 0.06,
) -> str:
    """
    Create a short video by applying slight frame-to-frame affine transforms and color jitter to the base image.
    Saves to out_path and returns path.
    """
    total_frames = int(max(1, round(duration_seconds * fps)))
    w, h = base_image.size

    frames = []
    for i in range(total_frames):
        t = i / max(1, total_frames - 1)
        dx = (np.sin(2 * np.pi * t * 0.5) * max_translation) * (0.5 + 0.5 * random.random())
        dy = (np.cos(2 * np.pi * t * 0.37) * max_translation) * (0.5 + 0.5 * random.random())
        angle = (np.sin(2 * np.pi * t * 0.3) * max_rotation) * (0.5 + 0.5 * random.random())

        frame = base_image.rotate(angle, resample=Image.BICUBIC, expand=False)
        frame = frame.transform(
            (w, h),
            Image.AFFINE,
            (1, 0, dx, 0, 1, dy),
            resample=Image.BICUBIC,
            fillcolor=(0, 0, 0),
        )

        if color_jitter_strength > 0:
            br = 1.0 + color_jitter_strength * (np.sin(2 * np.pi * t * 1.1) * 0.5)
            ct = 1.0 + color_jitter_strength * (np.cos(2 * np.pi * t * 0.9) * 0.4)
            sf = 1.0 + color_jitter_strength * (0.2 * (random.random() - 0.5))
            frame = ImageEnhance.Brightness(frame).enhance(br)
            frame = ImageEnhance.Contrast(frame).enhance(ct)
            frame = ImageEnhance.Sharpness(frame).enhance(sf)

        frames.append(np.asarray(frame.convert("RGB")))

    # write mp4 with imageio (requires ffmpeg installed in environment)
    try:
        imageio.mimwrite(out_path, frames, fps=fps, macro_block_size=None, quality=8, format="ffmpeg", codec="libx264")
    except Exception:
        with imageio.get_writer(out_path, fps=fps, codec="libx264") as writer:
            for fr in frames:
                writer.append_data(fr)
    return out_path


# ---- Gradio app logic ----
def run_pipeline(
    sketch_image: Image.Image,
    prompt_text: str,
    negative_prompt_text: str,
    style_name: str,
    num_steps: int,
    guidance_scale: float,
    adapter_conditioning_scale: float,
    adapter_conditioning_factor: float,
    seed_value,
    randomize_seed_flag: bool,
    duration_seconds: float = 4.0,
    fps: int = 8,
) -> Tuple[Optional[Image.Image], Optional[str]]:
    """
    Top-level function called by UI. Returns (generated_image_pil, output_video_path)
    """
    # Validate sketch
    if sketch_image is None:
        raise gr.Error("Please draw something on the sketch canvas before running.")

    # Normalize numeric inputs
    try:
        num_steps = int(num_steps)
    except Exception:
        num_steps = 25
    try:
        guidance_scale = float(guidance_scale)
    except Exception:
        guidance_scale = 5.0
    try:
        adapter_conditioning_scale = float(adapter_conditioning_scale)
    except Exception:
        adapter_conditioning_scale = 0.8
    try:
        adapter_conditioning_factor = float(adapter_conditioning_factor)
    except Exception:
        adapter_conditioning_factor = 0.8

    # Seed handling
    seed_in = 0
    try:
        seed_in = int(seed_value)
    except Exception:
        seed_in = 0
    seed = randomize_seed(seed_in, bool(randomize_seed_flag))

    # 1) create a detailed image from the sketch (SDXL if available, otherwise fallback)
    generated = generate_image_from_sketch(
        sketch_image,
        prompt_text or "",
        negative_prompt_text or "",
        style_name,
        seed,
        num_steps=num_steps,
        guidance_scale=guidance_scale,
        adapter_conditioning_scale=adapter_conditioning_scale,
        adapter_conditioning_factor=adapter_conditioning_factor,
    )

    # 2) synthesize a short video from the generated image
    tmp_dir = tempfile.mkdtemp(prefix="doodle2vid_")
    out_video_path = os.path.join(tmp_dir, f"output_{seed}.mp4")
    out_video_path = synthesize_video_from_image(
        base_image=generated,
        out_path=out_video_path,
        fps=int(fps),
        duration_seconds=float(duration_seconds),
    )

    return generated, out_video_path


# ---- Gradio UI ----
description_md = """# doodle2vid
Draw a doodle on the canvas (left) and press **Run**. 
This demo uses an SDXL T2I Adapter (if available) to produce a single detailed image, then synthesizes a short 3-4s video by applying subtle motion.
If SDXL adapter is not present, a fast local colorized fallback of your sketch will be used.
"""

with gr.Blocks(css=None, title="doodle2vid") as demo:
    gr.Markdown(description_md)

    with gr.Row():
        with gr.Column(scale=1):
            # Minimal/compatible Sketchpad for Gradio 5.x
            sketch = gr.Sketchpad(width=1024, height=1024)

            prompt = gr.Textbox(label="Prompt", placeholder="Describe the scene...")
            style = gr.Dropdown(label="Style", choices=STYLE_NAMES, value=DEFAULT_STYLE)
            negative = gr.Textbox(label="Negative prompt", value="extra digit, cropped, worst quality, low quality, glitch")
            run_btn = gr.Button("Run")
            # advanced
            with gr.Accordion("Advanced", open=False):
                steps = gr.Slider(label="Steps", minimum=1, maximum=50, step=1, value=25)
                guidance = gr.Slider(label="Guidance scale", minimum=0.1, maximum=15.0, step=0.1, value=5.0)
                adapter_scale = gr.Slider(label="Adapter conditioning scale", minimum=0.0, maximum=2.0, step=0.05, value=0.8)
                adapter_factor = gr.Slider(label="Adapter conditioning factor", minimum=0.0, maximum=1.0, step=0.05, value=0.8)
                seed_slider = gr.Number(label="Seed (0 = randomize)", value=0)
                rnd_seed = gr.Checkbox(label="Randomize seed", value=True)
                duration = gr.Slider(label="Duration (seconds)", minimum=1, maximum=6, step=0.5, value=4.0)
                fps = gr.Slider(label="FPS", minimum=6, maximum=30, step=1, value=8)

        with gr.Column(scale=1):
            out_image = gr.Image(label="Generated Image", type="pil", interactive=False)
            out_video = gr.Video(label="Final Video")

    # Hook up button
    run_btn.click(
        fn=run_pipeline,
        inputs=[
            sketch,
            prompt,
            negative,
            style,
            steps,
            guidance,
            adapter_scale,
            adapter_factor,
            seed_slider,
            rnd_seed,
            duration,
            fps,
        ],
        outputs=[out_image, out_video],
    )

# Launch
if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", share=False)

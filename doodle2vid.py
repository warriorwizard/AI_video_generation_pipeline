#!/usr/bin/env python3
"""
doodle2vid.py - Fixed Version (Gradio 5.x compatible)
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
    "Anime": (
        "anime artwork {prompt} . anime style, key visual, vibrant, studio ghibli, highly detailed",
        "photo, deformed, black and white, realism, disfigured, low contrast",
    ),
    "3D Model": (
        "professional 3d model {prompt} . octane render, highly detailed, volumetric, dramatic lighting",
        "ugly, mercurial, chaotic, 2d, sketch, flat, low quality",
    )
}
STYLE_NAMES = list(STYLE_PROMPTS.keys())
DEFAULT_STYLE = "(No style)"

# ---- Device and model loading ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

pipe = None
if SD_AVAILABLE and torch.cuda.is_available():
    # Load models (SDXL + T2I Adapter)
    SD_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
    ADAPTER_ID = "TencentARC/t2i-adapter-sketch-sdxl-1.0"
    VAE_ID = "madebyollin/sdxl-vae-fp16-fix"

    try:
        print(f"Loading SDXL Adapter on {device}...")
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
        print("SDXL adapter pipeline loaded successfully.")
    except Exception as e:
        print("Warning: failed to initialize SDXL adapter pipeline:", e)
        pipe = None
else:
    pipe = None


# ---- Helpers ----
def apply_style_prompts(style_name: str, positive: str, negative: str = "") -> Tuple[str, str]:
    p, n = STYLE_PROMPTS.get(style_name, STYLE_PROMPTS[DEFAULT_STYLE])
    return p.replace("{prompt}", positive), (n + (" " + negative if negative else "")).strip()


def randomize_seed(seed: int, randomize: bool) -> int:
    if randomize:
        return random.randint(0, 2**31 - 1)
    return int(seed)


def ensure_rgb_white_bg(image: Image.Image) -> Image.Image:
    """
    Handles transparency.
    If image has alpha channel (RGBA), paste it onto a white background.
    """
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        image = image.convert("RGBA")
        background = Image.new("RGB", image.size, (255, 255, 255))
        # Paste the image using alpha channel as mask
        background.paste(image, mask=image.split()[3])
        return background
    else:
        return image.convert("RGB")


def _fallback_colorize_sketch(sketch_image: Image.Image) -> Image.Image:
    """
    Quick local fallback: convert sketch to a pleasant colorized image.
    """
    clean_rgb = ensure_rgb_white_bg(sketch_image)
    
    # Convert to grayscale
    img_l = clean_rgb.convert("L").resize((1024, 1024), Image.LANCZOS)

    # Invert: White background becomes black, black lines become white
    inverted = ImageOps.invert(img_l)

    # Contrast boost to make lines pop
    enhanced = ImageEnhance.Contrast(inverted).enhance(2.0)
    
    # Colorize: Black->Deep Blue, White->Warm Yellow
    colorized = ImageOps.colorize(enhanced, black="#0B3D91", white="#FFD27F")

    # Final polish
    colorized = ImageEnhance.Color(colorized).enhance(1.2)
    return colorized


def generate_image_from_sketch(
    sketch_data,
    prompt: str,
    negative_prompt: str,
    style_name: str,
    seed: int,
    num_steps: int = 25,
    guidance_scale: float = 5.0,
    adapter_conditioning_scale: float = 0.8,
    adapter_conditioning_factor: float = 0.8,
) -> Image.Image:

    def extract_pil(img_data):
        """Extract clean PIL image from Gradio's various output formats."""
        if isinstance(img_data, dict):
            # Try 'composite' first (merged layers)
            if "composite" in img_data and isinstance(img_data["composite"], Image.Image):
                return img_data["composite"]
            # Fallback to 'layers'
            if "layers" in img_data and isinstance(img_data["layers"], list) and len(img_data["layers"]) > 0:
                l0 = img_data["layers"][0]
                if isinstance(l0, np.ndarray):
                    return Image.fromarray(l0.astype("uint8"))
                return l0
            
        if isinstance(img_data, np.ndarray):
            return Image.fromarray(img_data.astype("uint8"))
            
        if isinstance(img_data, Image.Image):
            return img_data
            
        raise ValueError(f"Unsupported sketch format: {type(img_data)}")

    raw_pil = extract_pil(sketch_data)
    
    # FIX: Ensure image is RGB with white background before any processing
    sketch_image = ensure_rgb_white_bg(raw_pil)

    # If pipeline exists, use SDXL Adapter
    if pipe is not None:
        im_input = sketch_image.resize((1024, 1024), Image.LANCZOS)
        
        im_tensor = TF.to_tensor(im_input) 
        im_tensor = im_tensor > 0.5
        im_input_adapter = TF.to_pil_image(im_tensor.to(torch.float32))

        prompt_text, neg_text = apply_style_prompts(style_name, prompt, negative_prompt)

        gen = torch.Generator(device=device).manual_seed(int(seed))
        
        try:
            out = pipe(
                prompt=prompt_text,
                negative_prompt=neg_text,
                image=im_input_adapter,
                num_inference_steps=int(num_steps),
                generator=gen,
                guidance_scale=float(guidance_scale),
                adapter_conditioning_scale=float(adapter_conditioning_scale),
                adapter_conditioning_factor=float(adapter_conditioning_factor),
            )
            return out.images[0]
        except Exception as e:
            print(f"SDXL generation failed: {e}, falling back...")

    return _fallback_colorize_sketch(sketch_image)


def synthesize_video_from_image(
    base_image: Image.Image,
    out_path: str,
    fps: int = 8,
    duration_seconds: float = 4.0,
    max_translation: float = 10,
    max_rotation: float = 3.0,
    color_jitter_strength: float = 0.05,
) -> str:
    total_frames = int(max(1, round(duration_seconds * fps)))
    w, h = base_image.size
    
    base_image = base_image.convert("RGB")

    frames = []
    for i in range(total_frames):
        t = i / max(1, total_frames - 1)
        
        dx = (np.sin(2 * np.pi * t * 0.5) * max_translation)
        dy = (np.cos(2 * np.pi * t * 0.37) * max_translation)
        angle = (np.sin(2 * np.pi * t * 0.3) * max_rotation)

        frame = base_image.rotate(angle, resample=Image.BICUBIC, expand=False)
        
        frame = frame.transform(
            (w, h),
            Image.AFFINE,
            (1, 0, dx, 0, 1, dy),
            resample=Image.BICUBIC,
            fillcolor=(0, 0, 0) 
        )

        if color_jitter_strength > 0:
            br = 1.0 + color_jitter_strength * (np.sin(2 * np.pi * t * 1.5) * 0.3)
            frame = ImageEnhance.Brightness(frame).enhance(br)

        frames.append(np.asarray(frame))

    try:
        imageio.mimwrite(out_path, frames, fps=fps, codec="libx264", quality=8)
    except Exception:
        imageio.mimwrite(out_path, frames, fps=fps, format='FFMPEG', codec='libx264')
        
    return out_path


# ---- Gradio app logic ----
def run_pipeline(
    sketch_data,
    prompt_text: str,
    negative_prompt_text: str,
    style_name: str,
    num_steps: int,
    guidance_scale: float,
    adapter_scale: float,
    adapter_factor: float,
    seed_value,
    randomize_seed_flag: bool,
    duration_seconds: float,
    fps: int,
) -> Tuple[Optional[Image.Image], Optional[str]]:
    
    if sketch_data is None:
        raise gr.Error("Please draw something on the canvas first.")

    seed = randomize_seed(seed_value if seed_value is not None else 0, randomize_seed_flag)

    generated = generate_image_from_sketch(
        sketch_data,
        prompt_text or "",
        negative_prompt_text or "",
        style_name,
        seed,
        num_steps=num_steps,
        guidance_scale=guidance_scale,
        adapter_conditioning_scale=adapter_scale,
        adapter_conditioning_factor=adapter_factor,
    )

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
description_md = """
# Doodle to Video
1. **Draw** on the canvas.
2. Click **Run**.
"""

css = """
.gradio-container { max_width: 1200px !important; margin: auto; }
"""

with gr.Blocks(css=css, title="doodle2vid") as demo:
    gr.Markdown(description_md)

    with gr.Row():
        with gr.Column():
            # Fixed: Removed invalid 'canvas_bg' argument
            sketch = gr.Sketchpad(
                label="Draw Here", 
                type="pil", 
                image_mode="RGBA"
            )
            
            prompt = gr.Textbox(label="Prompt", placeholder="A cute robot in a forest...")
            
            with gr.Row():
                style = gr.Dropdown(label="Style", choices=STYLE_NAMES, value=DEFAULT_STYLE)
                run_btn = gr.Button("Run", variant="primary")
            
            with gr.Accordion("Advanced Settings", open=False):
                negative = gr.Textbox(label="Negative Prompt", value="low quality, bad anatomy")
                steps = gr.Slider(label="Steps", minimum=10, maximum=50, step=1, value=25)
                guidance = gr.Slider(label="Guidance", minimum=1.0, maximum=15.0, value=7.0)
                adapter_scale = gr.Slider(label="Adapter Strength", minimum=0.0, maximum=2.0, value=0.8)
                adapter_factor = gr.Slider(label="Adapter Factor", minimum=0.0, maximum=1.0, value=0.8)
                seed_num = gr.Number(label="Seed", value=0)
                rnd_seed = gr.Checkbox(label="Randomize Seed", value=True)
                duration = gr.Slider(label="Duration (s)", minimum=1, maximum=10, value=4.0)
                fps = gr.Slider(label="FPS", minimum=5, maximum=30, value=8)

        with gr.Column():
            out_image = gr.Image(label="Result Image", type="pil")
            out_video = gr.Video(label="Result Video", autoplay=True)

    run_btn.click(
        fn=run_pipeline,
        inputs=[
            sketch, prompt, negative, style, 
            steps, guidance, adapter_scale, adapter_factor, 
            seed_num, rnd_seed, duration, fps
        ],
        outputs=[out_image, out_video]
    )

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", inbrowser=True)
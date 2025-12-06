#!/usr/bin/env python3
"""
doodle2vid_final.py - Fixed Image Handling

Fixes:
- Handles Gradio "composite" output correctly (whether PIL or Numpy).
- Prevents "expected string or buffer" error.
- Includes SVD support.
"""

import os
import random
import tempfile
import gc
from typing import Optional

import gradio as gr
import numpy as np
import torch
import torchvision.transforms.functional as TF
import imageio
from PIL import Image, ImageOps, ImageEnhance

# ---- Library Imports ----
try:
    from diffusers import (
        AutoencoderKL,
        EulerAncestralDiscreteScheduler,
        StableDiffusionXLAdapterPipeline,
        T2IAdapter,
        StableVideoDiffusionPipeline,
    )
    SD_AVAILABLE = True
except ImportError:
    SD_AVAILABLE = False
    print("Warning: 'diffusers' not found. Running in fallback mode.")

# ---- Constants ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SD_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
ADAPTER_ID = "TencentARC/t2i-adapter-sketch-sdxl-1.0"
VAE_ID = "madebyollin/sdxl-vae-fp16-fix"
SVD_MODEL_ID = "stabilityai/stable-video-diffusion-img2vid-xt"

# Global cache
PIPELINE_CACHE = {"sdxl": None, "svd": None}

STYLE_PROMPTS = {
    "(No style)": ("{prompt}", ""),
    "Cinematic": ("cinematic still {prompt} . emotional, harmonious, vignette, 4k, epic, film grain", "cartoon, graphic, text, painting, crayon, graphite, abstract, glitch, deformed, ugly"),
    "3D Model": ("professional 3d model {prompt} . octane render, highly detailed, volumetric, dramatic lighting", "ugly, mercurial, chaotic, 2d, sketch, flat, low quality"),
    "Anime": ("anime artwork {prompt} . anime style, key visual, vibrant, studio ghibli, highly detailed", "photo, deformed, black and white, realism, disfigured, low contrast")
}
STYLE_NAMES = list(STYLE_PROMPTS.keys())

# ---- Memory Management ----
def flush():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def load_sdxl():
    if PIPELINE_CACHE["svd"] is not None:
        print("Offloading SVD to CPU...")
        PIPELINE_CACHE["svd"].to("cpu")
        flush()

    if PIPELINE_CACHE["sdxl"] is None:
        print(f"Loading SDXL from {SD_MODEL_ID}...")
        try:
            adapter = T2IAdapter.from_pretrained(ADAPTER_ID, torch_dtype=torch.float16, variant="fp16")
            scheduler = EulerAncestralDiscreteScheduler.from_pretrained(SD_MODEL_ID, subfolder="scheduler")
            vae = AutoencoderKL.from_pretrained(VAE_ID, torch_dtype=torch.float16)
            pipe = StableDiffusionXLAdapterPipeline.from_pretrained(
                SD_MODEL_ID, vae=vae, adapter=adapter, scheduler=scheduler,
                torch_dtype=torch.float16, variant="fp16"
            )
            PIPELINE_CACHE["sdxl"] = pipe
        except Exception as e:
            print(f"Failed to load SDXL: {e}")
            return None
            
    if PIPELINE_CACHE["sdxl"].device.type != "cuda":
        PIPELINE_CACHE["sdxl"].to(device)
    return PIPELINE_CACHE["sdxl"]

def load_svd():
    if PIPELINE_CACHE["sdxl"] is not None:
        print("Offloading SDXL to CPU...")
        PIPELINE_CACHE["sdxl"].to("cpu")
        flush()

    if PIPELINE_CACHE["svd"] is None:
        print(f"Loading SVD from {SVD_MODEL_ID}...")
        try:
            pipe = StableVideoDiffusionPipeline.from_pretrained(
                SVD_MODEL_ID, torch_dtype=torch.float16, variant="fp16"
            )
            PIPELINE_CACHE["svd"] = pipe
        except Exception as e:
            print(f"Failed to load SVD: {e}")
            return None

    if PIPELINE_CACHE["svd"].device.type != "cuda":
        PIPELINE_CACHE["svd"].to(device)
    return PIPELINE_CACHE["svd"]

# ---- Helpers ----
def ensure_rgb_white_bg(image: Image.Image) -> Image.Image:
    """Composites transparent images onto white background."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        image = image.convert("RGBA")
        bg = Image.new("RGB", image.size, (255, 255, 255))
        bg.paste(image, mask=image.split()[3])
        return bg
    return image.convert("RGB")

def _fallback_colorize(sketch_image: Image.Image) -> Image.Image:
    clean = ensure_rgb_white_bg(sketch_image).convert("L")
    inverted = ImageOps.invert(clean)
    enhanced = ImageEnhance.Contrast(inverted).enhance(2.0)
    colorized = ImageOps.colorize(enhanced, black="#0B3D91", white="#FFD27F")
    return ImageEnhance.Color(colorized).enhance(1.2)

# ---- Core Logic ----
def run_image_gen(sketch_data, prompt, negative, style, seed, steps, guidance, adapter_scale):
    # --- ROBUST IMAGE EXTRACTION ---
    raw_pil = None
    
    if isinstance(sketch_data, dict):
        # Gradio 5 usually returns dict with 'composite'
        raw_pil = sketch_data.get("composite")
        # Fallback to 'layers' if composite is None
        if raw_pil is None and "layers" in sketch_data:
            raw_pil = sketch_data["layers"][0]
    elif isinstance(sketch_data, Image.Image):
        raw_pil = sketch_data
    elif isinstance(sketch_data, np.ndarray):
        raw_pil = Image.fromarray(sketch_data)

    if raw_pil is None:
        raise ValueError("Could not extract image from input sketch.")

    # Ensure it's a PIL Image (if it was a numpy array inside the dict)
    if isinstance(raw_pil, np.ndarray):
        raw_pil = Image.fromarray(raw_pil)
        
    # -------------------------------
    
    clean_sketch = ensure_rgb_white_bg(raw_pil).resize((1024, 1024), Image.LANCZOS)

    if not SD_AVAILABLE or not torch.cuda.is_available():
        return _fallback_colorize(clean_sketch)

    pipe = load_sdxl()
    if pipe is None:
        return _fallback_colorize(clean_sketch)

    im_tensor = TF.to_tensor(clean_sketch) > 0.5
    adapter_image = TF.to_pil_image(im_tensor.to(torch.float32))

    p_text, n_text = STYLE_PROMPTS.get(style, STYLE_PROMPTS["(No style)"])
    p_text = p_text.replace("{prompt}", prompt)
    
    gen = torch.Generator(device=device).manual_seed(int(seed))
    
    print("Generating Image...")
    result = pipe(
        prompt=p_text, negative_prompt=n_text + " " + negative,
        image=adapter_image, num_inference_steps=steps,
        guidance_scale=guidance, adapter_conditioning_scale=adapter_scale,
        generator=gen
    ).images[0]
    
    return result

def run_video_gen(image: Image.Image, seed: int):
    if not SD_AVAILABLE or not torch.cuda.is_available(): return None
    svd = load_svd()
    if svd is None: return None

    w, h = image.size
    # Resize for SVD (1024x576 is standard for XT)
    target_size = (1024, 576) if w > h else (576, 1024)
    video_input = image.resize(target_size, Image.LANCZOS)

    gen = torch.Generator(device=device).manual_seed(int(seed))
    
    print("Generating Video...")
    frames = svd(
        video_input, decode_chunk_size=4, generator=gen, motion_bucket_id=127, noise_aug_strength=0.1
    ).frames[0]

    tmp_dir = tempfile.mkdtemp()
    out_path = os.path.join(tmp_dir, f"svd_{seed}.mp4")
    imageio.mimwrite(out_path, frames, fps=7, codec="libx264")
    return out_path

def simple_animate_fallback(base_image, seed):
    print("Using fallback animation...")
    frames = []
    base_image = base_image.convert("RGB")
    for i in range(24):
        angle = np.sin(i/5.0) * 2
        frames.append(np.asarray(base_image.rotate(angle)))
    
    tmp_dir = tempfile.mkdtemp()
    out_path = os.path.join(tmp_dir, f"simple_{seed}.mp4")
    imageio.mimwrite(out_path, frames, fps=8, codec="libx264")
    return out_path

def process(sketch, prompt, negative, style, steps, guidance, adapter_scale, seed_in, randomize, use_svd):
    if sketch is None: raise gr.Error("Draw something first!")
    seed = random.randint(0, 2**31-1) if randomize else int(seed_in)
    
    try:
        generated_img = run_image_gen(sketch, prompt, negative, style, seed, steps, guidance, adapter_scale)
    except Exception as e:
        print(f"Gen Error: {e}")
        raise gr.Error(f"Generation Failed: {e}")

    video_path = None
    if use_svd:
        try:
            video_path = run_video_gen(generated_img, seed)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                flush()
                gr.Warning("GPU OOM. Switched to fallback animation.")
            else:
                print(f"SVD Error: {e}")

    if video_path is None:
        video_path = simple_animate_fallback(generated_img, seed)
        
    return generated_img, video_path

# ---- UI ----
css = ".gradio-container { max_width: 1200px !important; margin: auto; }"
with gr.Blocks(css=css, title="Doodle2Video") as demo:
    gr.Markdown("# Doodle to Video")
    with gr.Row():
        with gr.Column():
            sketch_pad = gr.Sketchpad(label="Input", type="pil", image_mode="RGBA")
            prompt_box = gr.Textbox(label="Prompt", value="A fire crackling in a fireplace")
            style_drop = gr.Dropdown(STYLE_NAMES, value="(No style)", label="Style")
            btn = gr.Button("Generate", variant="primary")
            with gr.Accordion("Settings", open=False):
                use_svd_check = gr.Checkbox(label="Use AI Video (SVD)", value=True)
                neg_box = gr.Textbox(label="Negative", value="ugly, blurry")
                steps_slide = gr.Slider(10, 50, 25, label="Steps")
                guide_slide = gr.Slider(1, 15, 5.0, label="Guidance")
                adapt_slide = gr.Slider(0, 1.5, 0.8, label="Adapter Strength")
                seed_num = gr.Number(0, label="Seed")
                rand_check = gr.Checkbox(True, label="Randomize")
        with gr.Column():
            out_img = gr.Image(label="Image", type="pil")
            out_vid = gr.Video(label="Video", autoplay=True)

    btn.click(process, inputs=[sketch_pad, prompt_box, neg_box, style_drop, steps_slide, guide_slide, adapt_slide, seed_num, rand_check, use_svd_check], outputs=[out_img, out_vid])

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", inbrowser=True)
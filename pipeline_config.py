import os
import torch

# ---- Hardware ----
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# GTX 1650 has 4GB VRAM. We need to be careful.
# "low_vram" mode will offload models to CPU when not in use.
LOW_VRAM_MODE = True 

# ---- Paths ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
TEMP_DIR = os.path.join(BASE_DIR, "temp")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

# ---- Models ----
# Stable Diffusion 1.5 is lightweight and reliable
SD_MODEL_ID = "runwayml/stable-diffusion-v1-5"
# LCM LoRA for fast generation (4-8 steps)
LCM_LORA_ID = "latent-consistency/lcm-lora-sdv1-5"

# AnimateDiff for video
# We use the motion adapter for SD1.5
ANIMATE_DIFF_ID = "guoyww/animatediff-motion-adapter-v1-5-2"

# ---- Generation Settings ----
# Image Generation
IMG_WIDTH = 512
IMG_HEIGHT = 512 # Keep it 512x512 for SD1.5 and AnimateDiff compatibility
IMG_INFERENCE_STEPS = 6 # LCM allows very low steps
IMG_GUIDANCE_SCALE = 1.5 # LCM needs low guidance (1.0 - 2.0)

# Video Generation
VIDEO_FRAMES = 16 # 16 frames is standard for AnimateDiff
VIDEO_FPS = 8
VIDEO_INFERENCE_STEPS = 6 # LCM works for video too
VIDEO_GUIDANCE_SCALE = 1.5

# Audio
TTS_VOICE = "en-US-ChristopherNeural" # A good male voice. Can be changed.

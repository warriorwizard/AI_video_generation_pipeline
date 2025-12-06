import torch
from diffusers import MotionAdapter, AnimateDiffPipeline, DDIMScheduler, AutoencoderKL
try:
    from diffusers import LCMScheduler
    HAS_LCM = True
except ImportError:
    HAS_LCM = False
    print("Warning: LCMScheduler not available for video generation")
    
from diffusers.utils import export_to_video
from pipeline_config import (
    SD_MODEL_ID, ANIMATE_DIFF_ID, LCM_LORA_ID, DEVICE,
    IMG_WIDTH, IMG_HEIGHT, VIDEO_FRAMES, VIDEO_INFERENCE_STEPS, VIDEO_GUIDANCE_SCALE
)
import os

class VideoGenerator:
    def __init__(self):
        self.pipe = None
        
    def load_model(self):
        if self.pipe is None:
            print(f"Loading AnimateDiff from {ANIMATE_DIFF_ID}...")
            # Use float32 for everything
            adapter = MotionAdapter.from_pretrained(ANIMATE_DIFF_ID, torch_dtype=torch.float32)
            
            print(f"Loading SD1.5 Video Pipeline...")
            self.pipe = AnimateDiffPipeline.from_pretrained(
                SD_MODEL_ID,
                motion_adapter=adapter,
                torch_dtype=torch.float32
            )
            
            if HAS_LCM:
                print("Loading LCM LoRA for fast video generation...")
                self.pipe.load_lora_weights(LCM_LORA_ID, adapter_name="lcm")
                self.pipe.scheduler = LCMScheduler.from_config(self.pipe.scheduler.config)
            else:
                print("Using DDIM scheduler for video (LCM not available)...")
                self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
            
            
            self.pipe.to(DEVICE)
            if DEVICE == "cuda":
                self.pipe.enable_model_cpu_offload()
                self.pipe.enable_vae_slicing()

    def generate(self, prompt: str, output_path: str):
        self.load_model()
        
        full_prompt = f"{prompt}, cinematic, high quality, 4k, moving camera"
        negative_prompt = "blurry, low quality, text, watermark, ugly, static"
        
        print(f"Generating video for: {prompt}")
        output = self.pipe(
            prompt=full_prompt,
            negative_prompt=negative_prompt,
            num_frames=VIDEO_FRAMES,
            width=IMG_WIDTH,
            height=IMG_HEIGHT,
            num_inference_steps=VIDEO_INFERENCE_STEPS,
            guidance_scale=VIDEO_GUIDANCE_SCALE,
        )
        
        frames = output.frames[0]
        export_to_video(frames, output_path, fps=8)
        print(f"Saved video to {output_path}")
        return output_path

if __name__ == "__main__":
    # Test
    gen = VideoGenerator()
    gen.generate("A futuristic city with flying cars", "test_video.mp4")

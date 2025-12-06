import torch
from diffusers import StableDiffusionPipeline, AutoencoderKL
try:
    from diffusers import LCMScheduler
    HAS_LCM = True
except ImportError:
    from diffusers import DDIMScheduler
    HAS_LCM = False
    print("Warning: LCMScheduler not available, using DDIMScheduler instead")
    
from pipeline_config import (
    SD_MODEL_ID, LCM_LORA_ID, DEVICE, 
    IMG_WIDTH, IMG_HEIGHT, IMG_INFERENCE_STEPS, IMG_GUIDANCE_SCALE
)
import os

class ImageGenerator:
    def __init__(self):
        self.pipe = None
        
    def load_model(self):
        if self.pipe is None:
            print(f"Loading SD1.5 from {SD_MODEL_ID}...")
            # Use float32 for everything to avoid black images and dtype errors
            # With cpu_offload, this should fit in 4GB VRAM
            self.pipe = StableDiffusionPipeline.from_pretrained(
                SD_MODEL_ID,
                torch_dtype=torch.float32,
                safety_checker=None 
            )
            
            if HAS_LCM:
                print("Loading LCM LoRA for fast generation...")
                self.pipe.load_lora_weights(LCM_LORA_ID)
                self.pipe.scheduler = LCMScheduler.from_config(self.pipe.scheduler.config)
            else:
                print("Using DDIM scheduler (LCM not available)...")
                self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
            
            
            self.pipe.to(DEVICE)
            # Enable memory optimizations
            if DEVICE == "cuda":
                self.pipe.enable_model_cpu_offload() # Great for 4GB VRAM
                self.pipe.enable_vae_slicing()
                
    def generate(self, prompt: str, output_path: str):
        self.load_model()
        
        full_prompt = f"{prompt}, cinematic, high quality, 4k"
        negative_prompt = "blurry, low quality, text, watermark, ugly"
        
        print(f"Generating image for: {prompt}")
        image = self.pipe(
            prompt=full_prompt,
            negative_prompt=negative_prompt,
            width=IMG_WIDTH,
            height=IMG_HEIGHT,
            num_inference_steps=IMG_INFERENCE_STEPS,
            guidance_scale=IMG_GUIDANCE_SCALE,
        ).images[0]
        
        image.save(output_path)
        print(f"Saved to {output_path}")
        return output_path

if __name__ == "__main__":
    # Test
    gen = ImageGenerator()
    gen.generate("A futuristic city with flying cars", "test_city.png")

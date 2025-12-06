import os
import json
import time
import shutil
from moviepy.editor import VideoFileClip, AudioFileClip, concatenate_videoclips
from script_processor import chunk_script
from image_gen import ImageGenerator
from video_gen import VideoGenerator
from audio_gen import AudioGenerator
from pipeline_config import OUTPUT_DIR, TEMP_DIR

def clean_temp():
    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)
    os.makedirs(TEMP_DIR)

def main(input_script_path: str):
    print("--- Starting Video Generation Pipeline ---")
    start_time = time.time()
    
    # 1. Read Script
    with open(input_script_path, "r", encoding="utf-8") as f:
        script_text = f.read()
        
    # 2. Chunk Script
    print("\n[Step 1] Processing Script...")
    scenes = chunk_script(script_text)
    print(f"Found {len(scenes)} scenes.")
    
    # Initialize Generators
    # We initialize them here to load models once (if possible)
    # Note: Our classes load models on first generate call.
    # To save VRAM, we might need to be careful about keeping both loaded.
    # But SD1.5 + AnimateDiff might share components if we refactored, 
    # but here they are separate. 
    # Strategy: Run all Image Gen first, then unload/flush, then Video Gen.
    
    # 3. Generate Audio (CPU)
    print("\n[Step 2] Generating Audio...")
    audio_gen = AudioGenerator()
    for scene in scenes:
        audio_path = os.path.join(TEMP_DIR, f"scene_{scene['id']}.mp3")
        audio_gen.generate(scene['text'], audio_path)
        scene['audio_path'] = audio_path
        
    # 4. Generate Images (GPU)
    print("\n[Step 3] Generating Images...")
    img_gen = ImageGenerator()
    for scene in scenes:
        img_path = os.path.join(TEMP_DIR, f"scene_{scene['id']}.png")
        # Enhance prompt slightly
        img_gen.generate(scene['prompt'], img_path)
        scene['image_path'] = img_path
        
    # Free up VRAM from Image Gen if possible (Python GC is tricky, but let's try)
    del img_gen
    import torch
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    
    # 5. Generate Videos (GPU)
    print("\n[Step 4] Generating Videos...")
    vid_gen = VideoGenerator()
    for scene in scenes:
        vid_path = os.path.join(TEMP_DIR, f"scene_{scene['id']}.mp4")
        vid_gen.generate(scene['prompt'], vid_path)
        scene['video_path'] = vid_path
        
    # Free up VRAM
    del vid_gen
    gc.collect()
    torch.cuda.empty_cache()
    
    # 6. Assembly
    print("\n[Step 5] Assembling Final Video...")
    clips = []
    for scene in scenes:
        # Load video
        video_clip = VideoFileClip(scene['video_path'])
        # Load audio
        audio_clip = AudioFileClip(scene['audio_path'])
        
        # Loop video if audio is longer, or cut video if audio is shorter?
        # Usually audio drives the length.
        # AnimateDiff videos are usually short (2-3 secs).
        # If audio is longer, we loop the video.
        if audio_clip.duration > video_clip.duration:
            video_clip = video_clip.loop(duration=audio_clip.duration)
        else:
            # If video is longer, just cut it? Or keep it?
            # Let's match audio duration exactly for tight sync.
            video_clip = video_clip.subclip(0, audio_clip.duration)
            
        video_clip = video_clip.set_audio(audio_clip)
        clips.append(video_clip)
        
    final_video = concatenate_videoclips(clips)
    output_filename = os.path.join(OUTPUT_DIR, f"final_video_{int(time.time())}.mp4")
    final_video.write_videofile(output_filename, codec="libx264", audio_codec="aac", fps=24)
    
    end_time = time.time()
    print(f"\n--- Done! Video saved to {output_filename} ---")
    print(f"Total time: {end_time - start_time:.2f} seconds")

if __name__ == "__main__":
    # Create a dummy input file if not exists
    input_file = "input_script.txt"
    if not os.path.exists(input_file):
        with open(input_file, "w") as f:
            f.write("The ancient forest was silent. Suddenly, a bright light appeared. A traveler stepped out from the portal.")
            
    clean_temp()
    main(input_file)

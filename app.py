import gradio as gr
import os
import time
import shutil
import torch
import gc
from moviepy.editor import VideoFileClip, AudioFileClip, concatenate_videoclips
from script_processor import chunk_script
from image_gen import ImageGenerator
from video_gen import VideoGenerator
from audio_gen import AudioGenerator
from pipeline_config import OUTPUT_DIR, TEMP_DIR

# Global State
SCENES = []

def cleanup_vram():
    gc.collect()
    torch.cuda.empty_cache()

def process_script_handler(script_text, global_context):
    global SCENES
    # Don't wipe temp dir immediately if we want to keep history, 
    # but for a new script it makes sense.
    if os.path.exists(TEMP_DIR):
        try:
            shutil.rmtree(TEMP_DIR)
        except:
            pass # Sometimes files are locked
    os.makedirs(TEMP_DIR, exist_ok=True)
    
    SCENES = chunk_script(script_text)
    
    # Apply global context to all prompts
    if global_context and global_context.strip():
        for scene in SCENES:
            scene['prompt'] = f"{global_context.strip()}, {scene['prompt']}"
    
    # Return choices for dropdown
    choices = [f"Scene {s['id']}: {s['text'][:30]}..." for s in SCENES]
    return gr.update(choices=choices, value=choices[0] if choices else None), f"Processed {len(SCENES)} scenes."

def load_scene_handler(selected_scene_str):
    if not selected_scene_str:
        return "", "", None, None, None
    
    try:
        scene_id = int(selected_scene_str.split(":")[0].replace("Scene ", ""))
        scene = SCENES[scene_id]
        
        # Check for existing assets
        img_path = os.path.join(TEMP_DIR, f"scene_{scene_id}.png")
        audio_path = os.path.join(TEMP_DIR, f"scene_{scene_id}.mp3")
        video_path = os.path.join(TEMP_DIR, f"scene_{scene_id}.mp4")
        
        img = img_path if os.path.exists(img_path) else None
        audio = audio_path if os.path.exists(audio_path) else None
        video = video_path if os.path.exists(video_path) else None
        
        return scene['text'], scene['prompt'], img, audio, video
    except Exception as e:
        print(f"Error loading scene: {e}")
        return "", "", None, None, None

def generate_image_handler(selected_scene_str, prompt):
    if not selected_scene_str:
        return None
    scene_id = int(selected_scene_str.split(":")[0].replace("Scene ", ""))
    
    cleanup_vram()
    try:
        gen = ImageGenerator()
        output_path = os.path.join(TEMP_DIR, f"scene_{scene_id}.png")
        gen.generate(prompt, output_path)
        del gen
    except Exception as e:
        print(f"Error generating image: {e}")
        return None
    finally:
        cleanup_vram()
    
    return output_path

def generate_video_handler(selected_scene_str, prompt):
    if not selected_scene_str:
        return None
    scene_id = int(selected_scene_str.split(":")[0].replace("Scene ", ""))
    
    cleanup_vram()
    try:
        gen = VideoGenerator()
        output_path = os.path.join(TEMP_DIR, f"scene_{scene_id}.mp4")
        gen.generate(prompt, output_path)
        del gen
    except Exception as e:
        print(f"Error generating video: {e}")
        return None
    finally:
        cleanup_vram()
    
    return output_path

async def generate_audio_handler(selected_scene_str, text):
    if not selected_scene_str:
        return None
    scene_id = int(selected_scene_str.split(":")[0].replace("Scene ", ""))
    
    try:
        gen = AudioGenerator()
        output_path = os.path.join(TEMP_DIR, f"scene_{scene_id}.mp3")
        await gen.generate_async(text, output_path)
    except Exception as e:
        print(f"Error generating audio: {e}")
        return None
    
    return output_path

def merge_video_handler():
    try:
        clips = []
        for scene in SCENES:
            scene_id = scene['id']
            video_path = os.path.join(TEMP_DIR, f"scene_{scene_id}.mp4")
            audio_path = os.path.join(TEMP_DIR, f"scene_{scene_id}.mp3")
            
            if not os.path.exists(video_path) or not os.path.exists(audio_path):
                return None, f"Missing assets for Scene {scene_id}. Please generate all assets first."
            
            video_clip = VideoFileClip(video_path)
            audio_clip = AudioFileClip(audio_path)
            
            if audio_clip.duration > video_clip.duration:
                video_clip = video_clip.loop(duration=audio_clip.duration)
            else:
                video_clip = video_clip.subclip(0, audio_clip.duration)
                
            video_clip = video_clip.set_audio(audio_clip)
            clips.append(video_clip)
            
        final_video = concatenate_videoclips(clips)
        output_filename = os.path.join(OUTPUT_DIR, f"final_video_{int(time.time())}.mp4")
        final_video.write_videofile(output_filename, codec="libx264", audio_codec="aac", fps=24)
        
        return output_filename, f"Video saved to {output_filename}"
    except Exception as e:
        return None, f"Error merging video: {e}"

async def generate_all_handler(selected_scene_str, text, prompt):
    if not selected_scene_str:
        return None, None, None
    
    # 1. Audio
    audio_path = await generate_audio_handler(selected_scene_str, text)
    
    # 2. Image
    img_path = generate_image_handler(selected_scene_str, prompt)
    
    # 3. Video
    video_path = generate_video_handler(selected_scene_str, prompt)
    
    return audio_path, img_path, video_path

async def batch_generate_all_handler():
    if not SCENES:
        yield "Please analyze the script first."
        return

    total = len(SCENES)
    for i, scene in enumerate(SCENES):
        scene_id = scene['id']
        yield f"Processing Scene {scene_id} ({i+1}/{total})..."
        
        # Audio
        try:
            gen = AudioGenerator()
            await gen.generate_async(scene['text'], os.path.join(TEMP_DIR, f"scene_{scene_id}.mp3"))
        except Exception as e:
            print(f"Error audio scene {scene_id}: {e}")
            
        # Image
        cleanup_vram()
        try:
            gen = ImageGenerator()
            gen.generate(scene['prompt'], os.path.join(TEMP_DIR, f"scene_{scene_id}.png"))
            del gen
        except Exception as e:
            print(f"Error image scene {scene_id}: {e}")
        finally:
            cleanup_vram()
            
        # Video
        cleanup_vram()
        try:
            gen = VideoGenerator()
            gen.generate(scene['prompt'], os.path.join(TEMP_DIR, f"scene_{scene_id}.mp4"))
            del gen
        except Exception as e:
            print(f"Error video scene {scene_id}: {e}")
        finally:
            cleanup_vram()
            
    yield "All scenes generated! Ready to merge."

# ---- UI Layout ----
with gr.Blocks(title="AI Video Generator") as app:
    gr.Markdown("# 🎬 AI Video Generator Pipeline")
    
    with gr.Row():
        with gr.Column(scale=1):
            script_input = gr.TextArea(
                label="Input Script", 
                placeholder="Enter your story here...", 
                lines=10,
                value="The ancient forest was silent. Suddenly, a bright light appeared. A traveler stepped out from the portal. He looked around in amazement."
            )
            context_input = gr.TextArea(
                label="Global Context (Style/Environment)", 
                placeholder="e.g. Cyberpunk city, dark atmosphere, main character is a robot", 
                lines=3,
                value="Cinematic lighting, mystical atmosphere, 8k resolution, fantasy style, highly detailed"
            )
            process_btn = gr.Button("1. Analyze Script", variant="primary")
            batch_btn = gr.Button("⚡ Generate Everything (All Scenes)", variant="secondary")
            scene_dropdown = gr.Dropdown(label="Select Scene", interactive=True)
            status_msg = gr.Textbox(label="Status", interactive=False)
            
        with gr.Column(scale=2):
            gr.Markdown("### Scene Editor")
            with gr.Row():
                text_input = gr.Textbox(label="Scene Text (for Audio)", lines=2)
                prompt_input = gr.Textbox(label="Visual Prompt (for Image/Video)", lines=2)
            
            with gr.Row():
                gen_all_btn = gr.Button("✨ Generate All Assets (Audio, Image, Video)", variant="secondary")

            with gr.Row():
                with gr.Column():
                    audio_out = gr.Audio(label="Generated Audio")
                    gen_audio_btn = gr.Button("Generate Audio")
                
                with gr.Column():
                    image_out = gr.Image(label="Generated Image", type="filepath")
                    gen_image_btn = gr.Button("Generate Image")
                    
                with gr.Column():
                    video_out = gr.Video(label="Generated Video")
                    gen_video_btn = gr.Button("Generate Video")
    
    gr.Markdown("---")
    with gr.Row():
        merge_btn = gr.Button("2. Merge All Scenes", variant="primary")
        final_video_out = gr.Video(label="Final Movie")
    
    # Event Wiring
    process_btn.click(
        process_script_handler,
        inputs=[script_input, context_input],
        outputs=[scene_dropdown, status_msg]
    )
    
    batch_btn.click(
        batch_generate_all_handler,
        inputs=[],
        outputs=[status_msg]
    )
    
    scene_dropdown.change(
        load_scene_handler,
        inputs=[scene_dropdown],
        outputs=[text_input, prompt_input, image_out, audio_out, video_out]
    )
    
    gen_all_btn.click(
        generate_all_handler,
        inputs=[scene_dropdown, text_input, prompt_input],
        outputs=[audio_out, image_out, video_out]
    )
    
    gen_audio_btn.click(
        generate_audio_handler,
        inputs=[scene_dropdown, text_input],
        outputs=[audio_out]
    )
    
    gen_image_btn.click(
        generate_image_handler,
        inputs=[scene_dropdown, prompt_input],
        outputs=[image_out]
    )
    
    gen_video_btn.click(
        generate_video_handler,
        inputs=[scene_dropdown, prompt_input],
        outputs=[video_out]
    )
    
    merge_btn.click(
        merge_video_handler,
        inputs=[],
        outputs=[final_video_out, status_msg]
    )

if __name__ == "__main__":
    app.queue().launch()

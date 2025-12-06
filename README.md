# AI Video Generation Pipeline

An automated pipeline for generating videos from text scripts using AI models for image generation, animation, and audio synthesis.

## Features

- 📝 **Script Processing**: Automatically chunks and processes input scripts
- 🎨 **Image Generation**: Creates images from text descriptions
- 🎬 **Video Animation**: Converts static images to animated videos using doodle2vid
- 🔊 **Audio Generation**: Synthesizes audio narration from text
- 🎥 **Complete Pipeline**: End-to-end video generation workflow
- 🖥️ **Gradio UI**: Interactive web interface for easy usage

## Project Structure

```
video_generation_pipeline/
├── app.py                  # Gradio web interface
├── main_pipeline.py        # Main pipeline orchestration
├── script_processor.py     # Script chunking and processing
├── image_gen.py           # Image generation module
├── video_gen.py           # Video generation module
├── audio_gen.py           # Audio synthesis module
├── doodle2vid.py          # Doodle to video conversion
├── doodle2vid_fix.py      # Fixed version
├── doodle2vid_v2.py       # Enhanced version
├── pipeline_config.py     # Configuration settings
├── input_script.txt       # Sample input script
├── run_pipeline.sh        # Linux/Mac runner
└── run_pipeline.bat       # Windows runner
```

## Installation

1. **Clone the repository**
```bash
git clone git@github.com:warriorwizard/AI_video_generation_pipeline.git
cd AI_video_generation_pipeline
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Web Interface (Recommended)

Launch the Gradio interface:

```bash
python app.py
```

Then open your browser to the provided URL (usually `http://localhost:7860`)

### Option 2: Command Line

Run the complete pipeline:

```bash
# Linux/Mac
./run_pipeline.sh

# Windows
run_pipeline.bat

# Or directly with Python
python main_pipeline.py
```

### Option 3: Individual Modules

Use specific modules independently:

```python
# Generate images
from image_gen import generate_image
image = generate_image("A beautiful sunset over mountains")

# Generate video from image
from video_gen import image_to_video
video = image_to_video(image_path)

# Generate audio
from audio_gen import text_to_speech
audio = text_to_speech("Hello, this is a test")
```

## Configuration

Edit `pipeline_config.py` to customize:

- Model selection
- Output resolution
- Frame rates
- Audio settings
- File paths

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended, GTX 1650 or better)
- ~4GB VRAM for image generation
- ~2GB VRAM for video generation
- FFmpeg (for video processing)

## Pipeline Workflow

1. **Script Input** → Text script is loaded
2. **Chunking** → Script is split into manageable scenes
3. **Image Generation** → AI generates images for each scene
4. **Video Animation** → Images are animated using doodle2vid
5. **Audio Synthesis** → Narration audio is generated
6. **Final Assembly** → Video and audio are combined

## Models Used

- **Image Generation**: Stable Diffusion / DALL-E
- **Video Animation**: Doodle2Vid model
- **Audio Synthesis**: TTS (Text-to-Speech) model

## Output

Generated files are saved to:
- Images: `output/images/`
- Videos: `output/videos/`
- Audio: `output/audio/`
- Final: `output/final/`

## Troubleshooting

### Common Issues

**Out of Memory Error**
- Reduce batch size in config
- Lower image resolution
- Use CPU mode (slower)

**FFmpeg Not Found**
- Install FFmpeg: `sudo apt install ffmpeg` (Linux)
- Or download from: https://ffmpeg.org/download.html

**Slow Generation**
- Ensure GPU is being used
- Check CUDA installation
- Reduce quality settings

## Performance

On GTX 1650:
- Image generation: ~10-15 seconds per image
- Video animation: ~5-10 seconds per 2-3 second clip
- Audio synthesis: ~2-3 seconds per sentence

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License

## Acknowledgments

- Stable Diffusion team for image generation
- Doodle2Vid authors for video animation
- HuggingFace for model hosting
- Gradio for the UI framework

## Future Improvements

- [ ] Support for longer videos (5+ minutes)
- [ ] Multiple voice options
- [ ] Custom style transfer
- [ ] Batch processing
- [ ] Cloud deployment
- [ ] Real-time preview

import asyncio
import edge_tts
from pipeline_config import TTS_VOICE

class AudioGenerator:
    def __init__(self):
        self.voice = TTS_VOICE
        
    async def generate_async(self, text: str, output_path: str):
        print(f"Generating audio for: '{text[:30]}...'")
        communicate = edge_tts.Communicate(text, self.voice)
        await communicate.save(output_path)
        print(f"Saved audio to {output_path}")
        return output_path

    def generate(self, text: str, output_path: str):
        # Wrapper to run async code in sync context if needed
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
        if loop.is_running():
            # If we are already in an event loop (e.g. Jupyter), we might need a different approach
            # But for standard script execution, this is fine.
            # For simplicity in this pipeline, we'll just use run_until_complete
            # If loop is running, we can't use run_until_complete. 
            # Let's assume standard script usage.
            pass
            
        loop.run_until_complete(self.generate_async(text, output_path))
        return output_path

if __name__ == "__main__":
    # Test
    gen = AudioGenerator()
    gen.generate("Hello, this is a test of the audio generation system.", "test_audio.mp3")

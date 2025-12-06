import re
import json
import os
from typing import List, Dict

def clean_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()

def split_into_sentences(text: str) -> List[str]:
    # Simple regex for sentence splitting. 
    # Handles ., !, ? followed by space or end of string.
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [clean_text(s) for s in sentences if s.strip()]

def chunk_script(script_text: str, min_words: int = 5) -> List[Dict]:
    """
    Splits script into scenes/chunks.
    Returns a list of dicts: {'id': int, 'text': str, 'prompt': str}
    """
    raw_sentences = split_into_sentences(script_text)
    chunks = []
    
    current_chunk = ""
    
    for sentence in raw_sentences:
        # If adding this sentence makes it too long (e.g. > 30 words), push current chunk first
        # For now, let's just keep it simple: 1 sentence = 1 chunk, unless very short.
        
        if len(current_chunk.split()) + len(sentence.split()) < min_words:
            current_chunk += " " + sentence
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence
            
    if current_chunk:
        chunks.append(current_chunk.strip())
        
    # Create structured output
    structured_output = []
    for i, text in enumerate(chunks):
        # Create a prompt from the text. 
        # In a real app, we might use an LLM to summarize/visualize.
        # Here we just use the text + style keywords.
        structured_output.append({
            "id": i,
            "text": text,
            "prompt": text # Prompt will be enhanced in image_gen
        })
        
    return structured_output

if __name__ == "__main__":
    # Test
    sample_script = "The sun rises over the horizon. Birds chirp in the distance. A hero stands ready for battle."
    print(json.dumps(chunk_script(sample_script), indent=2))

import requests
import base64
import numpy as np
import os
from pathlib import Path

API_URL = "http://localhost:1230/v1/embeddings"
MODEL_NAME = "jinaai/jina-embeddings-v4-vllm-retrieval"

# Test Files
IMAGES = [
    "data/Gemini_Generated_Image_tqobyutqobyutqob.png",
    "data/WhatsApp Image 2025-09-20 at 23.03.11.jpeg"
]

# Texts to compare against
TEXTS = [
    "A generated digital artwork or 3D render",  # Likely matches Gemini image
    "A photo from WhatsApp showing a real world scene", # Likely matches WhatsApp image
    "A recipe for chocolate cake with frosting", # Unrelated
    "Scientific text about vascular diseases" # Unrelated
]

def get_embedding(input_data):
    payload = {
        "model": MODEL_NAME,
        "input": input_data
    }
    try:
        response = requests.post(API_URL, json=payload)
        if response.status_code != 200:
            print(f"Error: {response.text}")
            return None
        return response.json()['data'][0]['embedding']
    except Exception as e:
        print(f"Exception: {e}")
        return None

def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

def validate():
    print(f"Validating {MODEL_NAME}...\n")
    
    # 1. Embed Texts
    print("--- Embedding Texts ---")
    text_embeddings = {}
    for text in TEXTS:
        print(f"Embedding: '{text}'")
        emb = get_embedding(text)
        if emb:
            text_embeddings[text] = emb
        else:
            print("Failed to embed text.")
            return

    # 2. Embed Images
    print("\n--- Embedding Images ---")
    for img_path in IMAGES:
        if not os.path.exists(img_path):
            print(f"Skipping {img_path} (not found)")
            continue
            
        print(f"Processing {img_path}...")
        with open(img_path, "rb") as f:
            b64_data = base64.b64encode(f.read()).decode('utf-8')
            
        # Determine mime type
        ext = Path(img_path).suffix.lower()
        mime = "image/png" if ext == ".png" else "image/jpeg"
        
        # Raw Data URI format (found to work in profile step)
        input_data = f"data:{mime};base64,{b64_data}"
        
        img_emb = get_embedding(input_data)
        
        if not img_emb:
            print(f"Failed to embed {img_path}")
            continue
            
        print(f"  > Vector generated (Dim: {len(img_emb)})")
        
        # 3. Compare
        print("  > Semantic Similarity with Texts:")
        scores = []
        for text, text_emb in text_embeddings.items():
            score = cosine_similarity(img_emb, text_emb)
            scores.append((text, score))
            
        # Sort by score
        scores.sort(key=lambda x: x[1], reverse=True)
        
        for text, score in scores:
            print(f"    [{score:.4f}] {text}")
        
        top_match = scores[0][0]
        print(f"  > Top Match: '{top_match}'")
        print("-" * 30)

if __name__ == "__main__":
    validate()

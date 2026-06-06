import requests
import json
import base64

API_URL = "http://localhost:1230/v1/embeddings"
MODEL_NAME = "jinaai/jina-embeddings-v4-vllm-retrieval"

# Small 1x1 red dot png for testing
BASE64_IMG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKwITAAAAABJRU5ErkJggg=="

def test_jina_format():
    print(f"Testing Jina-specific format on {API_URL}...")
    
    payload = {
        "model": MODEL_NAME,
        "input": [
            {
                "text": "A simple text input"
            },
            {
                "image": BASE64_IMG
            }
        ]
    }
    
    try:
        response = requests.post(API_URL, json=payload)
        status = response.status_code
        print(f"Status Code: {status}")
        
        if status == 200:
            data = response.json()
            # Check correctness
            if "data" in data and len(data["data"]) == 2:
                emb1 = data["data"][0]["embedding"]
                emb2 = data["data"][1]["embedding"]
                print(f"Success! Received 2 embeddings.")
                print(f"Emb 1 Dim: {len(emb1)}")
                print(f"Emb 2 Dim: {len(emb2)}")
                
                # Check if they are identical (failure mode)
                if emb1 == emb2:
                     print("WARNING: Embeddings are IDENTICAL. Model might be ignoring types.")
                else:
                     print("SUCCESS: Embeddings are distinct.")
            else:
                print(f"Unexpected response structure: {data}")
        else:
            print(f"Error Response: {response.text}")
            
    except Exception as e:
        print(f"Exception: {e}")

if __name__ == "__main__":
    test_jina_format()

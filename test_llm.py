"""
test_llm.py
-----------
Quick test to verify HuggingFace token and model are working
before running the full pipeline.

Run from the project root:
    python test_llm.py
    python test_llm.py --provider glm
"""

import os
import argparse
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv()

MODELS = {
    "deepseek": "deepseek-ai/DeepSeek-V4-Pro:novita",
    "glm":      "zai-org/GLM-5.1:together",
}

def test(provider: str):
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("ERROR: HF_TOKEN not found in .env file.")
        return

    model = MODELS[provider]
    print(f"Provider : {provider}")
    print(f"Model    : {model}")
    print(f"Token    : {token[:8]}...{token[-4:]}")
    print(f"Sending test prompt...\n")

    client = InferenceClient(api_key=token)

    response = client.chat.completions.create(
        model=model,
        max_tokens=500,
        messages=[{
            "role": "user",
            "content": (
                "You are an automotive diagnostic AI. "
                "Reply with exactly this JSON and nothing else: "
                '{"status": "ok", "message": "LLM connection successful"}'
            )
        }],
    )

    print(f"Raw response object: {response}\n")
    raw = response.choices[0].message.content.strip()
    print(f"Response: {raw}")
    print("\nTest passed." if "ok" in raw else "\nUnexpected response — check output above.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["deepseek", "glm"], default="deepseek")
    args = parser.parse_args()
    test(args.provider)

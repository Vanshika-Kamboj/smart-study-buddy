"""
list_models.py
Run this once to see exactly which Gemini models YOUR API key can use right now.
Google's model lineup changes frequently, so this is more reliable than guessing
model names from documentation or tutorials.

Usage:
    python list_models.py
"""
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key or "your-gemini-api-key" in api_key:
    print("ERROR: Set a real GOOGLE_API_KEY in your .env file first.")
    raise SystemExit(1)

genai.configure(api_key=api_key)

print("=" * 70)
print("CHAT / GENERATION MODELS available to your key (support generateContent):")
print("=" * 70)
for m in genai.list_models():
    if "generateContent" in m.supported_generation_methods:
        print(f"  {m.name}")

print()
print("=" * 70)
print("EMBEDDING MODELS available to your key (support embedContent):")
print("=" * 70)
for m in genai.list_models():
    if "embedContent" in m.supported_generation_methods:
        print(f"  {m.name}")

print()
print("Copy one model name from each list above into your .env file as:")
print("  GEMINI_CHAT_MODEL=<chat model name, without the 'models/' prefix>")
print("  GEMINI_EMBEDDING_MODEL=<embedding model name, WITH the 'models/' prefix>")

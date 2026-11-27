import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("ERROR: GEMINI_API_KEY not found in .env")
    raise SystemExit

client = genai.Client(api_key=api_key)

print("Connecting to Gemini...")

try:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="Explain data analysis in one simple sentence."
    )

    print("\nSUCCESS!")
    print(response.text)

except Exception as e:
    print("\nGemini request failed:")
    print(e)

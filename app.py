from transformers import pipeline
from gtts import gTTS
import os
import platform

# -----------------------------
# Supported Languages
# -----------------------------
supported_langs = {
    "hi": "Hindi",
    "es": "Spanish",
    "fr": "French",
    "de": "German"
}

print("=" * 50)
print("        EchoLang - Text to Speech Translator")
print("=" * 50)

# -----------------------------
# Display Supported Languages
# -----------------------------
print("\nAvailable Languages:")
for code, name in supported_langs.items():
    print(f"{code} -> {name}")

# -----------------------------
# Get Language Choice
# -----------------------------
translation_lang_code = input(
    "\nEnter target language code (hi/es/fr/de): "
).strip().lower()

if translation_lang_code not in supported_langs:
    print("❌ Invalid language code!")
    exit()

# -----------------------------
# Get English Text
# -----------------------------
text_en = input("\nEnter English text: ").strip()

if not text_en:
    print("❌ Text cannot be empty!")
    exit()

# -----------------------------
# Load Translation Model
# -----------------------------
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

print("\nLoading translation model... Please wait.")

model_name = f"Helsinki-NLP/opus-mt-en-{translation_lang_code}"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# -----------------------------
# Translate Text
# -----------------------------
print("\nTranslating...")

inputs = tokenizer(text_en, return_tensors="pt")

translated_tokens = model.generate(**inputs)

translated_text = tokenizer.decode(
    translated_tokens[0],
    skip_special_tokens=True
)

print("\nTranslated Text:")
print(translated_text)
# -----------------------------
# Convert to Speech
# -----------------------------
print("\nGenerating speech...")

tts = gTTS(
    text=translated_text,
    lang=translation_lang_code
)

audio_file = "spoken.mp3"

tts.save(audio_file)

print(f"Audio saved as '{audio_file}'")

# -----------------------------
# Play Audio
# -----------------------------
system = platform.system()

print("\nPlaying audio...")

if system == "Windows":
    os.system(f'start {audio_file}')

elif system == "Darwin":
    os.system(f'afplay {audio_file}')

else:
    os.system(f'mpg123 {audio_file}')

print("\nDone!")
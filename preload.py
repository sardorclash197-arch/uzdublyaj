# Downloads the AI models while the server is being built, so the first job starts fast.
import os
from faster_whisper import WhisperModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
WhisperModel(os.environ.get("ASR_MODEL", "small"), device="cpu", compute_type="int8")
name = os.environ.get("MT_MODEL", "facebook/nllb-200-distilled-600M")
AutoTokenizer.from_pretrained(name)
AutoModelForSeq2SeqLM.from_pretrained(name)
print("models ready")

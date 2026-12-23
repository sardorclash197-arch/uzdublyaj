"""
Uzbek video dubbing engine (Hugging Face Space, CPU).

Endpoints used by the phone app (file mode):
  POST /api/jobs            (multipart: file=<video>, voice=auto|man|woman)  -> {"job_id": ...}
  GET  /api/jobs/{id}       -> {"state", "progress", "message", "error"}
  GET  /api/jobs/{id}/video -> dubbed .mp4
  GET  /api/jobs/{id}/srt   -> Uzbek subtitles
  GET  /                    -> simple test page
"""
from typing import Optional
import asyncio, os, queue, re, shutil, subprocess, threading, time, uuid, json

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

WORK = os.environ.get("WORK_DIR", "/tmp/jobs")
MAX_MB = 200
MAX_MINUTES = 15
KEEP_HOURS = 3
os.makedirs(WORK, exist_ok=True)
# LIGHT=1: small free hosts (512 MB). No local AI models: translation goes to Google Translate,
# speech recognition (upload mode) to Groq's free Whisper API if GROQ_API_KEY is set.
LIGHT = os.environ.get("LIGHT") == "1"
GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
UPLOAD_ON = (not LIGHT) or bool(GROQ_KEY)
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()      # free key from aistudio.google.com: natural, human translation
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite").strip()   # fast (about 1 s), good Uzbek

VOICE_MAN = "uz-UZ-SardorNeural"
VOICE_WOMAN = "uz-UZ-MadinaNeural"
VOICE_DEEP = "uz-UZ-SardorNeural|deep"          # the man's voice made lower and calmer: a film-narrator voice

def voice_of(name):
    return VOICE_WOMAN if name == "woman" else VOICE_DEEP if name == "deep" else VOICE_MAN
PITCH_LIMIT = 165  # Hz: above = woman, below = man

# Names and brands that must never be translated (atoqli otlar)
KEEP = ["Hot Pocket", "Hot Pockets", "McDonald's", "Walmart", "YouTube", "Google", "iPhone",
        "Samsung", "Coca-Cola", "Pepsi", "Snickers", "Nutella", "KFC", "Instagram", "TikTok",
        "Telegram", "Facebook", "WhatsApp", "Netflix", "Amazon", "Apple", "Microsoft", "Tesla",
        "Starbucks", "Burger King", "Pizza Hut", "Nike", "Adidas", "PlayStation", "Xbox"]

NLLB_CODES = {"en": "eng_Latn", "ru": "rus_Cyrl", "tr": "tur_Latn", "ar": "arb_Arab",
              "de": "deu_Latn", "fr": "fra_Latn", "es": "spa_Latn", "ko": "kor_Hang",
              "ja": "jpn_Jpan", "zh": "zho_Hans", "hi": "hin_Deva", "it": "ita_Latn",
              "pt": "por_Latn", "kk": "kaz_Cyrl", "tg": "tgk_Cyrl", "fa": "pes_Arab"}

app = FastAPI(title="Uzbek video dubber")
HERE = os.path.dirname(os.path.abspath(__file__))
app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")
jobs = {}
job_queue = queue.Queue()

# ---------------------------------------------------------------- models (lazy)
_models = {}
MT_LOCK = threading.Lock()   # file jobs and YouTube jobs share one translation model

def whisper_model():
    if "asr" not in _models:
        from faster_whisper import WhisperModel
        _models["asr"] = WhisperModel(os.environ.get("ASR_MODEL", "small"),
                                      device="cpu", compute_type="int8",
                                      cpu_threads=os.cpu_count() or 2)
    return _models["asr"]

def nllb():
    if "mt" not in _models:
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        torch.set_num_threads(os.cpu_count() or 2)
        name = os.environ.get("MT_MODEL", "facebook/nllb-200-distilled-600M")
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSeq2SeqLM.from_pretrained(name).eval()
        _models["mt"] = (tok, model)
    return _models["mt"]

# ---------------------------------------------------------------- text helpers
ONES = ["", "bir", "ikki", "uch", "toʻrt", "besh", "olti", "yetti", "sakkiz", "toʻqqiz"]
TENS = ["", "oʻn", "yigirma", "oʻttiz", "qirq", "ellik", "oltmish", "yetmish", "sakson", "toʻqson"]

def num_uz(n):
    if n == 0:
        return "nol"
    w = []
    for val, word in [(10**9, "milliard"), (10**6, "million"), (1000, "ming")]:
        if n >= val:
            q, n = divmod(n, val)
            w += ([] if (q == 1 and val == 1000) else [num_uz(q)]) + [word]
    if n >= 100:
        q, n = divmod(n, 100)
        w += ([] if q == 1 else [ONES[q]]) + ["yuz"]
    if n >= 10:
        w.append(TENS[n // 10]); n %= 10
    if n:
        w.append(ONES[n])
    return " ".join(w)

def clean_repeats(t):
    t = re.sub(r"\b(\w[\w']*)(?:[\s,]+\1\b)+", r"\1", t, flags=re.I)
    for n in (4, 3, 2):
        t = re.sub(r"\b((?:\w[\w']*[\s,]+){%d}\w[\w']*)(?:[\s,]+\1\b)+" % (n - 1), r"\1", t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip(" ,")

def fix_names(src):
    """Write every protected name in its official spelling, so the model sees a proper noun."""
    for k in sorted(KEEP, key=len, reverse=True):
        src = re.sub(r"\b" + re.escape(k) + r"\b", k, src, flags=re.I)
    return src

def restore_names(src, uz):
    """If a protected name vanished in translation, report it (kept for the log)."""
    return [k for k in KEEP if re.search(r"\b" + re.escape(k) + r"\b", src) and k.lower() not in uz.lower()]

MONTHS = "yanvar|fevral|mart|aprel|may|iyun|iyul|avgust|sentyabr|oktyabr|noyabr|dekabr"

def normalize_uz(t):
    t = t.replace("`", "'").replace("‘", "'").replace("’", "'")
    t = re.sub(r"([GgOo])'", "\\1ʻ", t).replace("'", "ʼ")
    t = t.replace("%", " foiz").replace("$", " dollar").replace("€", " yevro").replace("&", " va ")
    t = re.sub(r"(\d)[ ,](?=\d{3}\b)", r"\1", t)
    # dates: Uzbek reads the day as an ordinal ("29-sentyabr" = yigirma toʻqqizinchi sentyabr)
    t = re.sub(r"(\d+)[-‑–]?(?:inchi|nchi|chi)\b\s*", r"\1-", t)          # "29-chi", "29chi" -> "29-"
    t = re.sub(r"\b(" + MONTHS + r")([a-zʻʼ]*)\s+(\d{1,2})\b(?![-\d])", r"\3-\1\2", t, flags=re.I)  # "sentyabr 29" -> "29-sentyabr"
    t = re.sub(r"\b(\d{1,2})\s+(?=(?:" + MONTHS + r")[a-zʻʼ]*\b)", r"\1-", t, flags=re.I)        # "29 sentyabr" -> "29-sentyabr"
    # "1990s" left in English -> "1990-yillar" ("1990s yillarda", "1990s da" -> "1990-yillarda")
    t = re.sub(r"\b(\d{2,4})[ʼ']?s(?:\s+yillar|\s*-?(?=(?:da|ga|ni|dan|ning|gacha)\b))?", r"\1-yillar", t)
    t = re.sub(r"\b(1\d{3}|20\d{2})\s+(?=yil|asr)", r"\1-", t)              # "2026 yil", "1990 yillarda"
    t = re.sub(r"\b(\d0)\s+(?=yillar)", r"\1-", t)                             # "90 yillarda" (not "10 yil oldin")
    t = re.sub(r"\b(\d{1,2})\s+(?=asr)", r"\1-", t)                            # "20 asrda"
    t = re.sub(r"\b(XVIII|XVII|XIX|XXI|XX|XV|XVI|XIV)\s*-?\s*(?=asr)",
               lambda m: {"XIV": "14", "XV": "15", "XVI": "16", "XVII": "17", "XVIII": "18",
                          "XIX": "19", "XX": "20", "XXI": "21"}[m.group(1)] + "-", t)   # "XX asr"
    t = re.sub(r"--+", "-", t)
    # "2009-yilda", "5-sinf": a number before a hyphen is an ordinal (toʻqqizinchi yilda, beshinchi sinf)
    t = re.sub(r"(\d+)-(?=[A-Za-zʻʼ])", lambda m: (lambda w: w + ("nchi" if w[-1] in "aeiou" else "inchi"))
               (num_uz(int(m.group(1)))) + " ", t)
    t = re.sub(r"\d+", lambda m: num_uz(int(m.group())), t)
    t = re.sub(r"\s+([,.!?])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    if t and t[-1] not in ".!?…:,":
        t += "."
    return t[:1].upper() + t[1:]

def looks_broken(src, uz):
    words = uz.lower().split()
    if not words:
        return True
    if len(words) > 3 * len(src.split()) + 4:
        return True
    return len(words) > 4 and len(set(words)) / len(words) < 0.5

# ---------------------------------------------------------------- everyday (informal) style
# Google Translate writes formal, bookish Uzbek ("vafot etdi"). YouTube videos are mostly
# casual speech, so in the everyday style bookish words become the ones people say.
# Verb stems: the suffix after the stem is kept (vafot etdi -> oʻldi, vafot etgan -> oʻlgan).
INFORMAL_STEMS = [
    ("vafot et", "oʻl"), ("hayotdan koʻz yum", "oʻl"), ("ishtirok et", "qatnash"),
    ("amalga oshir", "qil"), ("muloqot qil", "gaplash"), ("suhbatlash", "gaplash"),
    ("tashrif buyur", "kel"), ("taqdim et", "koʻrsat"), ("harakat qil", "urin"),
    ("qaror qabul qil", "qaror qil"), ("xarid qil", "sotib ol"), ("tavsiya et", "maslahat ber"),
    ("eʼtibor qarat", "eʼtibor ber"), ("hayratlan", "hayron qol"), ("yordam koʻrsat", "yordam ber"),
    ("tamaddi qil", "yengil ovqatlan"),
]
# Whole words and set phrases
INFORMAL_WORDS = [
    ("assalomu alaykum", "salom"), ("tashakkur", "rahmat"), ("nihoyatda", "juda"),
    ("gʻoyat", "juda"), ("gʻoyatda", "juda"), ("mutlaqo", "umuman"), ("binobarin", "shuning uchun"),
    ("mazkur", "bu"), ("ushbu", "bu"), ("hamda", "va"), ("biroq", "lekin"), ("zero", "chunki"),
    ("farzandlar", "bolalar"), ("farzandim", "bolam"), ("farzandlarim", "bolalarim"),
    ("tanovul qildi", "yedi"), ("tanovul qilgan", "yegan"), ("tanovul qiladi", "yeydi"),
    ("tanovul qilish", "yeyish"), ("tanovul qiling", "yeng"), ("istiqomat qiladi", "yashaydi"),
    ("istiqomat qilgan", "yashagan"), ("istiqomat qildi", "yashadi"), ("istiqomat qilaman", "yashayman"),
    ("istiqomat qilamiz", "yashaymiz"), ("murojaat qildi", "soʻradi"), ("murojaat qiling", "soʻrang"),
    ("ajoyib tarzda", "zoʻr"), ("ajoyib", "zoʻr"), ("ajoyibdir", "zoʻr"), ("ajoyibku", "zoʻrku"), ("aytib oʻtish joizki", "aytish kerakki"), ("shuni taʼkidlash kerakki", "aytish kerakki"),
    ("koʻrib chiqamiz", "koʻramiz"), ("koʻrib chiqaylik", "koʻraylik"), ("hurmatli tomoshabinlar", "aziz doʻstlar"),
]

def _keep_case(old, new):
    return new[:1].upper() + new[1:] if old[:1].isupper() else new

def informal_uz(t):
    """Everyday spoken Uzbek instead of formal written Uzbek (words and verb stems only)."""
    for f, i in INFORMAL_WORDS:
        t = re.sub(r"(?<![\wʻʼ])" + re.escape(f) + r"(?![\wʻʼ])",
                   lambda m, i=i: _keep_case(m.group(0), i), t, flags=re.I)
    for f, i in INFORMAL_STEMS:
        if f == i:
            continue
        t = re.sub(r"(?<![\wʻʼ])" + re.escape(f) + r"(?=[\wʻʼ]*)",
                   lambda m, i=i: _keep_case(m.group(0), i), t, flags=re.I)
    return t

# ---------------------------------------------------------------- loanwords (neologisms)
# English words the translator sometimes leaves as they are -> their accepted Uzbek form
# (most came into Uzbek through Russian or directly from English).
LOANWORDS = {
    "smartphone": "smartfon", "smartphones": "smartfonlar", "phone": "telefon", "laptop": "noutbuk",
    "notebook": "noutbuk", "computer": "kompyuter", "tablet": "planshet", "online": "onlayn",
    "offline": "oflayn", "like": "layk", "likes": "layklar", "blogger": "bloger", "bloggers": "blogerlar",
    "vlog": "vlog", "startup": "startap", "startups": "startaplar", "website": "veb-sayt",
    "site": "sayt", "email": "imeyl", "e-mail": "imeyl", "gadget": "gadjet", "gadgets": "gadjetlar",
    "design": "dizayn", "designer": "dizayner", "manager": "menejer", "business": "biznes",
    "businessman": "biznesmen", "marketing": "marketing", "content": "kontent", "selfie": "selfi",
    "hashtag": "heshteg", "podcast": "podkast", "streamer": "strimer", "stream": "strim",
    "influencer": "influenser", "shopping": "shoping", "fast-food": "fastfud", "fastfood": "fastfud",
    "hot-dog": "hot-dog", "hotdog": "hot-dog", "cheeseburger": "chizburger", "hamburger": "gamburger",
    "chips": "chips", "cola": "kola", "taxi": "taksi", "bus": "avtobus", "metro": "metro",
    "football": "futbol", "basketball": "basketbol", "volleyball": "voleybol", "fitness": "fitnes",
    "server": "server", "browser": "brauzer", "file": "fayl", "files": "fayllar", "password": "parol",
    "login": "login", "app": "ilova", "apps": "ilovalar", "chat": "chat", "trend": "trend",
    "trends": "trendlar", "video": "video", "videos": "videolar", "internet": "internet",
    "wifi": "vay-fay", "wi-fi": "vay-fay", "bluetooth": "blutus", "show": "shou", "talk-show": "tok-shou",
    "casting": "kasting", "hobby": "xobbi", "weekend": "uikend", "lifehack": "layfxak",
    "challenge": "chellenj", "meme": "mem", "memes": "memlar", "cyber": "kiber", "robot": "robot",
    "drone": "dron", "drones": "dronlar", "pizza": "pitsa", "bonus": "bonus", "brand": "brend",
    "office": "ofis", "boss": "boss", "team": "jamoa", "freelancer": "frilanser", "freelance": "frilans",
}
# Uzbek spellings of loanwords: never respelled as English names
UZ_LOANS = set(LOANWORDS.values()) | {
    "internet", "kompyuter", "telefon", "televizor", "avtobus", "taksi", "radio", "video", "foto",
    "sayt", "blog", "bloger", "biznes", "menejer", "marketing", "futbol", "restoran", "kafe", "bank",
    "ofis", "dizayn", "server", "fayl", "parol", "brauzer", "onlayn", "smartfon", "planshet",
    "noutbuk", "startap", "kontent", "trend", "selfi", "gadjet", "layk", "chat", "metro", "robot"}

def use_loanwords(uz, src):
    """Replace English common words left untranslated with their accepted Uzbek loanword form.
    Names are not touched: a word written with a capital in the English source stays a name."""
    src_caps = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z-]*", src or "") if w[:1].isupper()}

    def fix(m):
        w = m.group(0)
        low = w.lower()
        if low not in LOANWORDS or (low in src_caps and low not in (src or "").lower().split()[:1]):
            return w
        new = LOANWORDS[low]
        return new[:1].upper() + new[1:] if w[:1].isupper() else new
    return re.sub(r"(?<![A-Za-z'ʼʻ-])[A-Za-z][A-Za-z-]*(?![A-Za-z'ʼʻ-])", fix, uz)

# ---------------------------------------------------------------- English names -> Uzbek sound
# The Uzbek voice reads Latin letters the Uzbek way, so English names are rewritten as they
# sound before speaking (subtitles keep the real spelling): McDonald's -> Makdonalds.
NAME_SOUNDS = {
    "mcdonald's": "Makdonalds", "mcdonalds": "Makdonalds", "iphone": "Ayfon", "ipad": "Aypad",
    "youtube": "Yutub", "google": "Gugl", "microsoft": "Maykrosoft", "apple": "Eppl",
    "facebook": "Feysbuk", "instagram": "Instagram", "tiktok": "Tiktok", "whatsapp": "Votsap",
    "netflix": "Netfliks", "amazon": "Amazon", "coca-cola": "Koka-Kola", "pepsi": "Pepsi",
    "kfc": "Key-Ef-Si", "nike": "Nayk", "adidas": "Adidas", "playstation": "Pleysteyshn",
    "xbox": "Iksboks", "starbucks": "Starbaks", "burger": "Burger", "king": "King", "pizza": "Pitsa",
    "hut": "Hat", "walmart": "Volmart", "snickers": "Snikers", "nutella": "Nutella", "hot": "Hot",
    "pocket": "Poket", "pockets": "Pokets", "chatgpt": "Chat-Ji-Pi-Ti", "openai": "Open-Ey-Ay",
    "twitter": "Tvitter", "elon": "Ilon", "musk": "Mask", "steve": "Stiv", "jobs": "Jobs",
    "bill": "Bill", "gates": "Geyts", "michael": "Maykl", "john": "Jon", "james": "Jeyms",
    "david": "Deyvid", "mark": "Mark", "jack": "Jek", "mike": "Mayk", "chris": "Kris",
    "kevin": "Kevin", "brian": "Brayan", "ryan": "Rayan", "jessica": "Jessika", "sarah": "Sera",
    "emma": "Emma", "olivia": "Oliviya", "sophia": "Sofiya", "charlie": "Charli", "george": "Jorj",
    "joe": "Joʻ", "jason": "Jeyson", "justin": "Jastin", "taylor": "Teylor", "smith": "Smit",
    "johnson": "Jonson", "williams": "Uilyams", "william": "Uilyam", "brown": "Braun",
    "jones": "Joʻns", "donald": "Donald", "trump": "Tramp", "biden": "Bayden", "obama": "Oʻbama",
    "harry": "Harri", "potter": "Potter", "spider-man": "Spayder-Men", "batman": "Betmen",
    "superman": "Supermen", "marvel": "Marvel", "disney": "Dizni", "mickey": "Mikki",
    "mrbeast": "Mister Bist", "minecraft": "Maynkraft", "fortnite": "Fortnayt", "roblox": "Roblox",
    "windows": "Uindous", "android": "Android", "bluetooth": "Blutus", "wifi": "Vay-Fay",
    "wi-fi": "Vay-Fay", "chrome": "Krom", "gmail": "Jimeyl", "uber": "Uber", "spotify": "Spotifay",
    "zoom": "Zum", "telegram": "Telegram", "excel": "Eksel", "powerpoint": "Pauerpoynt",
    "lamborghini": "Lamborgini", "ferrari": "Ferrari", "toyota": "Toyota", "bmw": "Bi-Em-Dablyu",
    "mercedes": "Mersedes", "nvidia": "Envidiya", "intel": "Intel", "tesla": "Tesla",
    "samsung": "Samsung", "new": "Nyu", "york": "York", "hollywood": "Hollivud", "nasa": "Nasa",
    "ai": "Ey-Ay", "usa": "Yu-Es-Ey", "ceo": "Si-I-Oʻ", "ok": "Oʻkey", "okay": "Oʻkey",
}
LETTER_SOUNDS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    ["Ey", "Bi", "Si", "Di", "I", "Ef", "Ji", "Eych", "Ay", "Jey", "Key", "El", "Em", "En", "Oʻ",
     "Pi", "Kyu", "Ar", "Es", "Ti", "Yu", "Vi", "Dablyu", "Eks", "Vay", "Zi"]))

def respell_en(word):
    """Rough English -> Uzbek spelling of how a name sounds (for words not in NAME_SOUNDS)."""
    w = word.lower().replace("’", "'").replace("ʼ", "'")
    if w.endswith("'s"):
        w = w[:-2] + "s"
    w = w.replace("'", "")
    w = re.sub(r"c(?=[eiy])", "s", w)                    # Bruce, Peace, Cisco
    # silent final e makes the vowel before it long: Mike -> Mayk, Kate -> Keyt, Jones -> Joʻns
    long_v = lambda prev, v: "U" if v == "u" and prev in "rlj" else \
        {"a": "EY", "e": "I", "i": "AY", "o": "Oʻ", "u": "YU"}[v]   # capitals: not changed again below
    w = re.sub(r"(^|[^aeiou])([aeiou])([bcdfgklmnprstvz])e(s?)$",
               lambda m: m.group(1) + long_v(m.group(1), m.group(2)) + m.group(3) + m.group(4), w)
    if len(w) > 3:
        w = re.sub(r"(?<=[^aeiou])e(s?)$", r"\1", w)    # other silent final e: Peace -> Pis
    pairs = [("tion", "shn"), ("sion", "jn"), ("igh", "ay"), ("ph", "f"), ("th", "t"),
             ("ck", "k"), ("qu", "kv"), ("wh", "v"), ("gh", ""), ("ee", "i"), ("ea", "i"),
             ("oo", "u"), ("ou", "au"), ("ow", "au"), ("aw", "o"), ("au", "o"), ("oa", "oʻ"),
             ("ai", "ey"), ("ay", "ey"), ("x", "ks"), ("w", "v")]
    table = dict(pairs)                                   # one pass: a result is never re-replaced
    w = re.sub("|".join(re.escape(a) for a, _ in pairs), lambda m: table[m.group(0)], w)
    w = re.sub(r"c(?!h)", "k", w)                         # keep "ch" (Chicago -> Chikago)
    w = re.sub(r"au$", "oʻ", w) if word.lower().endswith("ow") else w   # Snow -> Snoʻ (English "o" = Uzbek oʻ)
    w = re.sub(r"ey$|(?<=[^aeiou])y$", "i", w)
    w = re.sub(r"([bdfgklmnprstvz])\1", r"\1", w)        # double letters -> single
    w = w.lower()
    return w[:1].upper() + w[1:] if w else word

def sound_of(word):
    key = word.lower().replace("’", "'").replace("ʼ", "'")
    if key in NAME_SOUNDS:
        return NAME_SOUNDS[key]
    if re.fullmatch(r"[A-Z]{2,5}", word):                 # NASA-style words spelled letter by letter
        return "-".join(LETTER_SOUNDS[c] for c in word)
    return respell_en(word)


# ---------------------------------------------------------------- human-like translation (Gemini)
# Word-by-word machine translation sounds like a textbook. When a Gemini key is set, each group of
# lines is translated by an AI that sees the lines before it, translates meaning (idioms, slang,
# jokes, tone) and writes the way Uzbek people really talk. If it fails, the normal translation is used.
AI_STATS = {"ok": 0, "fail": 0, "last_error": ""}
_AI_LOCK = threading.Lock()
_AI_LAST = [0.0]

_AI_MODEL = [GEMINI_MODEL]
_AI_NOTHINK = [True]          # ask the model to answer straight away, without long "thinking"
# The free tier limits requests per minute for EACH model separately. Using two or three fast models
# side by side doubles the speed, and when one is busy (503) or over its limit (429) the next one is used at once.
_AI_POOL = []                 # model names, best first
_AI_STATE = {}                # model -> {"last": time of last request, "busy": busy until}
_AI_GAP = 4.2

def _ai_pool():
    if not _AI_POOL:
        with _AI_LOCK:
            if not _AI_POOL:
                _AI_POOL.append(_AI_MODEL[0])
                for m in _list_models()[:6]:
                    if "lite" in m and m not in _AI_POOL and len(_AI_POOL) < 3:
                        _AI_POOL.append(m)
    return _AI_POOL

def _ai_strike(model):
    """A model that keeps failing (overloaded, hanging) is dropped; the main model always stays. Call with _AI_LOCK."""
    st = _AI_STATE.setdefault(model, {"last": 0, "busy": 0})
    st["strikes"] = st.get("strikes", 0) + 1
    if st["strikes"] >= 2 and model != _AI_MODEL[0] and model in _AI_POOL and len(_AI_POOL) > 1:
        _AI_POOL.remove(model)

def _ai_take():
    """Pick the model that may be asked soonest, wait for its turn, and book it."""
    while True:
        with _AI_LOCK:
            now = time.time()
            ok = [m for m in _AI_POOL if _AI_STATE.get(m, {}).get("busy", 0) <= now] or list(_AI_POOL)
            m = min(ok, key=lambda x: (_AI_STATE.get(x, {}).get("last", 0) + (0 if x == _AI_MODEL[0] else 1.5)))
            st = _AI_STATE.setdefault(m, {"last": 0, "busy": 0})
            wait = st["last"] + _AI_GAP - now
            if wait <= 0:
                st["last"] = now
                return m
        time.sleep(min(wait, 1.0))

def _list_models():
    import urllib.request
    try:
        with urllib.request.urlopen(f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_KEY}&pageSize=200",
                                    timeout=20) as r:
            models = json.loads(r.read().decode()).get("models", [])
    except Exception as e:
        AI_STATS["last_error"] = "model list: " + str(e)[:80]
        return []
    names = [m["name"].split("/", 1)[-1] for m in models
             if "generateContent" in m.get("supportedGenerationMethods", [])]
    def score(n):
        bad = any(w in n for w in ("image", "tts", "audio", "live", "embedding", "vision", "thinking", "exp", "learnlm", "gemma"))
        ver = [float(x) for x in re.findall(r"gemini-(\d+(?:\.\d+)?)", n)] or [0]
        return (not bad, "flash" in n, "preview" not in n, "lite" in n, ver[0], "latest" in n, -len(n))
    names.sort(key=score, reverse=True)
    return [n for n in names if score(n)[0] and score(n)[1]]

def _pick_model():
    """Ask Google which models this key can use and take the newest plain Flash model."""
    import urllib.request
    try:
        with urllib.request.urlopen(f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_KEY}&pageSize=200",
                                    timeout=20) as r:
            models = json.loads(r.read().decode()).get("models", [])
    except Exception as e:
        AI_STATS["last_error"] = "model list: " + str(e)[:80]
        return None
    names = [m["name"].split("/", 1)[-1] for m in models
             if "generateContent" in m.get("supportedGenerationMethods", [])]
    def score(n):
        bad = any(w in n for w in ("image", "tts", "audio", "live", "embedding", "vision", "thinking", "exp", "learnlm", "gemma"))
        ver = [float(x) for x in re.findall(r"gemini-(\d+(?:\.\d+)?)", n)] or [0]
        # fast "flash-lite" models answer in about a second; the big "flash" ones were often busy (503) or slow
        return (not bad, "flash" in n, "preview" not in n, "lite" in n, ver[0], "latest" in n, -len(n))
    names.sort(key=score, reverse=True)
    return names[0] if names else None

LANG_NAMES = {"en": "English", "ru": "Russian", "es": "Spanish", "pt": "Portuguese", "ja": "Japanese", "tr": "Turkish",
              "ar": "Arabic", "de": "German", "fr": "French", "ko": "Korean", "zh": "Chinese", "hi": "Hindi",
              "it": "Italian", "kk": "Kazakh", "tg": "Tajik", "fa": "Persian"}

def ai_translate(lines, context, style="informal", src_lang="en", budgets=None, narrator=False):
    """lines: source sentences; context: a few earlier source sentences. Returns Uzbek lines or None."""
    if not GEMINI_KEY or not lines:
        return None
    import urllib.request, urllib.error
    tone = ("everyday spoken Uzbek, like friends or a popular Uzbek YouTuber talk: natural, warm, lively; "
            "use 'siz' to address viewers unless the speakers clearly talk to a friend") if style != "formal" else \
           ("polite, correct literary Uzbek, like a TV documentary narrator, but still natural and easy to listen to")
    prompt = (
        "You are a professional Uzbek dubbing translator. Translate the numbered lines of a video transcript "
        f"(source language: {LANG_NAMES.get(src_lang, src_lang)}) into Uzbek in Latin script (use oʻ, gʻ, ʼ).\n"
        + ("Japanese: speech is often without a subject and very polite; say it the way an Uzbek would say it "
           "(keep -san/-kun names as names, e.g. Tanaka-san -> Tanaka), and turn Japanese interjections "
           "(sugoi, yabai, maji, eh?) into real Uzbek reactions (zoʻr!, voy!, rostdanmi?).\n" if src_lang == "ja" else "")
        + ("Spanish/Portuguese: watch false friends (embarazada = homilador, actual = hozirgi, "
           "puxar = tortmoq); 'tú/você' to a friend -> 'sen', 'usted/o senhor' -> 'siz'.\n" if src_lang in ("es", "pt") else "")
        + ("Arabic (Modern Standard or a dialect: Egyptian, Levantine, Gulf, Maghrebi): translate the meaning of dialect words. "
           "Religious phrases stay the way Uzbeks say them: إن شاء الله -> Inshaalloh, ما شاء الله -> Mashaalloh, "
           "الحمد لله -> Alhamdulilloh, والله -> Xudo haqqi / Vallohi, يا إلهي -> Eh Xudoyim, يا ويلي -> Voy shoʻrim. "
           "حبيبي to a friend -> 'jigarim' / 'oshnam', not 'sevgilim'. Names stay as names in Uzbek Latin letters (Muhammad -> Muhammad).\n"
           if src_lang == "ar" else "")
        + ("Russian: slang and swearing get the Uzbek equivalent (блин -> jin ursin, круто -> zoʻr, "
           "давай -> qani / boʻpti); 'ты' to a friend -> 'sen', 'вы' -> 'siz'. Names stay as names in Latin letters.\n"
           if src_lang == "ru" else "")
        + f"Style: {tone}.\n"
        + ("Voice: a calm, deep film narrator with composed gravity. Prefer clear literary word order over colloquial "
           "contractions (but keep it natural, not bookish). Mark the breath pauses in the punctuation: a comma where the "
           "clause turns, and a dash (—) just before the key word of an important line. Keep emotions controlled: "
           "restrained anger or sorrow, never shouting.\n" if narrator else "")
        + "Rules:\n"
        "- Translate the MEANING, never word by word. Idioms, slang, jokes and set phrases get the Uzbek expression a native "
        "speaker would really say (e.g. 'break a leg' -> 'omad!', 'piece of cake' -> 'juda oson', 'that's cool' -> 'zoʻr-ku').\n"
        "- Make it sound like real speech in a real dialogue: natural word order, natural particles (-da, -ku, -chi, axir, mana), "
        "contractions people actually use. No bookish words (no 'tomonidan', 'amalga oshirmoq', 'mazkur', 'ushbu', 'vafot etdi' "
        "unless the style is formal).\n"
        "- Exclamations and swearing get the Uzbek reaction a native says, never a literal or a polite one: "
        "'oh my god' -> 'Eh Xudoyim!', 'damn'/'shit'/'damn it' -> 'Jin ursin!', 'what the hell' -> 'Bu nima balo?', "
        "'wow' -> 'Voy-boʻ!', 'oh no' -> 'Voy, yoʻq!', 'thank god' -> 'Xudoga shukur'. Uzbek words already in a line "
        "(Eh Xudoyim, Jin ursin, Voy-boʻ, la'nati, rasvo boʻldim, tamom boʻldi…) stay as they are. "
        "'fucking' + noun -> 'la'nati'; 'I'm fucked / I fucked up' -> 'rasvo boʻldim' (we -> 'rasvo boʻldik'); "
        "'it's / everything is fucked up' -> 'tamom boʻldi'; 'son of a bitch' -> 'Padaringga la'nat'; 'bitch' -> 'la'nati'; 'fuck off' -> 'Yoʻqol!'; "
        "'I don't give a fuck' -> 'Meni qiziqtirmaydi' (he -> 'Uni qiziqtirmaydi', 'who gives a fuck' -> 'Kimni qiziqtiradi?'); "
        "'shit' as a thing ('this is shit', 'piece of shit') -> 'palakat'; 'bullshit' -> 'yolgʻon'.\n"
        "- 'claim' meaning to say or insist is '… deb da'vo qilmoq' or '… deydi', never 'olmoq'; "
        "only 'claim a prize/reward/title' is 'olmoq'.\n"
        "- Keep names of people, brands, shops, games, channels as names: write them as they sound in Uzbek Latin "
        "(McDonald's -> Makdonalds, Game Store -> Geym Stor, Michael -> Maykl). Never translate a name.\n"
        "- Write numbers and dates the Uzbek way (29-sentyabr, 1990-yillarda).\n"
        "- Each line will be spoken in the same time as the original line: keep it about the same length, never much longer.\n"
        "- Dub only what people SAY. If a line is clearly sung (song lyrics, a chorus) or is only a sound "
        "(laughing, crying, screaming, humming, 'la la la', a noise or a description of a noise), return exactly \"~\" for that line. "
        "Real exclamations with a meaning (oh my god, wow, damn) are speech: translate them. "
        "If you are not sure whether a line is sung or spoken, treat it as speech and translate it.\n"
        "- One output line per input line, same order, same count. Do not merge, split, skip or explain.\n"
        "- Lines may be cut in the middle of a sentence; translate them so they still join naturally.\n"
        + ("- Each line shows [≤N] = the most characters a dubber can say, at normal speed, in the time that person speaks. "
           "Keep each Uzbek line within its N: say the SAME meaning more briefly (drop filler words, use short everyday words, "
           "no repeating). Never leave out a line or its main meaning; never merge lines.\n" if budgets else "")
        + "Return ONLY a JSON array of strings.\n\n"
        + ("Earlier lines (for context only, do not translate):\n" + "\n".join(context) + "\n\n" if context else "")
        + "Lines to translate:\n" + "\n".join(
            f"{k + 1}. " + (f"[≤{budgets[k]}] " if budgets and k < len(budgets) and budgets[k] else "") + t
            for k, t in enumerate(lines)))
    def make_body(model):
        cfg = {"temperature": 0.5, "responseMimeType": "application/json"}
        if _AI_NOTHINK[0]:
            cfg["thinkingConfig"] = {"thinkingBudget": 0} if re.search(r"gemini-2\.", model) else {"thinkingLevel": "minimal"}
        return json.dumps({"contents": [{"parts": [{"text": prompt}]}], "generationConfig": cfg}).encode()
    _ai_pool()
    for attempt in range(5):
        model = _ai_take()
        body = make_body(model)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_KEY}"
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            # a healthy answer takes 1-6 s; waiting 60 s on an overloaded model froze the whole video
            with urllib.request.urlopen(req, timeout=10 if len(lines) <= 12 else 22) as r:
                data = json.loads(r.read().decode())
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            text = re.sub(r"^```(?:json)?|```$", "", text).strip()
            out = json.loads(text)
            if isinstance(out, dict):
                out = next((v for v in out.values() if isinstance(v, list)), [])
            out = [re.sub(r"^\s*\[≤?\s*\d+\]\s*", "", re.sub(r"^\s*\d+[.)]\s*", "", str(x))).strip() for x in out]
            if len(out) == len(lines) and sum(1 for x in out if x) >= len(lines) * 0.8:
                AI_STATS["ok"] += 1
                return ["" if re.fullmatch(r"[\s~\"'.]*", x) else x for x in out]     # "~": a song or a sound, stays silent
            AI_STATS["last_error"] = f"wrong line count {len(out)}/{len(lines)}"
        except urllib.error.HTTPError as e:
            AI_STATS["last_error"] = f"HTTP {e.code} ({model})"
            if e.code == 404:                           # model retired or renamed: drop it, find the current one
                with _AI_LOCK:
                    if model in _AI_POOL and len(_AI_POOL) > 1:
                        _AI_POOL.remove(model)
                    elif model in _AI_POOL:
                        m = _pick_model()
                        if m and m != model:
                            _AI_POOL[_AI_POOL.index(model)] = m
                            _AI_MODEL[0] = m
                continue
            if e.code == 400 and _AI_NOTHINK[0]:        # this model does not accept the no-thinking setting
                _AI_NOTHINK[0] = False
                continue
            if e.code in (400, 401, 403):               # bad key: do not keep trying
                break
            with _AI_LOCK:                              # 429 / 5xx: rest this model, the next one is used at once
                _AI_STATE.setdefault(model, {"last": 0, "busy": 0})["busy"] = time.time() + (60 if e.code == 429 else 180)
                _ai_strike(model)
            if len(_AI_POOL) == 1:
                time.sleep(3 * (attempt + 1))
        except Exception as e:                          # timed out or the connection dropped: rest it, use another
            AI_STATS["last_error"] = f"{type(e).__name__} ({model}): " + str(e)[:80]
            with _AI_LOCK:
                _AI_STATE.setdefault(model, {"last": 0, "busy": 0})["busy"] = time.time() + 120
                _ai_strike(model)
            if len(_AI_POOL) == 1:
                time.sleep(1)
    AI_STATS["fail"] += 1
    return None

# ---------------------------------------------------------------- idioms and set phrases
# Google translates English idioms word by word ("break a leg" -> "oyogʻingni sindir",
# "it's a piece of cake" -> "bu bir boʻlak tort"). Before translation each idiom is replaced by
# its plain meaning, so the Uzbek says what the speaker meant. A verb at the start of an idiom
# keeps its tense: "spilled the beans" -> "told the secret".
IDIOMS = [
 # greetings and everyday chat
 ("what's up", "how are you"), ("what is up", "how are you"), ("how's it going", "how are you"),
 ("how are you doing", "how are you"), ("long time no see", "I have not seen you for a long time"),
 ("you're welcome", "you are welcome"), ("no worries", "no problem"), ("no big deal", "it is not important"),
 ("take care", "be well"), ("see you around", "see you later"), ("catch you later", "see you later"),
 ("my bad", "my mistake"), ("my pleasure", "with pleasure"), ("never mind", "it does not matter"),
 ("hang on", "wait a moment"), ("hold on", "wait a moment"), ("hang in there", "do not give up"),
 ("chill out", "calm down"), ("cheer up", "do not be sad"), 
 ("no way", "this cannot be true"), ("you bet", "of course"), ("sure thing", "of course"),
 ("for real", "really"), ("i'm down", "I agree"), ("count me in", "I will join"), ("count me out", "I will not join"),
 ("i'm all ears", "I am listening carefully"), ("all ears", "listening carefully"), ("guess what", "listen to this"), ("as a matter of fact", "in fact"),
 ("to be honest", "honestly"), ("at the end of the day", "in the end"),
 ("so far so good", "everything is good until now"), ("better late than never", "it is better to be late than never to do it"),
 ("easier said than done", "it is easy to say but hard to do"), ("it's up to you", "you decide"),
 ("it is up to you", "you decide"), ("up to you", "you decide"), ("that's the spirit", "well done, keep going"),
 ("you know what", "listen"), 
 ("you guys", "you all"), ("hey guys", "hello friends"), ("what's going on", "what is happening"),
 ("let's go", "let us go"), ("here we go", "let us start"), ("there you go", "here it is"),
 ("i'm good", "I am fine"), ("not bad", "quite good"), ("pretty good", "quite good"),
 
 ("smash that like button", "press the like button"), ("hit the like button", "press the like button"),
 ("hit subscribe", "subscribe"), ("hit the bell", "press the bell"),
 # idioms with fixed form
 ("a piece of cake", "very easy"), ("piece of cake", "very easy"), ("break a leg", "good luck"),
 ("raining cats and dogs", "raining very heavily"), ("under the weather", "a little ill"),
 ("once in a blue moon", "very rarely"), ("the last straw", "the final problem that made me lose patience"),
 ("a blessing in disguise", "a good thing that first seemed bad"), ("the best of both worlds", "all the advantages"),
 ("on the other hand", "however"), ("in the same boat", "in the same situation"), ("on the same page", "in agreement"),
 ("on cloud nine", "very happy"), ("over the moon", "very happy"), ("down in the dumps", "very sad"),
 ("out of the blue", "suddenly"), ("in a nutshell", "in short"), ("in the long run", "in the future"),
 ("by heart", "from memory"), ("on the fence", "undecided"), ("in hot water", "in trouble"),
 ("the elephant in the room", "the big problem that everyone ignores"), ("a dime a dozen", "very common"),
 ("cost an arm and a leg", "be very expensive"), ("costs an arm and a leg", "is very expensive"),
 ("an arm and a leg", "a lot of money"), ("worth every penny", "worth the money"),
 ("on thin ice", "in a risky situation"), ("up in the air", "not decided yet"), ("all of a sudden", "suddenly"),
 ("at the drop of a hat", "immediately"), ("in no time", "very quickly"), ("right away", "immediately"),
 ("time flies", "time passes very quickly"), ("better safe than sorry", "it is better to be careful"),
 ("actions speak louder than words", "what you do matters more than what you say"),
 ("don't judge a book by its cover", "do not judge by appearance"),
 ("practice makes perfect", "practice makes you better"), ("no pain, no gain", "without effort there is no success"),
 ("every cloud has a silver lining", "every bad situation has something good"),
 ("the ball is in your court", "now it is your decision"), ("the ball is in my court", "now it is my decision"),
 ("a couch potato", "a lazy person who watches TV a lot"), ("couch potato", "lazy person who watches TV a lot"),
 ("a night owl", "a person who stays awake late"), ("night owl", "person who stays awake late"),
 ("an early bird", "a person who gets up early"), ("early bird", "person who gets up early"),
 ("the apple of my eye", "the person I love most"), ("a pain in the neck", "very annoying"),
 ("a big deal", "very important"), ("big deal", "important thing"), ("a game changer", "something that changes everything"),
 ("game changer", "thing that changes everything"), ("a no-brainer", "a very easy decision"), ("no-brainer", "very easy decision"),
 ("not my cup of tea", "not what I like"), ("my cup of tea", "what I like"), ("the real deal", "real and very good"),
 ("hands down", "clearly"), ("for ages", "for a very long time"),
 ("in the middle of nowhere", "very far from everything"), ("behind the scenes", "secretly, out of sight"),
 ("left and right", "everywhere"), ("on the go", "very busy and moving"), 
 ("low key", "a little, quietly"), ("lowkey", "a little, quietly"),
 ("high key", "openly"), ("no cap", "honestly"), ("for sure", "certainly"), ("of all time", "in history"),
 ("goes without saying", "is obvious"), ("it goes without saying", "it is obvious"),
 ("long story short", "in short"), ("to make a long story short", "in short"),
 ("the bottom line", "the main point"), ("bottom line", "main point"), ("from scratch", "from the beginning"),
 ("rule of thumb", "general rule"), ("a rule of thumb", "a general rule"),
 ("in a row", "one after another"), ("by the skin of my teeth", "only just"),
 # idioms that start with a verb (the verb keeps its tense)
 ("spill the beans", "tell the secret"), ("let the cat out of the bag", "tell the secret"),
 ("hit the sack", "go to bed"), ("hit the hay", "go to bed"), ("hit the road", "leave"),
 ("hit the books", "study hard"), ("hit the nail on the head", "say exactly the right thing"),
 ("kill two birds with one stone", "do two things at once"), ("cut corners", "do something cheaply and badly"),
 ("call it a day", "stop working for today"), ("call it a night", "stop for tonight"),
 ("pull someone's leg", "joke with someone"), ("pull my leg", "joke with me"), ("pulling my leg", "joking with me"),
 ("pull your leg", "joke with you"), ("bite the bullet", "do the hard thing bravely"),
 ("break the ice", "start a friendly conversation"), ("beat around the bush", "avoid saying something directly"),
 ("cost a fortune", "be very expensive"), ("get out of hand", "become uncontrollable"),
 ("get the hang of", "learn how to do"), ("get cold feet", "become nervous and want to stop"),
 ("give someone a hand", "help someone"), ("give me a hand", "help me"), ("give you a hand", "help you"),
 ("lend a hand", "help"), ("go the extra mile", "do more than expected"),
 ("keep an eye on", "watch carefully"), ("keep in touch", "stay in contact"), ("keep it up", "continue like this"),
 ("keep your chin up", "stay positive"), ("let it go", "forget about it"), ("make ends meet", "earn just enough money to live"),
 ("miss the boat", "miss the chance"), ("see eye to eye", "agree"), ("sit on the fence", "not decide"),
 ("take it easy", "relax"), ("take a rain check", "do it another time"), ("take with a grain of salt", "not fully believe"),
 ("feel blue", "feel sad"), ("feel under the weather", "feel a little ill"), ("burn the midnight oil", "work late at night"),
 ("hang out", "spend time together"), ("hanging out", "spending time together"),
 ("figure out", "understand"), ("find out", "learn"), ("run out of", "have no more"),
 ("give up", "stop trying"), ("pass away", "die"), ("kick the bucket", "die"),
 ("blow my mind", "amaze me"), ("blew my mind", "amazed me"), ("mind blowing", "amazing"), ("mind-blowing", "amazing"),
 ("freak out", "panic"), ("chill out", "relax"), ("show off", "boast"), ("mess up", "make a mistake"),
 ("screw up", "make a mistake"), ("check out", "look at"), ("look forward to", "wait happily for"),
 ("make sense", "be logical"), ("make up your mind", "decide"), ("make up my mind", "decide"),
 ("go viral", "become very popular online"), ("went viral", "became very popular online"),
 ("hit the jackpot", "have great success"),
 ("drive me crazy", "annoy me very much"), ("drives me crazy", "annoys me very much"),
 ("drive you crazy", "annoy you very much"), ("you rock", "you are great"), ("that rocks", "that is great"),
 ("it sucks", "it is bad"), ("that sucks", "that is bad"), ("this sucks", "this is bad"),
 ("i'm broke", "I have no money"), ("we're broke", "we have no money"), ("i'm starving", "I am very hungry"),
 ("i'm dead", "I am laughing a lot"),
]
VERB_FORMS = {  # base: (3rd person, past, -ing)
 "be": ("is", "was", "being"), "go": ("goes", "went", "going"), "get": ("gets", "got", "getting"),
 "hit": ("hits", "hit", "hitting"), "cut": ("cuts", "cut", "cutting"), "let": ("lets", "let", "letting"),
 "cost": ("costs", "cost", "costing"), "bite": ("bites", "bit", "biting"), "break": ("breaks", "broke", "breaking"),
 "beat": ("beats", "beat", "beating"), "give": ("gives", "gave", "giving"), "keep": ("keeps", "kept", "keeping"),
 "lend": ("lends", "lent", "lending"), "make": ("makes", "made", "making"), "see": ("sees", "saw", "seeing"),
 "sit": ("sits", "sat", "sitting"), "take": ("takes", "took", "taking"), "feel": ("feels", "felt", "feeling"),
 "burn": ("burns", "burned", "burning"), "hang": ("hangs", "hung", "hanging"), "find": ("finds", "found", "finding"),
 "run": ("runs", "ran", "running"), "blow": ("blows", "blew", "blowing"), "show": ("shows", "showed", "showing"),
 "drive": ("drives", "drove", "driving"), "tell": ("tells", "told", "telling"), "do": ("does", "did", "doing"),
 "say": ("says", "said", "saying"), "spill": ("spills", "spilled", "spilling"), "pull": ("pulls", "pulled", "pulling"),
 "kill": ("kills", "killed", "killing"), "call": ("calls", "called", "calling"), "miss": ("misses", "missed", "missing"),
 "stop": ("stops", "stopped", "stopping"), "study": ("studies", "studied", "studying"), "leave": ("leaves", "left", "leaving"),
 "become": ("becomes", "became", "becoming"), "help": ("helps", "helped", "helping"), "watch": ("watches", "watched", "watching"),
 "learn": ("learns", "learned", "learning"), "joke": ("jokes", "joked", "joking"), "die": ("dies", "died", "dying"),
 "panic": ("panics", "panicked", "panicking"), "refuse": ("refuses", "refused", "refusing"), "agree": ("agrees", "agreed", "agreeing"),
 "relax": ("relaxes", "relaxed", "relaxing"), "decide": ("decides", "decided", "deciding"), "understand": ("understands", "understood", "understanding"),
 "earn": ("earns", "earned", "earning"), "work": ("works", "worked", "working"), "start": ("starts", "started", "starting"),
 "avoid": ("avoids", "avoided", "avoiding"), "spend": ("spends", "spent", "spending"), "stay": ("stays", "stayed", "staying"),
 "exercise": ("exercises", "exercised", "exercising"), "have": ("has", "had", "having"), "wait": ("waits", "waited", "waiting"),
 "boast": ("boasts", "boasted", "boasting"), "look": ("looks", "looked", "looking"), "amaze": ("amazes", "amazed", "amazing"),
 "annoy": ("annoys", "annoyed", "annoying"), "forget": ("forgets", "forgot", "forgetting"), "continue": ("continues", "continued", "continuing"),
 "pass": ("passes", "passed", "passing"), "kick": ("kicks", "kicked", "kicking"), "freak": ("freaks", "freaked", "freaking"),
 "mess": ("messes", "messed", "messing"), "screw": ("screws", "screwed", "screwing"), "check": ("checks", "checked", "checking"),
 "figure": ("figures", "figured", "figuring"), "turn": ("turns", "turned", "turning"), "lose": ("loses", "lost", "losing"),
 "press": ("presses", "pressed", "pressing"), "smash": ("smashes", "smashed", "smashing"),
}


IDIOMS_MORE = [
 # YouTube talk
 ("link in the description", "the link is under the video"), ("in the description below", "under the video"),
 ("down below", "below"), ("stay tuned", "wait for the next part"), ("without further ado", "let us start"),
 ("let's dive in", "let us start"), ("let's get started", "let us start"), ("let's jump into it", "let us start"),
 ("buckle up", "get ready"), ("sit back and relax", "relax and watch"), ("let me know in the comments", "write to me in the comments"),
 ("what's good", "how are you"), ("that's a wrap", "it is finished"), ("hit that bell icon", "press the bell"),
 # everyday
 ("it's a deal", "agreed"), ("fair enough", "that is reasonable"),
 ("good for you", "I am happy for you"), ("get a grip", "control yourself"), ("get real", "be realistic"),
 ("go for it", "do it"), ("hang tight", "wait"), ("no kidding", "really"),
 ("tell me about it", "I completely agree"), ("no offense", "do not be offended"),
 ("just kidding", "I am joking"), ("i'm kidding", "I am joking"), ("you can say that again", "I completely agree"),
 ("you name it", "anything"), ("your guess is as good as mine", "I do not know either"), ("heads up", "attention"),
 ("fingers crossed", "good luck"), ("keep your fingers crossed", "hope for good luck"),
 ("all set", "ready"), ("good to go", "ready"), ("my treat", "I will pay"), ("it's on me", "I will pay"),
 ("bottoms up", "drink it all"), ("for the record", "to be clear"), ("off the record", "unofficially"),
 ("on the record", "officially"), ("in a pinch", "in a difficult situation"), ("in a jiffy", "very quickly"),
 ("in a flash", "very quickly"), ("all in all", "overall"), ("needless to say", "obviously"),
 ("sooner or later", "someday"), ("more or less", "approximately"), ("so to speak", "in a way"),
 ("that being said", "however"), ("on top of that", "also"), ("so what", "it does not matter"),
 ("pain in the butt", "very annoying"), ("last but not least", "finally, and equally important"),
 ("once and for all", "finally and completely"), ("out of the question", "impossible"),
 ("out of this world", "wonderful"), ("over the top", "too much"), ("run of the mill", "ordinary"),
 ("second to none", "the best"), ("by and large", "mostly"), ("neck and neck", "equal in a race"),
 ("no strings attached", "without conditions"), ("on edge", "nervous"), ("on a roll", "having a lot of success"),
 ("under the radar", "unnoticed"), ("up to speed", "informed about the latest"), ("water under the bridge", "past and forgotten"),
 ("to each their own", "everyone has their own taste"), ("touch and go", "uncertain and dangerous"),
 ("two peas in a pod", "very similar"), ("the tip of the iceberg", "only a small part of a big problem"),
 ("the whole nine yards", "everything"), ("a hot potato", "a difficult, controversial subject"),
 ("back to square one", "back to the beginning"), ("come rain or shine", "whatever happens"),
 ("a change of heart", "a change of mind"), ("devil's advocate", "a person who argues the opposite on purpose"),
 ("easy as pie", "very easy"), ("fit as a fiddle", "very healthy"), ("good riddance", "I am glad that you are gone"),
 ("hit and miss", "sometimes good, sometimes bad"), ("hold your horses", "wait and be patient"),
 ("in over my head", "in a situation too difficult for me"), ("in the nick of time", "just in time"),
 ("it takes two to tango", "both people are responsible"), ("let sleeping dogs lie", "do not disturb a quiet problem"),
 ("level playing field", "fair conditions"), ("light at the end of the tunnel", "hope after a hard time"),
 ("like a fish out of water", "uncomfortable in a new place"), ("live and learn", "we learn from experience"),
 ("look before you leap", "think before you act"), ("money doesn't grow on trees", "money is not easy to get"),
 ("not the sharpest tool in the shed", "not very clever"), ("saved by the bell", "saved at the last moment"),
 ("speak of the devil", "we were just talking about this person"), ("straight from the horse's mouth", "directly from the source"),
 ("take it or leave it", "accept it or do not"), ("the early bird catches the worm", "who starts early succeeds"),
 ("don't put all your eggs in one basket", "do not risk everything on one thing"),
 ("don't count your chickens before they hatch", "do not be sure of success before it happens"),
 ("a taste of your own medicine", "the same bad treatment you gave others"),
 ("break even", "have no profit and no loss"),
 ("cash cow", "a very profitable thing"), ("dirt cheap", "very cheap"), ("a rip-off", "an unfair price"), ("rip-off", "unfair price"),
 ("sell like hot cakes", "sell very quickly"), ("pay through the nose", "pay too much"),
 ("bring home the bacon", "earn money for the family"), ("tighten your belt", "spend less money"),
 ("tighten my belt", "spend less money"), ("make a killing", "earn a lot of money quickly"),
 ("have a blast", "have a lot of fun"), ("have a ball", "have a lot of fun"), ("hit the ceiling", "become very angry"),
 ("hit the roof", "become very angry"), ("go bananas", "become very excited or angry"), ("go all out", "do everything possible"),
 ("bend over backwards", "try very hard"), ("bite off more than you can chew", "try to do too much"),
 ("bark up the wrong tree", "be mistaken"), ("call the shots", "make the decisions"), ("cut to the chase", "come to the main point"),
 ("cry over spilled milk", "be sad about something that cannot change"), ("drop the ball", "fail"),
 ("face the music", "accept the punishment"), ("get your act together", "organize yourself"),
 ("give it a shot", "try it"), ("jump on the bandwagon", "join what is popular"), ("jump the gun", "do something too early"),
 ("know the ropes", "know how things work"), ("play it by ear", "decide step by step"), ("pull yourself together", "calm down"),
 ("put your foot in your mouth", "say something embarrassing"), ("read between the lines", "understand the hidden meaning"),
 ("rock the boat", "cause trouble"), ("sit tight", "wait patiently"), ("sleep like a baby", "sleep very well"),
 ("sleep like a log", "sleep very well"), ("steal the show", "be the most impressive"), ("take the plunge", "make a big decision and do it"),
 ("throw in the towel", "stop trying"), ("tie the knot", "get married"), ("wrap it up", "finish"),
 ("add insult to injury", "make a bad situation even worse"),
 ("crack the code", "find the solution"), ("cost a pretty penny", "be very expensive"), ("make it big", "become very successful"),
 ("hit it off", "become friends quickly"), ("hit rock bottom", "reach the worst point"), ("shoot the breeze", "chat"),
 ("kill time", "pass the time"), ("lose your temper", "become very angry"), ("lose my temper", "become very angry"),
 ("out of the woods", "out of danger"), ("a long shot", "a very small chance"), ("a close call", "a narrow escape"),
 ("a wake-up call", "a warning that makes you change"), ("a golden opportunity", "a perfect chance"),
 ("a slap on the wrist", "a very light punishment"), ("a steep learning curve", "something hard to learn at first"),
 ("the black sheep", "the person who is different from the family"), ("the lion's share", "the biggest part"),
 ("the silver lining", "the good side"), ("the writing on the wall", "a clear sign of what will happen"),
 ("white lie", "small harmless lie"), ("a red flag", "a warning sign"), ("red flag", "warning sign"),
 ("on the edge of my seat", "very excited and waiting"),
 ("take part in", "join"), ("take place", "happen"),
 ("come across", "discover"), ("run into", "meet"), ("bump into", "meet"), ("give the cold shoulder", "ignore someone on purpose"), ("red-handed", "while doing something wrong"),
 ("lose his temper", "become very angry"), ("lose her temper", "become very angry"), ("lose their temper", "become very angry"), ("come up with", "invent"), ("look up to", "respect"),
 ("put up with", "tolerate"), ("get along with", "have a good relationship with"), ("make fun of", "laugh at"),
 ("fall for", "fall in love with"), ("break up with", "end the relationship with"),
 ("let down", "disappoint"), ("fed up with", "tired of"),
 ("show up", "arrive"), ("carry on", "continue"),
 ("call off", "cancel"), ("put off", "postpone"),
 ("sign up for", "register for"),
]
IDIOMS += IDIOMS_MORE
VERB_FORMS.update({
 "add": ("adds", "added", "adding"), "try": ("tries", "tried", "trying"), "come": ("comes", "came", "coming"),
 "know": ("knows", "knew", "knowing"), "play": ("plays", "played", "playing"), "put": ("puts", "put", "putting"),
 "read": ("reads", "read", "reading"), "sleep": ("sleeps", "slept", "sleeping"), "steal": ("steals", "stole", "stealing"),
 "throw": ("throws", "threw", "throwing"), "tie": ("ties", "tied", "tying"), "jump": ("jumps", "jumped", "jumping"),
 "sell": ("sells", "sold", "selling"), "pay": ("pays", "paid", "paying"), "bring": ("brings", "brought", "bringing"),
 "tighten": ("tightens", "tightened", "tightening"), "crack": ("cracks", "cracked", "cracking"), "bend": ("bends", "bent", "bending"),
 "bark": ("barks", "barked", "barking"), "rock": ("rocks", "rocked", "rocking"), "wrap": ("wraps", "wrapped", "wrapping"),
 "sit": ("sits", "sat", "sitting"), "shoot": ("shoots", "shot", "shooting"), "lose": ("loses", "lost", "losing"),
 "fall": ("falls", "fell", "falling"), "pick": ("picks", "picked", "picking"), "bump": ("bumps", "bumped", "bumping"),
 "fed": ("fed", "fed", "fed"), "show": ("shows", "showed", "showing"), "end": ("ends", "ended", "ending"),
 "wind": ("winds", "wound", "winding"), "carry": ("carries", "carried", "carrying"), "sign": ("signs", "signed", "signing"),
 "log": ("logs", "logged", "logging"), "back": ("backs", "backed", "backing"), "set": ("sets", "set", "setting"),
 "kill": ("kills", "killed", "killing"), "catch": ("catches", "caught", "catching"), "cost": ("costs", "cost", "costing"),
 "hold": ("holds", "held", "holding"), "bite": ("bites", "bit", "biting"), "run": ("runs", "ran", "running"),
})


IDIOMS_3 = [
 # feelings and people
 ("over the hill", "too old"), ("a chip on your shoulder", "an old anger"), ("cold feet", "nervousness before something big"),
 ("butterflies in my stomach", "nervous excitement"), ("butterflies in your stomach", "nervous excitement"),
 ("on pins and needles", "very nervous"), ("down to earth", "simple and practical"), ("full of himself", "too proud of himself"),
 ("full of herself", "too proud of herself"), ("a good egg", "a good person"), ("a tough cookie", "a strong person"),
 ("a smart cookie", "a clever person"), ("a social butterfly", "a very sociable person"), ("a wet blanket", "a person who spoils the fun"),
 ("party pooper", "person who spoils the fun"), ("a know-it-all", "a person who thinks he knows everything"),
 ("a busy bee", "a hard-working person"), ("a cold fish", "an unfriendly person"), ("a dark horse", "a person with surprising talent"),
 ("a lone wolf", "a person who likes to be alone"), ("a big shot", "an important person"), ("a big cheese", "an important person"),
 ("the new kid on the block", "the newcomer"), ("a backseat driver", "a person who gives unwanted advice"),
 ("a copycat", "a person who copies others"), ("a scaredy-cat", "a cowardly person"), ("a bookworm", "a person who loves reading"),
 ("a man of his word", "a man who keeps his promises"), ("a woman of her word", "a woman who keeps her promises"),
 ("heart of gold", "very kind heart"), ("a heart of stone", "no compassion"), ("bad blood", "old hatred"),
 ("my better half", "my wife or husband"), ("on the rocks", "in serious trouble"), ("head over heels", "deeply in love"),
 ("love at first sight", "love from the first moment"), ("pop the question", "propose marriage"),
 ("puppy love", "young love"), ("a match made in heaven", "a perfect couple"),
 ("at each other's throats", "fighting angrily"), ("bury the hatchet", "make peace"), ("clear the air", "solve a misunderstanding"),
 ("get on my nerves", "annoy me"), ("gets on my nerves", "annoys me"), ("get on your nerves", "annoy you"),
 ("drive someone up the wall", "annoy someone very much"), ("drives me up the wall", "annoys me very much"),
 ("pet peeve", "thing that always annoys me"), ("see red", "become very angry"), ("blow off steam", "release anger"),
 ("let off steam", "release stress"), ("fly off the handle", "become very angry suddenly"), ("lose it", "lose control"),
 ("bent out of shape", "very upset"), ("a sore loser", "a person who gets angry after losing"),
 ("keep a straight face", "not laugh"), ("crack up", "laugh a lot"), ("cracked up", "laughed a lot"), ("in stitches", "laughing a lot"),
 ("laugh my head off", "laugh very much"), ("cry my eyes out", "cry very much"), ("a lump in my throat", "strong emotion"),
 ("on top of the world", "very happy"), ("walking on air", "very happy"), ("tickled pink", "very pleased"),
 ("happy as a clam", "very happy"), ("grin from ear to ear", "smile widely"), ("down in the mouth", "sad"),
 ("heavy heart", "sadness"), ("at a loss for words", "unable to speak from surprise"), 
 ("scared to death", "very scared"), ("scared stiff", "very scared"), ("jump out of my skin", "become very frightened"),
 ("make my blood boil", "make me very angry"), ("makes my blood boil", "makes me very angry"),
 ("bite my tongue", "stay silent"), ("bite your tongue", "stay silent"), ("bite his tongue", "stay silent"),
 # health and body
 ("as right as rain", "completely healthy"), ("back on my feet", "healthy again"), ("back on his feet", "healthy again"),
 ("a clean bill of health", "a report that you are healthy"), ("black and blue", "full of bruises"),
 ("dead tired", "very tired"), ("dog tired", "very tired"), 
 ("out of breath", "breathing hard"), ("catch my breath", "rest a little"),
 ("catch your breath", "rest a little"), ("a frog in my throat", "a hoarse voice"), ("sick as a dog", "very ill"),
 ("on the mend", "getting better"), ("splitting headache", "very bad headache"),
 # time
 ("around the clock", "all day and night"), ("round the clock", "all day and night"), ("at the eleventh hour", "at the last moment"),
 ("in the blink of an eye", "very quickly"), ("call it quits", "stop"), ("from dawn till dusk", "all day"),
 ("high time", "really the right time"), ("in broad daylight", "openly in the day"), ("in the meantime", "meanwhile"),
 ("on the dot", "exactly on time"),
 ("in the long term", "in the future"), ("in the short term", "for now"),
 ("once upon a time", "long ago"), ("for the time being", "for now"), ("time is money", "time is valuable"),
 ("a race against time", "a hurry to finish"), ("the big day", "the important day"), ("day in, day out", "every day"),
 ("every now and then", "sometimes"), ("every now and again", "sometimes"), ("every so often", "sometimes"),
 ("now and then", "sometimes"), ("from time to time", "sometimes"), ("in the old days", "in the past"),
 ("back in the day", "in the past"), ("ahead of time", "early"), ("behind schedule", "late"), ("ahead of schedule", "early"),
 ("at the crack of dawn", "very early in the morning"),
 ("the crack of dawn", "very early morning"), ("the small hours", "the late night"), ("burning daylight", "wasting time"),
 # money and work
 ("break the bank", "cost too much"), ("a penny for your thoughts", "what are you thinking"), ("money talks", "money gives power"),
 ("living paycheck to paycheck", "spending all salary every month"), ("from rags to riches", "from poor to rich"),
 ("rags to riches", "poor to rich"), ("rolling in money", "very rich"), ("rolling in it", "very rich"), 
 ("strapped for cash", "short of money"), ("short on cash", "short of money"), ("on a shoestring budget", "with very little money"), ("on a shoestring", "with very little money"),
 ("on a budget", "with limited money"), ("a pretty penny", "a lot of money"), ("for peanuts", "for very little money"),
 ("ballpark figure", "rough number"), ("a ballpark figure", "a rough number"),
 ("in the ballpark", "approximately right"), ("back to the drawing board", "start planning again"),
 ("think outside the box", "think creatively"), ("thinking outside the box", "thinking creatively"),
 ("get the ball rolling", "start"), ("got the ball rolling", "started"), ("touch base", "contact briefly"),
 ("touch base with", "contact"), ("keep me in the loop", "keep me informed"), ("in the loop", "informed"), ("out of the loop", "not informed"),
 ("on the back burner", "postponed"), ("the ball is rolling", "it has started"), ("learn the ropes", "learn the basics"),
 ("show someone the ropes", "teach someone the basics"), ("hands-on", "practical"), ("a team player", "a person who works well in a team"),
 ("pull your weight", "do your fair share"), ("pull his weight", "do his fair share"), ("slack off", "work lazily"),
 ("work your fingers to the bone", "work very hard"), ("work like a dog", "work very hard"), ("climb the ladder", "get promoted"),
 ("get the sack", "be fired"), ("got the sack", "was fired"), ("get fired", "lose the job"), ("got fired", "lost the job"),
 ("dead end job", "job with no future"), ("dead-end job", "job with no future"), ("nine to five", "regular office hours"),
 ("9 to 5", "regular office hours"), ("the daily grind", "the boring daily work"), ("burn out", "become exhausted"),
 ("burned out", "exhausted"), ("burnt out", "exhausted"), ("my two cents", "my opinion"), ("two cents", "opinion"),
 ("by the book", "following the rules exactly"), ("cut a deal", "make an agreement"), ("seal the deal", "complete the agreement"),
 ("sealed the deal", "completed the agreement"), ("close the deal", "complete the agreement"), ("win-win", "good for both sides"),
 ("a win-win", "good for both sides"), ("free of charge", "free"), ("for free", "free"),
 ("bang for your buck", "value for money"), ("bang for the buck", "value for money"),
 # problems and situations
 ("a can of worms", "a complicated problem"), ("open a can of worms", "create a complicated problem"),
 ("between a rock and a hard place", "in a very difficult choice"), ("caught between a rock and a hard place", "in a very difficult choice"),
 ("up the creek", "in trouble"), ("in deep water", "in serious trouble"), ("in a jam", "in trouble"), ("in a fix", "in trouble"),
 ("in a tight spot", "in a difficult situation"), ("in a bind", "in a difficult situation"), ("a vicious circle", "a repeating bad situation"),
 ("a catch-22", "an impossible situation"), ("catch-22", "impossible situation"), ("a double-edged sword", "something good and bad at once"),
 ("a necessary evil", "something bad but needed"), ("the last resort", "the final option"), ("as a last resort", "as the final option"),
 ("a recipe for disaster", "a sure way to failure"), ("the straw that broke the camel's back", "the final problem that caused failure"),
 ("go downhill", "become worse"), ("went downhill", "became worse"), ("going downhill", "becoming worse"),
 ("go south", "go wrong"), ("went south", "went wrong"), ("go sideways", "go wrong"), ("went sideways", "went wrong"),
 ("go belly up", "go bankrupt"), ("went belly up", "went bankrupt"), ("fall apart", "collapse"), ("fell apart", "collapsed"),
 ("fall through", "fail to happen"), ("fell through", "failed to happen"), 
 ("hit a wall", "become stuck"), ("hit a dead end", "become stuck"), ("back against the wall", "in a desperate situation"),
 ("the calm before the storm", "the quiet time before trouble"), ("all hell broke loose", "there was total chaos"),
 ("a storm in a teacup", "a big fuss about nothing"), ("make a mountain out of a molehill", "make a small problem seem big"),
 ("making a mountain out of a molehill", "making a small problem seem big"), ("blow it out of proportion", "exaggerate it"),
 ("blow things out of proportion", "exaggerate things"), ("no big whoop", "not important"), ("not rocket science", "not difficult"),
 ("it's not rocket science", "it is not difficult"), 
 ("child's play", "very easy"), ("a walk in the park", "very easy"), ("walk in the park", "very easy"), ("plain sailing", "easy"),
 ("smooth sailing", "easy"), ("like taking candy from a baby", "very easy"),
 ("an uphill battle", "a very hard struggle"), ("uphill battle", "hard struggle"), ("a tall order", "a difficult task"),
 ("no picnic", "not easy"), 
 # success, failure, effort
 ("hit the ground running", "start very quickly and well"), ("off to a flying start", "started very well"),
 ("get off on the wrong foot", "start badly"), ("got off on the wrong foot", "started badly"), ("get off on the right foot", "start well"),
 ("pass with flying colors", "pass very successfully"), ("passed with flying colors", "passed very successfully"),
 ("with flying colors", "very successfully"), ("make the grade", "be good enough"), ("cut the mustard", "be good enough"),
 ("up to scratch", "good enough"), ("up to par", "good enough"), ("below par", "below the normal level"),
 ("not up to scratch", "not good enough"), ("hit the mark", "be exactly right"), ("miss the mark", "fail"), ("missed the mark", "failed"),
 ("crash and burn", "fail completely"),
 ("crashed and burned", "failed completely"), ("fall flat", "fail"), ("fell flat", "failed"), ("fall short", "not be enough"),
 ("fell short", "was not enough"), ("come up short", "not succeed"), ("came up short", "did not succeed"),
 ("give it your all", "try your hardest"), ("gave it my all", "tried my hardest"), ("give it 100 percent", "try your hardest"),
 ("go the distance", "continue to the end"), ("stick it out", "continue to the end"), 
 ("keep at it", "continue trying"), ("keep going", "continue"), ("push through", "continue despite difficulty"),
 ("bounce back", "recover"), ("bounced back", "recovered"), ("turn the tables", "reverse the situation"),
 ("turned the tables", "reversed the situation"), ("turn the corner", "start to improve"), ("turned the corner", "started to improve"),
 ("make a comeback", "return successfully"), ("made a comeback", "returned successfully"), ("against all odds", "despite great difficulty"),
 ("beat the odds", "succeed despite difficulty"), ("beat the system", "find a clever way around the rules"),
 ("the sky's the limit", "there is no limit"), ("the sky is the limit", "there is no limit"), ("reach for the stars", "aim very high"),
 ("go places", "become successful"), ("going places", "becoming successful"), ("on the right track", "doing it correctly"),
 ("on the wrong track", "doing it wrongly"), ("make headway", "make progress"), ("made headway", "made progress"),
 ("by leaps and bounds", "very quickly"), ("leaps and bounds", "very quickly"), ("step by step", "gradually"),
 ("little by little", "gradually"), ("bit by bit", "gradually"), ("slowly but surely", "slowly and steadily"),
 # talk and opinions
 ("speak your mind", "say what you think"), ("spoke his mind", "said what he thought"), ("get to the point", "say the main thing"),
 ("beside the point", "not important"), ("to the point", "directly relevant"), ("in other words", "that is"),
 ("talk someone into", "persuade someone to do"), ("talked me into", "persuaded me to do"), ("talk someone out of", "persuade someone not to"),
 ("talk behind someone's back", "speak badly about someone secretly"), ("behind my back", "secretly"), ("behind his back", "secretly"),
 ("behind her back", "secretly"), ("behind your back", "secretly"), ("word of mouth", "people telling others"),
 ("a little bird told me", "someone secretly told me"), ("the grapevine", "rumors"), ("heard it through the grapevine", "heard it as a rumor"),
 ("hear it through the grapevine", "hear it as a rumor"), ("rumor has it", "people say"), ("word on the street", "people say"),
 ("take my word for it", "believe me"), ("take my word", "believe me"), ("you have my word", "I promise"),
 ("cross my heart", "I promise"), ("mum's the word", "keep it secret"), ("keep it under wraps", "keep it secret"),
 ("under wraps", "secret"), ("zip it", "be quiet"), ("button it", "be quiet"), ("hold your tongue", "be quiet"),
 ("get the message", "understand"), ("got the message", "understood"), ("get the picture", "understand"),
 ("get the gist", "understand the main idea"), ("got the gist", "understood the main idea"), ("the gist", "the main idea"),
 ("it rings a bell", "it seems familiar"), ("ring a bell", "seem familiar"), ("rings a bell", "seems familiar"),
 ("on the tip of my tongue", "almost remembered"), ("slip my mind", "be forgotten"), ("slipped my mind", "was forgotten"),
 ("it slipped my mind", "I forgot it"), ("lose my train of thought", "forget what I was saying"),
 ("lost my train of thought", "forgot what I was saying"), ("off the top of my head", "without checking"),
 ("rack my brain", "think very hard"), ("racking my brain", "thinking very hard"), ("use your head", "think"),
 ("put two and two together", "understand from the facts"), ("figure it out", "understand it"),
 ("make heads or tails of", "understand"), ("can't make heads or tails of", "cannot understand"),
 ("it's all Greek to me", "I do not understand it at all"), ("all Greek to me", "completely incomprehensible to me"),
 ("over my head", "too difficult for me to understand"), ("went over my head", "was too difficult for me to understand"),
 ("the long and short of it", "the main point"), ("to put it simply", "simply"),
 ("for what it's worth", "if it helps"), ("if you ask me", "in my opinion"), ("as far as I'm concerned", "in my opinion"),
 ("as far as I know", "to my knowledge"), ("in my book", "in my opinion"), ("to tell you the truth", "honestly"),
 ("truth be told", "honestly"), ("let's face it", "we must accept that"), ("face it", "accept it"),
 ("make no mistake", "be sure"), ("no doubt about it", "certainly"), ("without a doubt", "certainly"),
 ("beyond a shadow of a doubt", "certainly"), 
 # misc everyday
 ("dead serious", "completely serious"), ("dead wrong", "completely wrong"), ("dead right", "completely right"),
 ("brand new", "completely new"), ("spick and span", "very clean"), ("a breath of fresh air", "something new and pleasant"),
 ("the talk of the town", "what everyone is talking about"), ("the icing on the cake", "an extra good thing"),
 ("icing on the cake", "an extra good thing"), ("the cherry on top", "an extra good thing"), ("cherry on top", "extra good thing"),
 ("the cream of the crop", "the best"), ("top notch", "excellent"), ("top-notch", "excellent"), 
 ("world-class", "excellent"), ("state of the art", "most modern"), ("state-of-the-art", "most modern"),
 ("cutting edge", "most advanced"), ("cutting-edge", "most advanced"), ("old school", "old-fashioned"), ("old-school", "old-fashioned"),
 ("out of date", "old-fashioned"), ("up to date", "modern"), ("all the rage", "very fashionable"), ("in vogue", "fashionable"),
 ("ten a penny", "very common"), ("one of a kind", "unique"), ("one in a million", "very special"),
 ("larger than life", "very impressive"), ("the real McCoy", "the real thing"), ("a far cry from", "very different from"),
 ("apples and oranges", "two completely different things"), ("same old, same old", "nothing new"), ("same old", "nothing new"),
 ("par for the course", "normal"), ("run-of-the-mill", "ordinary"), ("nothing to write home about", "nothing special"),
 ("not all it's cracked up to be", "not as good as people say"), ("not my thing", "not what I like"),
 ("right up my alley", "exactly what I like"), ("up my alley", "what I like"), ("to die for", "excellent"),
 ("finger-licking good", "very delicious"), ("mouth-watering", "very delicious"), ("eat like a bird", "eat very little"),
 ("eat like a horse", "eat a lot"), ("eats like a horse", "eats a lot"), ("pig out", "eat too much"), ("pigged out", "ate too much"),
 ("grab a bite", "eat something quickly"), ("a bite to eat", "something to eat"), 
 ("make yourself at home", "be comfortable here"), ("the more the merrier", "everyone is welcome"), ("help yourself", "take what you want"),
 ("after you", "you go first"), ("be my guest", "please, go ahead"), ("long time no talk", "we have not talked for a long time"),
 ("what's new", "what is happening in your life"), ("what's cooking", "what is happening"), ("what have you been up to", "what have you been doing"),
 ("how have you been", "how are you"), ("so long", "goodbye"), ("see ya", "goodbye"), ("peace out", "goodbye"),
 ("take it slow", "do it slowly"), ("easy does it", "carefully"), ("watch your step", "be careful"), ("watch out", "be careful"),
 ("look out", "be careful"), ("heads-up", "warning"), ("you've got this", "you can do it"), ("you got this", "you can do it"),
 ("knock 'em dead", "good luck"), ("knock them dead", "good luck"), ("best of luck", "good luck"), ("good call", "good decision"),
 ("nice one", "well done"), ("way to go", "well done"), ("good job", "well done"), ("props to", "respect to"),
 ("hats off to", "respect to"), ("kudos to", "praise to"), ("shout out to", "greetings and thanks to"), ("shoutout to", "greetings and thanks to"),
 
 ("vibe check", "mood check"), ("good vibes", "positive feeling"), ("bad vibes", "negative feeling"), ("vibes", "atmosphere"),
 ("spill the tea", "tell the gossip"), ("ghosted", "stopped answering suddenly"), ("ghost me", "stop answering me suddenly"),
 ("sus", "suspicious"), ("cringe", "embarrassing"), ("cringy", "embarrassing"),
 
 ("big mood", "I feel the same"), ("same here", "me too"), ("me neither", "neither do I"), ("you do you", "do what you like"),
 ("on point", "perfect"), ("on fleek", "perfect"), ("it hits different", "it feels special"), ("hits different", "feels special"),
 ("main character energy", "acting like the most important person"), ("touch grass", "go outside and relax"),
 ("living rent free in my head", "constantly in my thoughts"),
]
IDIOMS += IDIOMS_3

def _regular(v):
    s3 = v + "es" if v.endswith(("s", "sh", "ch", "x", "o")) else (v[:-1] + "ies" if v[-1] == "y" and v[-2] not in "aeiou" else v + "s")
    past = v + "d" if v.endswith("e") else (v[:-1] + "ied" if v[-1] == "y" and v[-2] not in "aeiou" else v + "ed")
    ing = v[:-1] + "ing" if v.endswith("e") and not v.endswith("ee") else v + "ing"
    return (s3, past, ing)
for _v in ("laugh tolerate join respect invent disappoint cancel postpone support arrive prepare finish register enter defend "
           "fail reach chat accept organize control calm hope happen ignore discover treat use drop face").split():
    VERB_FORMS.setdefault(_v, _regular(_v))
VERB_FORMS.update({"drop": ("drops", "dropped", "dropping"), "chat": ("chats", "chatted", "chatting"),
                   "meet": ("meets", "met", "meeting"), "think": ("thinks", "thought", "thinking"),
                   "drink": ("drinks", "drank", "drinking"), "discover": _regular("discover")})

for _v in ("propose release smile stay rest start contact solve collapse recover reverse return succeed aim persuade exaggerate "
           "pop bury clear crack laugh cry grin jump climb seal close open push bounce reach talk zip button rack use pig grab watch look "
           "knock spill ghost slack touch annoy realize remember protect promise trust praise respect help suffer improve "
           "listen wait want move shout gossip complain rush hurry share search order").split():
    VERB_FORMS.setdefault(_v, _regular(_v))
VERB_FORMS.update({
 "fly": ("flies", "flew", "flying"), "stick": ("sticks", "stuck", "sticking"), "speak": ("speaks", "spoke", "speaking"),
 "hear": ("hears", "heard", "hearing"), "eat": ("eats", "ate", "eating"), "teach": ("teaches", "taught", "teaching"),
 "pop": ("pops", "popped", "popping"), "zip": ("zips", "zipped", "zipping"), "grin": ("grins", "grinned", "grinning"),
 "pig": ("pigs", "pigged", "pigging"), "grab": ("grabs", "grabbed", "grabbing"), "rack": ("racks", "racked", "racking"),
 "spill": ("spills", "spilled", "spilling"), "win": ("wins", "won", "winning"), "begin": ("begins", "began", "beginning"),
 "swim": ("swims", "swam", "swimming"), "forgive": ("forgives", "forgave", "forgiving"), "get": ("gets", "got", "getting"),
 "ride": ("rides", "rode", "riding"), "build": ("builds", "built", "building"), "fight": ("fights", "fought", "fighting"),
 "buy": ("buys", "bought", "buying"), "send": ("sends", "sent", "sending"), "draw": ("draws", "drew", "drawing"),
 "wear": ("wears", "wore", "wearing"), "swear": ("swears", "swore", "swearing"), "write": ("writes", "wrote", "writing"),
})
AMBIG = {"hit", "cut", "put", "set", "let", "read", "cost", "shot", "beat"}     # same word for base and past

# "cool" as slang for "great" -- but not the weather or a cool drink
_COOL_NOT = r"(?!\s+(?:today|outside|in here|in the|air|breeze|water|down|off|weather|night|evening|morning|room|drink|summer|autumn|fall|wind|temperature|and dry|and fresh|place to sit))"
def cool_to_great(t):
    t = re.sub(r"\b(the) coolest\b", r"\1 best", t, flags=re.I)
    t = re.sub(r"\b((?:that|this|it|he|she|they|you|we|which|what)(?:'s|'re|'ve| is| are| was| were| looks?| sounds?| feels?| seems?)"
               r"(?: (?:so|very|really|pretty|super|too|quite|totally|absolutely|incredibly|how))?) cool\b" + _COOL_NOT,
               r"\1 great", t, flags=re.I)
    t = re.sub(r"\b(so|very|really|pretty|super|how|too|totally|absolutely|incredibly) cool\b" + _COOL_NOT, r"\1 great", t, flags=re.I)
    t = re.sub(r"\b(a|an|the|my|this|that|some|your|our|his|her|their|really|very|so) cool "
               r"(guy|girl|dude|person|man|woman|kid|friend|idea|thing|video|game|app|car|phone|song|movie|trick|feature|job|story|party|name|look|design|toy|gadget|device|tool|channel|team|teacher|stuff|trick|tip|way|project|place)\b",
               r"\1 great \2", t, flags=re.I)
    t = re.sub(r"(^|[.!?]\s+)cool(?=\s*[.!?,]|\s*$)", lambda m: m.group(1) + "Great", t, flags=re.I)
    t = re.sub(r"(?<=[,;]\s)cool(?=\s*[.!?]|\s*$)", "great", t, flags=re.I)
    return t

def _idiom_regex():
    pats = []
    for en, plain in IDIOMS:
        w = en.split(" ", 1)
        en_esc = re.escape(en).replace("'", "['’]").replace(r"\ ", r"\s+")
        if w[0] in VERB_FORMS and len(w) == 2:
            s3, past, ing = VERB_FORMS[w[0]]
            rest = re.escape(w[1]).replace("'", "['’]").replace(r"\ ", r"\s+")
            forms = sorted({w[0], s3, past, ing}, key=len, reverse=True)
            pats.append((re.compile(r"\b(" + "|".join(map(re.escape, forms)) + r")\s+" + rest + r"\b", re.I), en, plain))
        else:
            pats.append((re.compile(r"(?<![\w'’])" + en_esc + r"(?![\w'’])", re.I), en, plain))
    pats.sort(key=lambda p: -len(p[1]))          # longest idiom first
    return pats
IDIOM_RE = _idiom_regex()

def _idiom_key(en):
    """A word that must appear in the sentence for this idiom to match (cheap check before the regex)."""
    w = en.lower().replace("’", "'").split()
    if w and w[0] in VERB_FORMS and len(w) > 1:
        w = w[1:]                                   # the verb changes form (hit/hits/hitting): skip it
    return max(w, key=len) if w else ""
IDIOM_KEYS = [_idiom_key(en) for _, en, _ in IDIOM_RE]

# ---------------------------------------------------------------- idioms of other languages (ru, es, pt, ja)
# Each idiom becomes its plain meaning in the same language, so both the AI and Google translate the MEANING.
# Exclamations and swearing become the Uzbek reaction straight away (like the English ones).
# Patterns are regular expressions; \1 in a meaning repeats the matched ending.
FOREIGN_IDIOMS = {
"ar": [
 (r"على راسي|على رأسي|على عيني وراسي|على عيني", "بكل سرور"), (r"في المشمش|بالمشمش|لما يشيب الغراب", "أبدا"),
 (r"يا ريت", "أتمنى"), (r"معلش|معليش", "لا بأس"), (r"ولا يهمك", "لا تقلق"), (r"مش مشكلة|مو مشكلة", "لا مشكلة"),
 (r"على كيفك", "كما تريد"), (r"زي الفل", "ممتاز"), (r"يا حرام", "مسكين"), (r"خفيف الدم|دمه خفيف|دمها خفيف", "مضحك ولطيف"),
 (r"ثقيل الدم|دمه ثقيل|دمه تقيل|دمها تقيل", "مزعج جدا"), (r"على أحر من الجمر", "ينتظر بشوق شديد"),
 (r"كلام فاضي", "كلام بلا معنى"), (r"يضحك على الذقون", "يخدع الناس"), (r"بيضحك علي|يضحك علي", "يخدعني"),
 (r"قلبه أبيض|قلبه ابيض", "طيب القلب"), (r"إيده طويلة|يده طويلة", "يسرق"), (r"عينه فارغة", "طماع"),
 (r"راسه ناشف|رأسه يابس|راسه يابس", "عنيد"), (r"ضرب عصفورين بحجر واحد|عصفورين بحجر", "حقق هدفين في وقت واحد"),
 (r"في غمضة عين|في لمح البصر|في رمشة عين", "بسرعة كبيرة"), (r"بين ليلة وضحاها", "بسرعة كبيرة"),
 (r"على قدم وساق", "بنشاط كبير"), (r"يصطاد في الماء العكر", "يستغل المشاكل"),
 (r"القشة التي قصمت ظهر البعير", "المشكلة الأخيرة التي أفقدت الصبر"), (r"سبق السيف العذل", "فات الأوان"),
 (r"رجع بخفي حنين|عاد بخفي حنين", "عاد بلا نتيجة"), (r"حبر على ورق", "بلا تنفيذ"),
 (r"زي القط والفار|مثل القط والفأر|مثل الكلب والقط", "يتشاجران دائما"), (r"سمن على عسل", "على وفاق تام"),
 (r"ما تاخدش في بالك|لا تاخذ في بالك", "لا تهتم"), (r"خليها على الله", "نترك الأمر لله"),
 (r"يا جماعة|يا شباب|يا جماعه", "يا أصدقاء"), (r"إيش|ايش|شو", "ماذا"), (r"ليش|ليه", "لماذا"), (r"وين|فين", "أين"),
 (r"هلق|هلأ|دلوقتي|دلوقت|الحين|هسه", "الآن"), (r"كتير|واجد|وايد|ياسر", "كثيرا"), (r"كويس|منيح|زين", "جيد"),
 (r"عايز|عاوز|بدي|ابغى|أبغى|ودي", "أريد"), (r"بدك|تبغى|عايزه|عاوزه", "تريد"), (r"مش|مو|موب", "ليس"),
 (r"إزيك|ازيك|كيفك|شلونك|شخبارك", "كيف حالك"), (r"حبيبي|حبيبتي", "عزيزي"), (r"يا عم", "يا صديقي"),
 (r"فلوس|مصاري|بيزات", "مال"), (r"عربية", "سيارة"), (r"زعلان", "حزين وغاضب"), (r"مبسوط|فرحان", "سعيد"),
 (r"تعبان", "متعب"), (r"جوعان", "جائع"), (r"بردان", "أشعر بالبرد"), (r"زهقت|طفشت|مليت", "مللت"),
 (r"على الفاضي|عالفاضي", "بلا فائدة"), (r"من زمان", "منذ وقت طويل"), (r"مش فاهم|مو فاهم", "لا أفهم"),
 (r"على طول", "مباشرة"), (r"بالظبط|بالضبط", "تماما"), (r"خلاص كده", "انتهى الأمر"),
 (r"يا عيني عليك", "أحسنت"), (r"تسلم إيدك|تسلم ايدك|تسلم يدك", "شكرا جزيلا"), (r"يعطيك العافية", "شكرا على جهدك"),
 (r"الله يعطيك العافية", "شكرا على جهدك"), (r"نورت", "أهلا بك"), (r"مبروك", "تهانينا"), (r"ألف مبروك|الف مبروك", "تهانينا"),
 (r"صباح الفل|صباح الورد", "صباح الخير"), (r"على راحتك", "كما تريد"), (r"وجع راس|صداع راس", "مشكلة مزعجة"),
],
"ru": [
 (r"проще простого", "очень легко"), (r"раз плюнуть", "очень легко"), (r"проще пареной репы", "очень легко"),
 (r"как два пальца об асфальт", "очень легко"), (r"веша(\w*) лапшу на уши", r"обманыва\1"),
 (r"мороч(\w*) голову", "запутывает"), (r"водить за нос", "обманывать"), (r"вод\w* за нос", "обманывает"),
 (r"бить баклуши", "бездельничать"), (r"валять дурака", "бездельничать"), (r"валяет дурака", "бездельничает"),
 (r"сид\w* сложа руки", "ничего не делает"), (r"палец о палец не удари\w*", "ничего не сделал"),
 (r"пальцем не пошевели\w*", "ничего не сделал"), (r"когда рак на горе свистнет", "никогда"),
 (r"после дождичка в четверг", "никогда"), (r"ни пуха,? ни пера", "удачи"),
 (r"до лампочки", "всё равно"), (r"по барабану", "всё равно"), (r"пофиг", "всё равно"), (r"фиг с ним", "ладно, неважно"),
 (r"не в своей тарелке", "неловко"), (r"руки не доходят", "нет времени"), (r"руки чешутся", "очень хочется"),
 (r"душа в душу", "очень дружно"), (r"как кошка с собакой", "постоянно ссорятся"),
 (r"водой не разольёшь", "очень близкие друзья"), (r"водой не разольешь", "очень близкие друзья"),
 (r"кот наплакал", "очень мало"), (r"капля в море", "очень мало"), (r"куры не клюют", "очень много"),
 (r"пруд пруди", "очень много"), (r"как сельдей в бочке", "очень тесно"), (r"яблоку негде упасть", "очень много людей"),
 (r"на краю света", "очень далеко"), (r"у ч[её]рта на куличках", "очень далеко"), (r"рукой подать", "очень близко"),
 (r"в двух шагах", "очень близко"), (r"сломя голову", "очень быстро"), (r"со всех ног", "очень быстро"),
 (r"в мгновение ока", "мгновенно"), (r"ни свет ни заря", "очень рано"),
 (r"бросать слова на ветер", "давать пустые обещания"), (r"слова на ветер", "пустые слова"),
 (r"держ\w* язык за зубами", "молчи"), (r"язык без костей", "очень болтливый"), (r"вылетело из головы", "я забыл"),
 (r"крыша поехала", "сошёл с ума"), (r"не все дома", "немного странный"), (r"клевать носом", "засыпать"),
 (r"клюёт носом", "засыпает"), (r"спать без задних ног", "крепко спать"), (r"золотые руки", "очень умелый"),
 (r"медвежья услуга", "помощь, которая навредила"), (r"бред сивой кобылы", "полная чушь"),
 (r"игра не стоит свеч", "это того не стоит"), (r"овчинка выделки не стоит", "это того не стоит"),
 (r"лезть в бутылку", "злиться"), (r"вы(шел|шла|йти|хожу|ходит) из себя", "разозлился"),
 (r"выв(ёл|ела|одит|ести) из себя", "разозлил"), (r"действ\w* на нервы", "раздражает"),
 (r"на седьмом небе( от счастья)?", "очень счастлив"), (r"с иголочки", "совсем новый"), (r"с пылу,? с жару", "горячий и свежий"),
 (r"как с гуся вода", "ему всё равно"), (r"спустя рукава", "небрежно"), (r"тяп-ляп", "небрежно"), (r"на скорую руку", "быстро"),
 (r"заруби(ть)? себе на носу", "запомни навсегда"), (r"не в бровь,? а в глаз", "очень точно"), (r"попа(л|ла|сть) в точку", "угадал точно"),
 (r"гол как сокол", "очень бедный"), (r"влет\w* в копеечку", "стоило очень дорого"), (r"за копейки", "очень дёшево"),
 (r"ни в зуб ногой", "ничего не знает"), (r"ни бум-бум", "ничего не понимаю"), (r"китайская грамота", "совсем непонятно"),
 (r"через пень[- ]колоду", "плохо и медленно"), (r"ни рыба,? ни мясо", "ничего особенного"), (r"ни то,? ни с[её]", "ничего особенного"),
 (r"была не была", "рискну"), (r"была ни была", "рискну"), (r"где наша не пропадала", "рискнём"), (r"с меня хватит", "я устал от этого"),
 (r"сколько лет,? сколько зим", "давно не виделись"), (r"сто лет не виделись", "давно не виделись"),
 (r"не парься", "не переживай"), (r"не парьтесь", "не переживайте"), (r"не грузи", "не усложняй"), (r"забей", "не обращай внимания"),
 (r"прикинь", "представь"), (r"тащусь", "мне очень нравится"), (r"кайфово", "очень приятно"), (r"кайф", "удовольствие"),
 (r"обломался", "не получилось"), (r"облом", "неудача"), (r"чувак", "друг"), (r"братан", "брат"), (r"бабки", "деньги"),
 (r"тачк(а|у|и|е|ой)", r"машин\1"), (r"прикольно", "интересно и смешно"), (r"прикол", "шутка"), (r"жесть", "ужас"),
 (r"отстой", "очень плохо"), (r"фигня", "ерунда"), (r"херня", "ерунда"), (r"хрень", "ерунда"), (r"ништяк", "отлично"),
 (r"зашибись", "отлично"), (r"кл[её]во", "здорово"), (r"круто", "отлично"), (r"сорян", "извини"),
 (r"ну ты даёшь", "вот это да"), (r"в шоке", "очень удивлён"), (r"держи карман шире", "не надейся"),
 (r"бабушка надвое сказала", "неизвестно"), (r"мели,? Емеля,? твоя неделя", "говори что хочешь, не верю"),
 (r"без царя в голове", "глупый"), (r"семь пятниц на неделе", "часто меняет решения"), (r"с луны свалился", "ничего не знает"),
 (r"тянуть кота за хвост", "медлить"), (r"не тяни кота за хвост", "не медли"), (r"играть с огнём", "рисковать"),
 (r"на всю катушку", "по полной"), (r"как по маслу", "очень гладко"), (r"всё пошло как по маслу", "всё прошло очень гладко"),
],
"es": [
 (r"(es )?pan comido", "es muy fácil"), (r"coser y cantar", "muy fácil"), (r"(estar|estoy|está|estás) en las nubes", r"\1 distraído"),
 (r"(estar|estoy|está|estás) en la luna", r"\1 distraído"), (r"me (estás )?tomando el pelo", "me estás engañando"),
 (r"me tomas el pelo", "me engañas"), (r"tomar el pelo", "engañar en broma"),
 (r"no tiene pelos en la lengua", "habla muy directamente"), (r"no tener pelos en la lengua", "hablar muy directamente"),
 (r"meter la pata", "cometer un error"), (r"metí la pata", "cometí un error"), (r"metiste la pata", "cometiste un error"),
 (r"metió la pata", "cometió un error"), (r"costar un ojo de la cara", "ser muy caro"), (r"cuesta un ojo de la cara", "es muy caro"),
 (r"costó un ojo de la cara", "fue muy caro"), (r"(estoy|estar|está) hech[oa] polvo", r"\1 muy cansado"),
 (r"ponerse las pilas", "esforzarse"), (r"ponte las pilas", "esfuérzate"), (r"me puse las pilas", "me esforcé"),
 (r"echar una mano", "ayudar"), (r"échame una mano", "ayúdame"), (r"te echo una mano", "te ayudo"),
 (r"en un abrir y cerrar de ojos", "muy rápido"), (r"cuando las ranas críen pelo", "nunca"),
 (r"ni de broma", "de ninguna manera"), (r"ni loco", "de ninguna manera"), (r"ni hablar", "de ninguna manera"),
 (r"no pasa nada", "no hay problema"), (r"me da igual", "no me importa"), (r"me importa un (pepino|bledo|comino|pimiento)", "no me importa nada"),
 (r"me vale madres", "no me importa nada"), (r"(estar|estoy|está) de mala leche", r"\1 de mal humor"),
 (r"(estar|estoy|está|estás) como una cabra", r"\1 loco"), (r"se le fue la olla", "se volvió loco"), (r"se me fue la olla", "perdí el control"),
 (r"dar en el clavo", "acertar"), (r"diste en el clavo", "acertaste"), (r"dio en el clavo", "acertó"),
 (r"dar la lata", "molestar"), (r"no me des la lata", "no me molestes"), (r"habla(r|s)? por los codos", r"habla\1 mucho"),
 (r"tirar la toalla", "rendirse"), (r"no tires la toalla", "no te rindas"), (r"tiré la toalla", "me rendí"),
 (r"buscarle tres pies al gato", "complicar las cosas"), (r"matar dos pájaros de un tiro", "hacer dos cosas a la vez"),
 (r"no hay mal que por bien no venga", "todo pasa por algo"), (r"(estar|estoy|está) en (mi|su) salsa", r"\1 muy cómodo"),
 (r"(ser|son|somos) uña y carne", r"\1 muy amigos"), (r"como perro y gato", "peleando siempre"),
 (r"rojo como un tomate", "muy avergonzado"), (r"(estar|estoy|está) a dos velas", r"\1 sin dinero"),
 (r"(estar|estoy|está) sin blanca", r"\1 sin dinero"), (r"me quedé de piedra", "me sorprendí mucho"),
 (r"estoy flipando", "estoy muy sorprendido"), (r"flipé", "me sorprendí mucho"), (r"mola mucho", "es muy genial"), (r"mola", "es genial"),
 (r"qué guay", "qué genial"), (r"guay", "genial"), (r"chévere", "genial"), (r"bacán", "genial"), (r"qué padre", "qué genial"),
 (r"chido", "genial"), (r"qué onda", "qué tal"), (r"güey", "amigo"), (r"wey", "amigo"), (r"parce", "amigo"),
 (r"a lo hecho,? pecho", "hay que aceptar las consecuencias"), (r"en boca cerrada no entran moscas", "es mejor callarse"),
 (r"ojos que no ven,? corazón que no siente", "lo que no sabes no te duele"),
 (r"(estar|estoy|está) hasta las narices", r"\1 harto"), (r"(estar|estoy|está) hasta el gorro", r"\1 harto"),
 (r"la gota que colmó el vaso", "el último problema que hizo perder la paciencia"), (r"hacer la vista gorda", "fingir no ver"),
 (r"hizo la vista gorda", "fingió no ver"), (r"no doy pie con bola", "hago todo mal"), (r"no dar pie con bola", "hacer todo mal"),
 (r"lo pasamos bomba", "nos divertimos mucho"), (r"pasarlo bomba", "divertirse mucho"), (r"de puta madre", "excelente"),
 (r"a toda leche", "muy rápido"), (r"a toda prisa", "muy rápido"), (r"estar en el horno", "estar en problemas"),
 (r"más claro que el agua", "muy claro"), (r"llueve a cántaros", "llueve mucho"), (r"llover a cántaros", "llover mucho"),
 (r"tener mala pata", "tener mala suerte"), (r"qué mala pata", "qué mala suerte"), (r"estar en las últimas", "estar casi acabado"),
 (r"no tener ni idea", "no saber nada"), (r"ni idea", "no sé"), (r"irse por las ramas", "no hablar del tema"),
 (r"no te vayas por las ramas", "habla del tema"), (r"poner los cuernos", "engañar a la pareja"),
 (r"dar calabazas", "rechazar"), (r"me dio calabazas", "me rechazó"), (r"tener enchufe", "tener contactos"),
 (r"ser un pez gordo", "ser una persona importante"), (r"pez gordo", "persona importante"), (r"estar frito", "estar muy cansado"),
],
"pt": [
 (r"é moleza", "é muito fácil"), (r"moleza", "muito fácil"), (r"mamão com açúcar", "muito fácil"), (r"tirar de letra", "fazer facilmente"),
 (r"tirei de letra", "fiz facilmente"), (r"pagar o pato", "levar a culpa"), (r"paguei o pato", "levei a culpa"),
 (r"enfiar o pé na jaca", "exagerar"), (r"enfiei o pé na jaca", "exagerei"), (r"pisar na bola", "cometer um erro"),
 (r"pisei na bola", "cometi um erro"), (r"pisou na bola", "cometeu um erro"), (r"custar os olhos da cara", "ser muito caro"),
 (r"custa os olhos da cara", "é muito caro"), (r"custou os olhos da cara", "foi muito caro"), (r"custa uma nota", "é muito caro"),
 (r"(estar|estou|está|tô|tá) com a pulga atrás da orelha", r"\1 desconfiado"), (r"pão[- ]duro", "avarento"),
 (r"encher linguiça", "falar sem dizer nada"), (r"chutar o balde", "desistir de tudo"), (r"chutei o balde", "desisti de tudo"),
 (r"ficar de braços cruzados", "não fazer nada"), (r"quando as galinhas tiverem dentes", "nunca"),
 (r"nem pensar", "de jeito nenhum"), (r"nem a pau", "de jeito nenhum"), (r"nem morto", "de jeito nenhum"), (r"tanto faz", "não importa"),
 (r"(não )?(tô|estou) nem aí", "não me importa"), (r"caiu a ficha", "entendi de repente"), (r"a ficha caiu", "entendi de repente"),
 (r"cair a ficha", "entender de repente"), (r"dar um jeitinho", "resolver de algum modo"), (r"dar um jeito", "resolver"),
 (r"dá um jeito", "resolve"), (r"ficar de olho", "vigiar"), (r"fica de olho", "vigia"),
 (r"(tô|estou) morto de cansaço", "estou muito cansado"), (r"(tô|estou) morto de fome", "estou com muita fome"),
 (r"morrendo de fome", "com muita fome"), (r"morrendo de rir", "rindo muito"), (r"morri de rir", "ri muito"),
 (r"(ser|são|somos) unha e carne", r"\1 muito amigos"), (r"como cão e gato", "brigando sempre"),
 (r"matar dois coelhos com uma cajadada só", "fazer duas coisas de uma vez"), (r"num piscar de olhos", "muito rápido"),
 (r"rapidinho", "muito rápido"), (r"que legal", "que ótimo"), (r"legal", "ótimo"), (r"que massa", "que ótimo"), (r"muito massa", "muito bom"),
 (r"show de bola", "excelente"), (r"da hora", "muito bom"), (r"irado", "incrível"), (r"tudo beleza", "tudo bem"), (r"valeu", "obrigado"),
 (r"galera", "pessoal"), (r"grana", "dinheiro"), (r"bagulho", "coisa"), (r"treta", "briga"), (r"zoar", "brincar"), (r"zoando", "brincando"),
 (r"pra caramba", "muito"), (r"pra caralho", "muito"), (r"pra cacete", "muito"), (r"pra caramba", "muito"),
 (r"tô", "estou"), (r"cê", "você"), (r"pra", "para"),
 (r"dar com a língua nos dentes", "contar um segredo"), (r"deu com a língua nos dentes", "contou um segredo"),
 (r"bater as botas", "morrer"), (r"bateu as botas", "morreu"), (r"chover no molhado", "dizer o óbvio"),
 (r"cara de pau", "sem vergonha"), (r"engolir sapos", "aguentar coisas desagradáveis"), (r"fazer vista grossa", "fingir não ver"),
 (r"ir com a cara", "gostar"), (r"não vou com a cara dele", "não gosto dele"), (r"pegar no pé", "incomodar"), (r"para de pegar no meu pé", "para de me incomodar"),
 (r"quebrar o galho", "ajudar"), (r"quebra um galho", "ajuda"), (r"santo de casa não faz milagre", "ninguém valoriza quem está perto"),
 (r"dar um bolo", "não aparecer"), (r"me deu um bolo", "não apareceu"), (r"estar na lua", "estar distraído"),
 (r"enrolar", "enganar"), (r"me enrolou", "me enganou"), (r"tirar onda", "se exibir"), (r"tá tirando onda", "está se exibindo"),
 (r"mão de vaca", "avarento"), (r"ter o rei na barriga", "ser arrogante"), (r"tem o rei na barriga", "é arrogante"),
],
"ja": [
 ("猫の手も借りたいほど", "とても"), ("猫の手も借りたい", "とても忙しい"), ("猿も木から落ちる", "名人でも失敗することがある"), ("七転び八起き", "何度失敗しても諦めない"),
 ("一石二鳥", "一度に二つの得"), ("朝飯前", "とても簡単"), ("お茶の子さいさい", "とても簡単"), ("楽勝", "とても簡単"),
 ("腹が立った", "怒った"), ("腹が立つ", "怒っている"), ("頭にきた", "怒った"), ("頭にくる", "怒っている"), ("キレた", "怒った"),
 ("ムカつく", "腹が立つ"), ("顔が広い", "知り合いが多い"), ("口が堅い", "秘密を守る"), ("口が軽い", "秘密を守れない"),
 ("目がない", "大好きだ"), ("手が離せない", "今とても忙しい"), ("気が利く", "よく気がつく"), ("マジで", "本当に"), ("マジ？", "本当？"),
 ("めっちゃ", "とても"), ("すげー", "すごい"), ("すげえ", "すごい"), ("ウケる", "面白い"), ("ダサい", "かっこ悪い"),
 ("イケメン", "ハンサムな男"), ("ドタキャン", "直前のキャンセル"), ("ググる", "グーグルで調べる"), ("ガチで", "本当に"),
 ("猫に小判", "価値がわからない人には無駄"), ("豚に真珠", "価値がわからない人には無駄"), ("花より団子", "見た目より実用"),
 ("出る杭は打たれる", "目立つ人は批判される"), ("急がば回れ", "急ぐときこそ慎重に"), ("知らぬが仏", "知らない方が幸せ"),
 ("石の上にも三年", "我慢すれば成功する"), ("塵も積もれば山となる", "小さなことも積み重なると大きくなる"),
 ("井の中の蛙", "世界を知らない人"), ("言わぬが花", "言わない方がいい"), ("百聞は一見に如かず", "自分の目で見る方がいい"),
 ("時は金なり", "時間は大切だ"), ("口は災いの元", "話しすぎると問題になる"), ("雨降って地固まる", "問題の後はもっと良くなる"),
 ("棚からぼたもち", "思いがけない幸運"), ("骨折り損のくたびれ儲け", "努力が無駄になった"), ("馬の耳に念仏", "言っても無駄"),
 ("鬼に金棒", "さらに強くなる"), ("後の祭り", "もう遅い"), ("目から鱗が落ちた", "急に理解した"), ("目から鱗", "急に理解した"),
 ("腕が鳴る", "やりたくてたまらない"), ("手を焼いている", "困っている"), ("手を焼く", "困る"), ("足を引っ張る", "邪魔をする"),
 ("足を洗う", "やめる"), ("首になった", "解雇された"), ("クビになった", "解雇された"), ("耳が痛い", "聞くのがつらい"),
 ("鼻が高い", "誇らしい"), ("頭が固い", "考え方が柔軟でない"), ("気が短い", "すぐ怒る"), ("気が重い", "憂うつだ"),
 ("胸がいっぱい", "とても感動している"), ("油を売る", "仕事をさぼる"), ("猫をかぶる", "本性を隠す"), ("さばを読む", "数をごまかす"),
 ("ごまをする", "お世辞を言う"), ("顔から火が出る", "とても恥ずかしい"), ("開いた口が塞がらない", "とても驚いてあきれた"),
 ("お腹ペコペコ", "とてもお腹がすいた"), ("腹ペコ", "とてもお腹がすいた"), ("ヘトヘト", "とても疲れた"), ("くたくた", "とても疲れた"),
],
}

FOREIGN_EXCLAIMS = {
"ar": [
 (r"يا ابن الكلب|ابن الكلب|ابن الحرام|يا ابن الحرام|ابن الكلبة|ولاد الكلب", "Padaringga la'nat"), (r"يا كلبة|كلبة", "la'nati"),
 (r"إن شاء الله|ان شاء الله|إنشاء الله|انشاء الله|انشالله|إنشالله", "Inshaalloh"), (r"ما شاء الله|ماشاء الله|ماشالله", "Mashaalloh"),
 (r"الحمد لله|الحمدلله|الحمد الله", "Alhamdulilloh"), (r"سبحان الله", "Subhonalloh"), (r"أستغفر الله|استغفر الله", "Astagʻfirulloh"),
 (r"بسم الله", "Bismilloh"), (r"الله أكبر|الله اكبر", "Allohu akbar"), (r"لا حول ولا قوة إلا بالله|لا حول ولا قوة الا بالله", "La havla vala quvvata illa billah"),
 (r"يا إلهي|يا الهي|يا ربي|يا رب", "Eh Xudoyim"), (r"والله العظيم|والله", "Xudo haqqi"),
 (r"يا ويلي|يا لهوي|يا خراشي|يا مصيبتي", "Voy shoʻrim"), (r"يا للهول|يا نهار أبيض|يا نهار اسود|يا نهار أسود", "Voy-boʻ"),
 (r"يا سلام|واو", "Voy-boʻ"), (r"تبا لك|تبا|اللعنة عليه|اللعنة", "Jin ursin"), (r"ماذا بحق الجحيم|إيه ده بقى|شو هاد", "Bu nima balo"),
 (r"أنا انتهيت|انا انتهيت|راحت علي|راحت عليا|ضعت|أنا خربانة|انا خربان", "rasvo boʻldim"),
 (r"احنا انتهينا|نحن انتهينا|راحت علينا|ضعنا", "rasvo boʻldik"),
 (r"خربت|انتهى الأمر|باظت|باظ كل حاجة|خربت الدنيا", "tamom boʻldi"),
 (r"اللعين|الملعون|اللعينة|الملعونة|الزفت|المعفن", "la'nati"),
],
"ru": [
 (r"сукин сын|сукины дети|сукин ты сын|ублюдок", "Padaringga la'nat"),
 (r"боже мой|о боже|господи боже|господи", "Eh Xudoyim"), (r"слава богу", "Xudoga shukur"), (r"ради бога", "Xudo haqqi"),
 (r"ч[её]рт возьми|ч[её]рт побери", "Jin ursin"), (r"какого ч[её]рта|какого хрена", "Nima balo"),
 (r"охренеть|офигеть|обалдеть|ни фига себе|ничего себе|вот это да", "Voy-boʻ"),
 (r"мне конец|мне хана|мне крышка|я пропал|я попал", "rasvo boʻldim"), (r"нам конец|нам хана|нам крышка|мы пропали|мы попали", "rasvo boʻldik"),
 (r"тебе конец|тебе хана", "rasvo boʻlding"), (r"всё пропало|все пропало|капец|пипец|п[иі]здец", "tamom boʻldi"),
 (r"(?:ч[её]ртов|гр[её]баный|долбаный|сраный|ебучий|проклятый)\w*", "la'nati"),
],
"es": [
 (r"hijo de (puta|perra)|hijos de (puta|perra)|hijueputa|hijoputa", "Padaringga la'nat"), (r"perra|zorra", "la'nati"),
 (r"ay,? dios mío|dios mío|madre mía|ay,? madre", "Eh Xudoyim"), (r"gracias a dios", "Xudoga shukur"), (r"por dios", "Xudo haqqi"),
 (r"maldita sea|me cago en (todo|la leche|diez)", "Jin ursin"), (r"qué demonios|qué diablos|qué carajo|qué coño", "Nima balo"),
 (r"no mames|no manches", "Voy-boʻ, rostdanmi"),
 (r"estoy (jodid[oa]|perdid[oa]|frit[oa])", "rasvo boʻldim"), (r"estamos (jodidos|perdidos|fritos)", "rasvo boʻldik"),
 (r"la cagué", "rasvo qildim"), (r"la cagaste", "rasvo qilding"), (r"la cagó", "rasvo qildi"),
 (r"(todo )?(está|se) jodi(do|ó)( todo)?", "tamom boʻldi"),
 (r"(?:pinche|put[oa] de|maldit[oa]|jodid[oa])(?=\s+\w)", "la'nati"),
],
"pt": [
 (r"filho da puta|filhos da puta|filho de uma puta|fdp", "Padaringga la'nat"), (r"vadia|cadela", "la'nati"),
 (r"ai,? meu deus|meu deus do céu|meu deus|nossa senhora", "Eh Xudoyim"), (r"graças a deus", "Xudoga shukur"),
 (r"pelo amor de deus", "Xudo haqqi"), (r"puta merda|puta que pariu", "Voy, jin ursin"),
 (r"que porra é essa|que merda é essa|que diabos", "Nima balo"),
 (r"(tô|estou) (ferrad[oa]|fodid[oa]|lascad[oa]|perdid[oa])", "rasvo boʻldim"), (r"estamos (ferrados|fodidos|lascados|perdidos)", "rasvo boʻldik"),
 (r"deu merda|fodeu|ferrou|já era", "tamom boʻldi"),
 (r"(?:maldit[oa]|porra de|merda de|droga de)(?=\s+\w)", "la'nati"),
],
"ja": [
 ("この野郎", "Padaringga la'nat"), ("クソ野郎", "Padaringga la'nat"), ("くそ野郎", "Padaringga la'nat"), ("ビッチ", "la'nati"),
 ("なんてこった", "Eh Xudoyim"), ("なんてことだ", "Eh Xudoyim"), ("ちくしょう", "Jin ursin"), ("チクショウ", "Jin ursin"), ("畜生", "Jin ursin"),
 ("くそっ", "Jin ursin"), ("クソッ", "Jin ursin"), ("俺はもう終わりだ", "rasvo boʻldim"), ("私はもう終わりだ", "rasvo boʻldim"),
 ("もう終わりだ", "tamom boʻldi"),
],
}

# words that are an exclamation only when they stand alone ("Блин, ..." but not "съел блин")
FOREIGN_ALONE = {
"ar": [(r"خلاص", "Boʻldi"), (r"طيب|ماشي|تمام|اوكي|أوكي", "Xoʻp"), (r"يلا|يالا|يللا", "Qani, ketdik"), (r"آخ|آي|أي أي", "Voy-voy"),
       (r"آه|ياه", "Voy"), (r"أف|اف|أوف", "Uff"), (r"برافو|عاش", "Barakalla"), (r"زفت", "Jin ursin")],
"ru": [(r"сука", "La'nati"), (r"блин|ч[её]рт|блядь|блять|бля|ёпт|ёлки[- ]палки|елки[- ]палки", "Jin ursin"), (r"ого|вау|ух ты", "Voy-boʻ"),
       (r"ой", "Voy"), (r"ай", "Voy-voy"), (r"ура", "Ura"), (r"уф", "Uff"), (r"класс", "Zoʻr")],
"es": [(r"joder|mierda|coño|carajo|hostia|chingado|chingada", "Jin ursin"), (r"guau|wow|órale|caray|caramba", "Voy-boʻ"),
       (r"ay", "Voy"), (r"uf", "Uff"), (r"genial", "Zoʻr")],
"pt": [(r"merda|porra|droga|caralho|cacete", "Jin ursin"), (r"nossa|caramba|caraca|uau|eita", "Voy-boʻ"), (r"ai", "Voy"),
       (r"ufa", "Uff"), (r"oba|eba", "Ura")],
"ja": [("しまった", "Voy, jin ursin"), ("くそ", "Jin ursin"), ("クソ", "Jin ursin"), ("やった", "Ura"), ("うわー", "Voy-boʻ"),
       ("うわっ", "Voy-boʻ"), ("すごい", "Zoʻr"), ("痛っ", "Voy-voy"), ("いたっ", "Voy-voy"), ("よかった", "Xayriyat"), ("マジか", "Rostdanmi"),
       ("やばい", "Voy-boʻ"), ("ヤバい", "Voy-boʻ")],
}

def _fcase(src, out):
    return out[:1].upper() + out[1:] if src[:1].isupper() and out[:1].islower() else out

def _foreign_compile():
    comp = {}
    for lang in FOREIGN_IDIOMS:
        rows = []
        ja = lang == "ja"
        for group in (FOREIGN_EXCLAIMS.get(lang, []), FOREIGN_IDIOMS[lang]):
            pre = "(?:[وف])?" if lang == "ar" and group is FOREIGN_EXCLAIMS.get(lang) else ""   # Arabic "and"/"so" joined to the word
            for pat, plain in sorted(group, key=lambda x: -len(x[0])):
                rx = re.compile(re.escape(pat) if ja else r"(?<![\w])" + pre + "(?:" + pat + r")(?![\w])", 0 if ja else re.I)
                rows.append((rx, plain))
        alone = []
        for pat, plain in FOREIGN_ALONE.get(lang, []):
            p = re.escape(pat) if ja else "(?:" + pat + ")"
            stop = r"[、。！？!?…\s]" if ja else r"[,!.?…¡¿،؟؛]\s*"
            end = r"(?=\s*(?:[、。！？!?,.…ー]|$))" if ja else r"(?=\s*(?:[,!.?…،؟؛]|$))"
            alone.append((re.compile(r"(^|" + stop + r")(" + p + r")" + end, 0 if ja else re.I), plain))
        comp[lang] = (rows, alone)
    return comp
_FOREIGN_RE = _foreign_compile()

def foreign_idioms(t, lang):
    """Idioms of Russian, Spanish, Portuguese and Japanese -> their plain meaning; swearing -> the Uzbek reaction."""
    lang = (lang or "").split("-")[0].lower()
    if lang not in _FOREIGN_RE or not t:
        return t
    rows, alone = _FOREIGN_RE[lang]
    for rx, plain in rows:
        def rep(m, p=plain):
            out = _fcase(m.group(0), m.expand(p) if "\\" in p else p)
            before = m.string[:m.start()].rstrip()
            if (not before or before[-1] in ".!?…。！？؟¡¿") and out[:1].islower() and out[:1].isascii():
                out = out[:1].upper() + out[1:]          # an Uzbek word that starts a sentence
            return out
        t = rx.sub(rep, t)
    for rx, plain in alone:
        t = rx.sub(lambda m, p=plain: m.group(1) + (p if not m.group(1) or re.search(r"[.!?…。！？¡¿؟]\s*$", m.group(1)) else p[:1].lower() + p[1:]), t)
    return t


# ---------------------------------------------------------------- exclamations and "claim"
EXCLAIMS = [
 ("oh my god", "Eh Xudoyim"), ("oh my gosh", "Eh Xudoyim"), ("oh my goodness", "Voy Xudoyim"), ("omg", "Eh Xudoyim"),
 ("good god", "Eh Xudoyim"), ("good lord", "Eh Xudoyim"), ("oh lord", "Eh Xudoyim"), ("dear god", "Eh Xudoyim"),
 ("jesus christ", "Eh Xudoyim"), ("oh god", "Eh Xudo"), ("my god", "Xudoyim"),
 ("thank god", "Xudoga shukur"), ("thank goodness", "Xudoga shukur"), ("for god's sake", "Xudo haqqi"),
 ("for god sake", "Xudo haqqi"), ("god bless you", "Xudo yorlaqasin"),
 ("god damn it", "Jin ursin"), ("goddamn it", "Jin ursin"), ("goddammit", "Jin ursin"), ("god dammit", "Jin ursin"),
 ("damn it", "Jin ursin"), ("dammit", "Jin ursin"), ("bloody hell", "Jin ursin"), ("screw it", "Jin ursin"),
 ("holy shit", "Voy, jin ursin"), ("oh shit", "Voy, jin ursin"), ("holy crap", "Voy, jin ursin"), ("oh crap", "Voy, jin ursin"),
 ("oh damn", "Voy, jin ursin"), ("aw man", "Eh, jin ursin"), ("oh man", "Eh, jin ursin"),
 ("holy cow", "Voy-boʻ"), ("holy moly", "Voy-boʻ"), ("holy smoke", "Voy-boʻ"), ("holy smokes", "Voy-boʻ"),
 ("oh boy", "Voy-boʻ"), ("oh wow", "Voy-boʻ"), ("oh no", "Voy, yoʻq"), ("hell yeah", "Ha, albatta"),
 ("hell no", "Yoʻq, hech qachon"), ("oh well", "Nima ham qilardik"),
 ("son of a bitch", "Padaringga la'nat"), ("sons of bitches", "Padaringga la'nat"), ("son of a bitches", "Padaringga la'nat"),
 ("you son of a bitch", "Padaringga la'nat"), ("motherfucker", "Padaringga la'nat"), ("motherfuckers", "Padaringga la'nat"),
 ("you bitch", "La'nati"), ("bitches", "la'natilar"), ("bitch", "la'nati"), ("bitching", "complaining"),
 ("life's a bitch", "Hayot la'nati"), ("bitchy", "jahldor"),
]
EXCLAIM_ONE = {"damn": "Jin ursin", "shit": "Jin ursin", "crap": "Jin ursin", "fuck": "Jin ursin", "jesus": "Eh Xudoyim",
               "wow": "Voy-boʻ", "whoa": "Voy-boʻ", "oops": "Voy", "whoops": "Voy", "ouch": "Voy-voy", "ow": "Voy-voy",
               "yikes": "Voy-bey", "phew": "Uff", "ugh": "Uff", "yay": "Ura", "hooray": "Ura", "gosh": "Voy",
               "jeez": "Voy", "geez": "Voy"}
_EX_RE = re.compile(r"(?<![\w'’])(" + "|".join(re.escape(e).replace(r"\ ", r"\s+").replace("'", "['’]?")
                    for e, _ in sorted(EXCLAIMS, key=lambda x: -len(x[0]))) + r")(?![\w'’])", re.I)
_EX_MAP = {e.replace("'", ""): u for e, u in EXCLAIMS}
_EX1_RE = re.compile(r"(?<![\w'’])(" + "|".join(EXCLAIM_ONE) + r")(?=\s*(?:[,!.?…]|$))", re.I)
_SWEAR_ADJ = re.compile(r"(?<![\w'’])(?:damn|damned|freaking|frickin[g']?|bloody)\s+(?=(?:good|great|bad|hard|easy|hot|cold|"
                        r"fast|slow|big|small|cool|nice|beautiful|expensive|cheap|long|funny|crazy|right|sure|close|lucky|amazing|"
                        r"awesome|tired|delicious|strong|smart|stupid)\b)", re.I)
_CLAIM_SAY = re.compile(r"(?<![\w'’])claim(s|ed|ing)?(?=\s+(?:that|i|i'm|you|he|she|we|they|it's|there|this is|that's)\b)", re.I)
_CLAIM_TO = re.compile(r"(?<![\w'’])claim(s|ed|ing)?\s+to\s+(be|have)\b", re.I)
_WTH_RE = re.compile(r"(?<![\w'’])what\s+the\s+(?:hell|heck|fuck|f\*+k)(?![\w'’])(\s*[,!?.…]|\s*$)?", re.I)
_CLAIM_LIVES = re.compile(r"(?<![\w'’])claim(s|ed)?\s+(?=(?:the\s+lives|(?:\d+|many|hundreds|thousands|millions)\s+(?:of\s+)?(?:lives|people))\b)", re.I)

_F = r"(?:so\s+|totally\s+|completely\s+|really\s+|fully\s+|absolutely\s+)?fucked(?:\s+up)?(?![\w'’-])"
_FUCKED_WHO = re.compile(r"(?<![\w'’])(i\s+am|i'm|i’m|im|i\s+was|i've\s+been|i’ve\s+been|i\s+got|i|"
                         r"we\s+are|we're|we’re|we\s+were|we've\s+been|we\s+got|we|"
                         r"you\s+are|you're|you’re|you\s+were|you\s+got|you|"
                         r"he\s+is|he's|he\s+was|he|she\s+is|she's|she\s+was|she|they\s+are|they're|they\s+were|they|"
                         r"it\s+is|it's|it’s|it\s+was|it|that\s+is|that's|that’s|that\s+was|that|this\s+is|this|"
                         r"everything\s+is|everything's|everything\s+was|everything)\s+" + _F, re.I)
_FUCKED_REST = re.compile(r"(?<![\w'’])(?:is\s+|was\s+|are\s+|were\s+|got\s+)?" + _F, re.I)
_FUCKING = re.compile(r"(?<![\w'’])(?:fucking|fuckin['’]?|fuckin|motherfucking)(?![\w'’])", re.I)
_FUCKED_ADJ = re.compile(r"(?<![\w'’])fucked-up(?![\w'’])", re.I)

def uz_fucked(t):
    if "fuck" not in t.lower():
        return t
    def who(m):
        w = m.group(1).lower().replace("’", "'").split()[0].replace("'m", "").replace("'re", "").replace("'s", "").replace("'ve", "")
        u = {"i": "rasvo boʻldim", "im": "rasvo boʻldim", "we": "rasvo boʻldik", "you": "rasvo boʻlding",
             "he": "u rasvo boʻldi", "she": "u rasvo boʻldi", "they": "ular rasvo boʻldi",
             "it": "bu tamom boʻldi", "that": "bu tamom boʻldi", "this": "bu tamom boʻldi",
             "everything": "hammasi tamom boʻldi"}.get(w, "tamom boʻldi")
        before = m.string[:m.start()].rstrip()
        return u[:1].upper() + u[1:] if (not before or before[-1] in ".!?…") else u
    t = re.sub(r"(?i)(?<![\w'’])fuck(?:ing|in['’]?)?\s+hell(?![\w'’])|(?<![\w'’])fuck\s+(?:me|it|this|that)(?=\s*(?:[,!.?…]|$))", "Jin ursin", t)
    t = re.sub(r"(?i)(?<![\w'’])(?:fucking|fuckin['’]?)\s+(?=(?:good|great|bad|hard|easy|hot|cold|fast|slow|big|small|cool|nice|"
               r"beautiful|expensive|cheap|long|funny|crazy|right|sure|close|lucky|amazing|awesome|tired|delicious|strong|"
               r"smart|stupid|insane|huge)\b)", "very ", t)
    t = _FUCKED_ADJ.sub("rasvo", t)
    t = _FUCKED_WHO.sub(who, t)
    t = _FUCKED_REST.sub("tamom boʻldi", t)
    t = _FUCKING.sub(lambda m: "La'nati" if m.group(0)[:1].isupper() else "la'nati", t)
    return t

_DGAF_WHO = {"i": "Meni", "we": "Bizni", "you": "Seni", "he": "Uni", "she": "Uni", "they": "Ularni"}
_DGAF = re.compile(r"(?<![\w'’])(i|we|you|he|she|they)\s+(?:really\s+|just\s+)?(?:don['’]?t|do\s+not|doesn['’]?t|does\s+not|didn['’]?t|did\s+not|"
                   r"couldn['’]?t|could\s+not|won['’]?t|will\s+not)\s+(?:really\s+)?(?:give|care)\s+(?:a|one)\s+"
                   r"(?:fuck|fucking\s+thing|shit|damn|crap|rat['’]?s\s+ass)(?:\s+about\s+(?:it|that|this))?(?![\w'’])", re.I)
_WGAF = re.compile(r"(?<![\w'’])who\s+(?:the\s+hell\s+)?(?:gives|cares)\s+a\s+(?:fuck|shit|damn|crap)(?![\w'’])", re.I)
_FOFF = re.compile(r"(?<![\w'’])(?:just\s+|now\s+)?(?:fuck|piss|bugger|sod)\s+off(?![\w'’])", re.I)
_BS = re.compile(r"(?<![\w'’])(?:total\s+|complete\s+|such\s+|utter\s+)?(?:bullshit|bull\s+shit|bullcrap|horseshit|bollocks)(?![\w'’])", re.I)
_SHIT_N = re.compile(r"(?<![\w'’])(?:(?:a\s+|this\s+|that\s+|the\s+)?piece\s+of\s+(?:shit|crap)|(?<=\bis\s)(?:total\s+|complete\s+|pure\s+)?shit|"
                     r"(?<=['’]s\s)(?:total\s+|complete\s+|pure\s+)?shit|(?<=\bwas\s)(?:total\s+|complete\s+)?shit|"
                     r"(?<=\bthis\s)shit|(?<=\bthat\s)shit|(?<=\bsuch\s)shit|(?<=\bthe\s)shit|(?<=\blike\s)shit)(?![\w'’])", re.I)

def uz_slang(t):
    """User's own list: fuck off = Yoʻqol, don't give a fuck = Meni qiziqtirmaydi, shit (thing) = palakat, bullshit = yolgʻon."""
    low = t.lower()
    if not any(k in low for k in ("fuck", "shit", "piss", "damn", "crap", "bull", "bs", "bollocks", "bugger", "sod", "care")):
        return t
    def cap(u, m):
        before = m.string[:m.start()].rstrip()
        return u if (not before or before[-1] in ".!?…:\"") else u[:1].lower() + u[1:]
    t = _DGAF.sub(lambda m: cap(_DGAF_WHO[m.group(1).lower()] + " qiziqtirmaydi", m), t)
    t = _WGAF.sub(lambda m: cap("Kimni qiziqtiradi", m), t)
    t = _FOFF.sub(lambda m: cap("Yoʻqol", m), t)
    t = _BS.sub(lambda m: cap("Yolgʻon", m) if m.group(0)[:1].isupper() else "yolgʻon", t)
    t = _SHIT_N.sub("palakat", t)
    return t

def uz_exclaims(t):
    """Swear words and exclamations as an Uzbek speaker says them; 'claim' = say, not 'olmoq'."""
    def say(m, base="say"):
        e = (m.group(1) or "").lower()
        w = {"s": "says", "ed": "said", "ing": "saying"}.get(e, "say")
        return w[:1].upper() + w[1:] if m.group(0)[:1].isupper() else w
    t = uz_slang(t)
    t = _CLAIM_SAY.sub(say, t)
    def claim_to(m):
        before = re.findall(r"[A-Za-z']+", m.string[:m.start()])
        who = before[-1].lower() if before else ""
        pr = {"i": "I", "we": "we", "you": "you", "they": "they", "she": "she"}.get(who, "he")
        one = pr in ("he", "she")
        past = (m.group(1) or "").lower() == "ed"
        if m.group(2).lower() == "be":
            v = ("was" if pr == "I" or one else "were") if past else ("am" if pr == "I" else "is" if one else "are")
        else:
            v = "had" if past else ("has" if one else "have")
        return say(m) + " that " + pr + " " + v
    t = _CLAIM_TO.sub(claim_to, t)
    t = _CLAIM_LIVES.sub(lambda m: ("took" if (m.group(1) or "").lower() == "ed" else "takes" if m.group(1) else "take") + " ", t)
    if not re.search(r"(?i)god|lord|jesus|damn|dammit|shit|crap|fuck|hell|holy|oh\b|omg|wow|whoa|oops|ouch|\bow\b|yikes|phew|ugh|yay|"
                     r"hooray|gosh|jeez|geez|man\b|thank goodness|screw|freaking|frickin|bloody|bitch|motherf", t):
        return t
    t = uz_fucked(t)
    t = _SWEAR_ADJ.sub("very ", t)
    t = _WTH_RE.sub(lambda m: ("Bu nima balo" + m.group(1)) if m.group(1) is not None else
                    ("What" if m.group(0)[:1].isupper() else "what"), t)
    t = _EX_RE.sub(lambda m: _EX_MAP.get(re.sub(r"\s+", " ", m.group(1).lower().replace("’", "").replace("'", "")), m.group(1)), t)
    t = _EX1_RE.sub(lambda m: EXCLAIM_ONE[m.group(1).lower()], t)
    return t

def plain_idioms(t):
    t = uz_exclaims(t)
    t = cool_to_great(t)
    low = t.lower().replace("’", "'")
    for (rx, en, plain), key in zip(IDIOM_RE, IDIOM_KEYS):
        if key not in low:
            continue
        def one(m):
            p = plain
            first = en.split(" ", 1)[0]
            if first in VERB_FORMS and " " in en:
                used = m.group(1).lower()
                s3, past, ing = VERB_FORMS[first]
                pv, prest = (plain.split(" ", 1) + [""])[:2]
                if pv in VERB_FORMS:
                    ps3, ppast, ping = VERB_FORMS[pv]
                    if used == first and first in AMBIG:
                        before = re.findall(r"[a-z']+", m.string[:m.start()].lower())[-2:]
                        base_form = (not before or before[-1] in ("to", "will", "would", "can", "could", "should", "must", "may", "might",
                                     "let's", "please", "do", "don't", "not", "never", "and", "then", "just", "you", "gonna")
                                     or m.string[:m.start()].rstrip()[-1:] in ".!?")
                        pv = pv if base_form else ppast
                    else:
                        pv = {s3: ps3, past: ppast, ing: ping}.get(used, pv)
                    p = (pv + " " + prest).strip()
            if m.group(0)[:1].isupper():
                p = p[:1].upper() + p[1:]
            return p
        new = rx.sub(one, t)
        if new != t:
            t = new
            low = t.lower().replace("’", "'")
    return t

# ---------------------------------------------------------------- passive -> active
# "The house was built by my father" comes out of Google as bookish Uzbek
# ("Uy otam tomonidan qurilgan"). People say "Uyni otam qurgan", so before translation
# a passive with "by ..." is turned around: "My father built the house".
IRREG = {  # participle: (past, base)
 "built": ("built", "build"), "made": ("made", "make"), "written": ("wrote", "write"), "eaten": ("ate", "eat"),
 "given": ("gave", "give"), "taken": ("took", "take"), "seen": ("saw", "see"), "done": ("did", "do"),
 "found": ("found", "find"), "bought": ("bought", "buy"), "sold": ("sold", "sell"), "told": ("told", "tell"),
 "said": ("said", "say"), "known": ("knew", "know"), "chosen": ("chose", "choose"), "driven": ("drove", "drive"),
 "broken": ("broke", "break"), "stolen": ("stole", "steal"), "caught": ("caught", "catch"), "taught": ("taught", "teach"),
 "brought": ("brought", "bring"), "thought": ("thought", "think"), "held": ("held", "hold"), "kept": ("kept", "keep"),
 "left": ("left", "leave"), "lost": ("lost", "lose"), "paid": ("paid", "pay"), "sent": ("sent", "send"),
 "spent": ("spent", "spend"), "won": ("won", "win"), "beaten": ("beat", "beat"), "bitten": ("bit", "bite"),
 "hidden": ("hid", "hide"), "shot": ("shot", "shoot"), "hit": ("hit", "hit"), "cut": ("cut", "cut"), "put": ("put", "put"),
 "read": ("read", "read"), "run": ("ran", "run"), "shown": ("showed", "show"), "sung": ("sang", "sing"),
 "spoken": ("spoke", "speak"), "drawn": ("drew", "draw"), "drunk": ("drank", "drink"), "forgotten": ("forgot", "forget"),
 "led": ("led", "lead"), "met": ("met", "meet"), "heard": ("heard", "hear"), "understood": ("understood", "understand"),
 "fed": ("fed", "feed"), "grown": ("grew", "grow"), "thrown": ("threw", "throw"), "worn": ("wore", "wear"),
 "torn": ("tore", "tear"), "woken": ("woke", "wake"), "begun": ("began", "begin"), "set": ("set", "set"),
 "struck": ("struck", "strike"), "sought": ("sought", "seek"), "fought": ("fought", "fight"), "ridden": ("rode", "ride"),
 "invented": ("invented", "invent"), "founded": ("founded", "found"),
}
SUBJ2OBJ = {"i": "me", "he": "him", "she": "her", "we": "us", "they": "them", "who": "whom"}
OBJ2SUBJ = {"me": "I", "him": "he", "her": "she", "us": "we", "them": "they"}
PASSIVE = re.compile(
    r"(?P<pre>^|[,;:]\s+|\b(?:and|but|so|because|that|when|after|before|if)\s+)"
    r"(?P<obj>(?:[A-Za-z0-9'’-]+\s+){0,5}?[A-Za-z0-9'’-]+)\s+"
    r"(?P<aux>was|were|is|are|has been|have been|had been|will be)\s+(?:(?P<adv>just|already|also|first|finally)\s+)?"
    r"(?P<verb>[a-z]+(?:ed|en|n|t)|" + "|".join(IRREG) + r")\s+by\s+"
    r"(?P<agent>(?:[A-Za-z0-9'’-]+\s+){0,4}?[A-Za-z0-9'’-]+?)"
    r"(?P<post>(?=\s+(?:in|on|at|to|into|about|as|for|with|during|after|before|yesterday|last|from|because|when|and)\b)|\s*[,.!?;:]|\s*$)",
    re.I)
BAD_OBJ = {"it", "there", "this", "that", "what", "which"}   # too vague to move safely ("which" handled below)

def _forms(p):
    low = p.lower()
    if low in IRREG:
        return IRREG[low]
    if low.endswith("ied"):
        return low, low[:-3] + "y"
    if low.endswith("ed"):
        base = low[:-2] if not low.endswith(("ated", "ized", "ised", "oved", "ived", "aved", "ured", "used", "osed", "iked", "aked")) else low[:-1]
        if len(base) > 2 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        return low, base
    return None

NOT_PASSIVE = set("""tired bored interested excited worried scared surprised married born shocked amazed
pleased disappointed annoyed confused frightened satisfied impressed terrified exhausted""".split())
NOT_AGENT = set("""evening morning night noon midnight now then tomorrow today far myself yourself himself
herself themselves itself chance mistake accident hand car bus train plane phone email mail heart""".split())
PLURAL_WORDS = {"people", "children", "men", "women", "police", "kids", "fans", "viewers", "students"}

def _rel(m):
    f = _forms(m.group("verb"))
    agent, aux = m.group("agent"), m.group("aux").lower()
    if not f or m.group("verb").lower() in NOT_PASSIVE or agent.lower().split()[0] in NOT_AGENT:
        return m.group(0)
    ag = OBJ2SUBJ.get(agent.lower(), agent)
    rel = "whom" if m.group("rel").lower() == "who" else m.group("rel")
    if aux in ("was", "were"):
        vp = f[0]
    elif aux in ("is", "are"):
        vp = f[1] if ag.lower() in ("i", "you", "we", "they") else f[1] + "s"
    else:
        vp = ("have " if ag.lower() in ("i", "you", "we", "they") else "has ") + m.group("verb").lower()
    return f"{rel} {ag} {vp}"

def passive_to_active(t):
    t = re.sub(r"\b(?P<rel>which|that|who)\s+(?P<aux>was|were|is|are|has been|have been)\s+"
               r"(?P<verb>[a-z]+(?:ed|en|n|t)|" + "|".join(IRREG) + r")\s+by\s+"
               r"(?P<agent>(?:[A-Za-z0-9'’-]+\s+){0,3}?[A-Za-z0-9'’-]+?)(?=\s+(?:is|are|was|were|has|have|in|on|at)\b|\s*[,.!?;:]|\s*$)",
               lambda m: _rel(m), t, flags=re.I)
    def one(m):
        f = _forms(m.group("verb"))
        obj, agent, aux = m.group("obj").strip(), m.group("agent").strip(), m.group("aux").lower()
        if m.group("verb").lower() in NOT_PASSIVE or agent.lower().split()[0] in NOT_AGENT \
                or agent.lower().split()[-1] in NOT_AGENT:
            return m.group(0)
        if not f or obj.lower().split()[-1] in ("which", "who", "that") and len(obj.split()) > 1:
            return m.group(0)
        past, base = f
        o_words = obj.split()
        if o_words[0].lower() in ("which", "who", "that") and len(o_words) == 1:
            subj_first = True                     # "...which was built by my dad" -> "which my dad built"
        else:
            subj_first = False
            if obj.lower() in BAD_OBJ:
                return m.group(0)
        ag = OBJ2SUBJ.get(agent.lower(), agent)
        plural = ag.lower() in ("i", "you", "we", "they") or ag.lower().split()[-1] in PLURAL_WORDS \
            or (ag.lower().endswith("s") and not ag.lower().endswith("ss"))
        adv = (m.group("adv") + " ") if m.group("adv") else ""
        if aux in ("was", "were"):
            vp = adv + past
        elif aux in ("is", "are"):
            vp = adv + (base if plural else (base + "es" if base.endswith(("s", "sh", "ch", "x", "o")) else
                                             base[:-1] + "ies" if base.endswith("y") and base[-2:-1] not in "aeiou" else base + "s"))
        elif aux == "will be":
            vp = "will " + adv + base
        elif aux == "had been":
            vp = "had " + adv + (IRREG.get(m.group("verb").lower(), (None,))[0] and m.group("verb").lower() or past)
        else:
            vp = ("have " if plural else "has ") + adv + m.group("verb").lower()
        if subj_first:
            return f'{m.group("pre")}{obj} {ag} {vp}{m.group("post")}'
        ob = SUBJ2OBJ.get(obj.lower(), obj)
        if ob == obj and m.group("pre") == "" and obj[:1].isupper() and o_words[0].lower() in ("the", "a", "an", "my", "our", "this", "that", "his", "her", "their", "your"):
            ob = obj[:1].lower() + obj[1:]
        if ag[:1].islower() and m.group("pre") == "":
            ag = ag[:1].upper() + ag[1:]
        return f'{m.group("pre")}{ag} {vp} {ob}{m.group("post")}'
    try:
        return PASSIVE.sub(one, t)
    except Exception:
        return t

# ---------------------------------------------------------------- names are not translated
# Google translates proper nouns that are also ordinary words ("Game Store" -> oʻyin doʻkoni,
# "Apple" -> olma). Before translation every name in the English line is written the Uzbek way
# (as it sounds), so the translator sees an unknown word and leaves it alone.
NOT_NAMES = set("""padaringga la'nat la'natilar hayot jahldor shikoyat qilish la'nati lanati rasvo boʻldim boʻldik boʻlding boʻldi tamom ular hammasi eh xudoyim xudo xudoga jin ursin voy bo bey ura uff bu nima balo ha albatta shukur haqqi yorlaqasin qilardik ham yoʻq hech qachon yoʻqol qiziqtirmaydi qiziqtiradi meni seni uni bizni ularni kimni palakat yolgʻon
i i'm i'll i've i'd mr mrs ms dr st god okay ok
monday tuesday wednesday thursday friday saturday sunday january february march april may june july
august september october november december english russian uzbek american british french german
spanish chinese japanese korean italian turkish arabic christmas easter internet tv""".split())
RESPELLED = set()            # names already written the Uzbek way: never respelled a second time

def _cap_word(w):
    return w[:1].isupper() and not re.fullmatch(r"[A-Z0-9'’-]+", w)   # Capitalized, but not NASA

def protect_names(texts):
    """texts: the English lines of one video. Returns them with names in Uzbek spelling."""
    word = r"[A-Za-z][A-Za-z'’]*"
    mid = set()                                      # capitalized somewhere in mid-sentence
    for t in texts:
        for m in re.finditer(word, t):
            before = t[:m.start()].rstrip()
            if before and before[-1] not in ".!?:\"“" and _cap_word(m.group()):
                mid.add(m.group().lower().replace("’", "'"))
    known = {k for k in NAME_SOUNDS} | {k.lower() for k in KEEP}

    def fix(t):
        def one(m):
            w = m.group()
            low = w.lower().replace("’", "'")
            base = re.sub(r"'s$", "", low)
            if not _cap_word(w) or low in NOT_NAMES or base in NOT_NAMES:
                return w
            before = t[:m.start()].rstrip()
            start = not before or before[-1] in ".!?:\"“"
            if start and low not in mid and low not in known and base not in known:
                return w                              # "The", "Game" at the start of a sentence
            parts = re.findall(r"[A-Z][a-z'’]*|[a-z'’]+", w)   # GameStop -> Game + Stop
            if low in NAME_SOUNDS or len(parts) < 2:
                new = sound_of(w)
            else:
                new = parts[0] and sound_of(parts[0]) + "".join(sound_of(p).lower() for p in parts[1:])
            RESPELLED.add(new.lower().replace("ʼ", "'"))
            return new
        return re.sub(word, one, t)
    if len(RESPELLED) > 20000:
        RESPELLED.clear()
    return [fix(t) for t in texts]

def speak_names(uz, src):
    """Spoken copy of an Uzbek line: English names that the translation kept from the source
    (or known brands) are rewritten as they sound. Uzbek suffixes stay: McDonald'sga -> Makdonaldsga."""
    norm = lambda s: s.lower().replace("’", "'").replace("ʼ", "'")
    names = {norm(w) for w in re.findall(r"[A-Za-z][A-Za-z'’ʼ-]*", src or "")
             if any(c.isupper() for c in w)}
    names |= {k for k in NAME_SOUNDS if "'" in k or k.isalpha()}
    names -= RESPELLED                                   # already written as it sounds

    def fix(m):
        tok = m.group(0)
        low = norm(tok)
        if low in UZ_LOANS:
            return tok                                   # Uzbek loanword (internet, kompyuter...)
        best = ""
        for n in names:                                  # longest known name at the start of the word
            if low.startswith(n) and len(n) > len(best):
                best = n
        if not best or (best not in NAME_SOUNDS and not any(c.isupper() for c in tok)):
            return tok
        if best in NAME_SOUNDS and best not in {norm(x) for x in re.findall(r"[A-Za-z'’ʼ-]+", src or "")} \
                and tok[:1].islower():
            return tok                                   # an ordinary Uzbek word, not a name
        if best in ("new", "york", "king", "hot", "hut", "burger", "pizza", "bill", "mark", "jobs",
                    "ok", "okay", "ai") and best not in {norm(x) for x in re.findall(r"[A-Za-z'’ʼ-]+", src or "")}:
            return tok
        return sound_of(tok[:len(best)]) + tok[len(best):]
    return re.sub(r"[A-Za-z][A-Za-z'’ʼ-]*", fix, uz)

# ---------------------------------------------------------------- pipeline steps
def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-800:])
    return r.stdout

def media_info(path):
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
               "-of", "json", path])
    info = json.loads(out)
    dur = float(info.get("format", {}).get("duration", 0) or 0)
    kinds = {s.get("codec_type") for s in info.get("streams", [])}
    return dur, "video" in kinds, "audio" in kinds

def transcribe(path):
    if LIGHT:
        return transcribe_groq(path)
    segs, info = whisper_model().transcribe(path, vad_filter=True, beam_size=5,
                                            condition_on_previous_text=False)
    out = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segs if s.text.strip()]
    return out, info.language

def transcribe_groq(wav):
    """Whisper large-v3 on Groq's free API (needs GROQ_API_KEY)."""
    import requests
    if not GROQ_KEY:
        raise RuntimeError("Bu serverda video yuklash rejimi yoqilmagan.")
    small = wav.rsplit(".", 1)[0] + ".ogg"          # 16 kHz mono speech ≈ 0.2 MB/min, well under 25 MB
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-c:a", "libopus", "-b:a", "24k", small])
    for attempt in range(3):
        with open(small, "rb") as f:
            r = requests.post("https://api.groq.com/openai/v1/audio/transcriptions",
                              headers={"Authorization": "Bearer " + GROQ_KEY},
                              files={"file": ("audio.ogg", f, "audio/ogg")},
                              data={"model": "whisper-large-v3", "response_format": "verbose_json"},
                              timeout=300)
        if r.status_code == 429:
            time.sleep(20 * (attempt + 1)); continue
        if r.status_code != 200:
            raise RuntimeError("Nutqni tanib boʻlmadi (" + str(r.status_code) + ").")
        j = r.json()
        segs = [{"start": s["start"], "end": s["end"], "text": s["text"].strip()}
                for s in j.get("segments", []) if s.get("text", "").strip()
                and s.get("no_speech_prob", 0) < 0.8]
        lang = (j.get("language") or "en").lower()
        names = {"english": "en", "russian": "ru", "turkish": "tr", "uzbek": "uz", "arabic": "ar",
                 "german": "de", "french": "fr", "spanish": "es", "korean": "ko", "japanese": "ja",
                 "chinese": "zh", "hindi": "hi", "italian": "it", "portuguese": "pt", "kazakh": "kk",
                 "tajik": "tg", "persian": "fa"}
        return segs, names.get(lang, lang[:2])
    raise RuntimeError("Nutq tanish xizmati band. Birozdan keyin urinib koʻring.")

def translate_google(texts, lang):
    """Google Translate, many lines per request (joined by newlines), line by line if that fails."""
    from deep_translator import GoogleTranslator
    gt = GoogleTranslator(source=lang if lang in NLLB_CODES else "auto", target="uz")

    def one(t):
        for attempt in range(3):
            try:
                return gt.translate(t) or ""
            except Exception:
                time.sleep(1 + attempt * 2)
        return ""

    out, chunk = [], []
    def flush():
        if not chunk:
            return
        res = None
        try:
            res = (gt.translate("\n".join(chunk)) or "").split("\n")
        except Exception:
            pass
        if res is None or len(res) != len(chunk):
            res = [one(t) for t in chunk]
        out.extend(res); chunk.clear()
    for t in texts:
        if sum(len(c) + 1 for c in chunk) + len(t) > 4000:
            flush()
        chunk.append(t.replace("\n", " "))
    flush()
    return [clean_repeats(o) for o in out]

def translate_all(texts, lang, progress):
    if LIGHT:
        r = translate_google([fix_names(t) for t in texts], lang)
        progress(1)
        return r
    tok, model = nllb()
    import torch
    tok.src_lang = NLLB_CODES.get(lang, "eng_Latn")
    uz_id = tok.convert_tokens_to_ids("uzn_Latn")

    def gen(batch, sample=False):
        inp = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
        with MT_LOCK, torch.no_grad():
            out = model.generate(**inp, forced_bos_token_id=uz_id,
                                 max_new_tokens=int(inp["input_ids"].shape[1] * 2 + 10),
                                 num_beams=1 if sample else 4, do_sample=sample, top_p=0.9,
                                 no_repeat_ngram_size=3, repetition_penalty=1.2)
        return [clean_repeats(t) for t in tok.batch_decode(out, skip_special_tokens=True)]

    srcs = [fix_names(t) for t in texts]
    result = []
    for i in range(0, len(srcs), 8):
        result += gen(srcs[i:i + 8])
        progress(len(result) / max(len(srcs), 1))
    for i, (s, u) in enumerate(zip(srcs, result)):
        if looks_broken(s, u):
            for _ in range(2):
                new = gen([s], sample=True)[0]
                if not looks_broken(s, new):
                    result[i] = new
                    break
    return result

def pick_voices(wav16k, segs, mode):
    if mode == "man":
        return [VOICE_MAN] * len(segs)
    if mode == "deep":
        return [VOICE_DEEP] * len(segs)
    if mode == "woman":
        return [VOICE_WOMAN] * len(segs)
    try:
        import numpy as np, librosa
    except ImportError:                       # light build: no pitch detection
        return [VOICE_MAN] * len(segs)
    y, sr = librosa.load(wav16k, sr=16000)
    voices = []
    for s in segs:
        part = y[int(s["start"] * sr):int(s["end"] * sr)]
        v = None
        if len(part) > sr // 4:
            f0 = librosa.yin(part, fmin=60, fmax=400, sr=sr)
            rms = librosa.feature.rms(y=part)[0]
            n = min(len(f0), len(rms))
            f0, rms = f0[:n], rms[:n]
            voiced = f0[(rms > np.median(rms)) & (f0 > 65) & (f0 < 390)]
            if len(voiced) >= 5:
                v = VOICE_WOMAN if float(np.median(voiced)) > PITCH_LIMIT else VOICE_MAN
        voices.append(v)
    # one speaker most of the time: smooth by the majority, fill unknowns
    known = [v for v in voices if v]
    major = max(set(known), key=known.count) if known else VOICE_MAN
    return [v or major for v in voices]

async def _tts(text, voice, path, volume="+0%", rate="+0%"):
    import edge_tts
    pitch = "+0Hz"
    if voice.endswith("|deep"):                       # deep narrator: lower pitch, a little slower and calmer
        voice, pitch = voice.split("|")[0], "-20Hz"           # low chest voice
        text = re.sub(r"\s*[—–]\s*", " — ", text)            # dashes and commas give the breath pauses
        try:
            rate = f"{int(rate.rstrip('%')) - 6:+d}%"        # unhurried
        except ValueError:
            pass
    await edge_tts.Communicate(text, voice, volume=volume, rate=rate, pitch=pitch).save(path)

def tts(text, voice, path, volume="+0%", rate="+0%"):
    for attempt in range(4):
        try:
            asyncio.run(_tts(text, voice, path, volume, rate))
            if os.path.getsize(path) > 0:
                return True
        except Exception:
            time.sleep(2 + attempt * 2)
    return False

def build_voice_track(jdir, segs, uz_lines, voices, total_ms, progress):
    from pydub import AudioSegment
    RATE = 44100
    track = AudioSegment.silent(duration=total_ms + 3000, frame_rate=RATE).set_channels(1)
    made = 0
    for i, (s, uz) in enumerate(zip(segs, uz_lines)):
        progress((i + 1) / max(len(segs), 1))
        if not uz.strip(" ."):
            continue
        f = os.path.join(jdir, f"s{i}.mp3")
        if not tts(uz, voices[i], f):
            continue
        clip = AudioSegment.from_mp3(f).set_frame_rate(RATE).set_channels(1)
        start = int(s["start"] * 1000)
        nxt = int(segs[i + 1]["start"] * 1000) if i + 1 < len(segs) else start + len(clip) + 1000
        slot = max(nxt - start, 500)
        if len(clip) > slot:
            sp = min(len(clip) / slot, 1.6)
            fast = os.path.join(jdir, f"f{i}.mp3")
            run(["ffmpeg", "-y", "-loglevel", "error", "-i", f, "-filter:a", f"atempo={sp:.2f}", fast])
            clip = AudioSegment.from_mp3(fast).set_frame_rate(RATE).set_channels(1)
        track = track.overlay(clip, position=start)
        made += 1
    out = os.path.join(jdir, "voice.wav")
    track[:total_ms].export(out, format="wav")
    return out, made

def mix(video, voice_wav, out_mp4, has_audio):
    # Uzbek voice: compressed + evened out so it is loud and clear; original sound kept quiet
    vchain = "acompressor=threshold=-26dB:ratio=4:attack=5:release=60,dynaudnorm=f=150:g=15"
    if has_audio:
        fc = (f"[1:a]{vchain}[v];[0:a]volume=-24dB[b];"
              "[v][b]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[a]")
    else:
        fc = f"[1:a]{vchain},alimiter=limit=0.95[a]"
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", voice_wav,
         "-filter_complex", fc, "-map", "0:v:0", "-map", "[a]",
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-ar", "44100",
         "-movflags", "+faststart", "-shortest", out_mp4])

def ts(t):
    return f"{int(t // 3600):02}:{int(t % 3600 // 60):02}:{t % 60:06.3f}".replace(".", ",")

# ---------------------------------------------------------------- job runner
def set_job(jid, **kw):
    jobs[jid].update(kw)
    jobs[jid]["updated"] = time.time()

def process(jid):
    j = jobs[jid]
    jdir = j["dir"]
    src = j["input"]

    def stage(lo, hi, msg):
        def p(frac):
            set_job(jid, progress=int(lo + (hi - lo) * min(max(frac, 0), 1)), message=msg)
        p(0)
        return p

    dur, has_video, has_audio = media_info(src)
    if not has_video:
        raise RuntimeError("Faylda video topilmadi.")
    if not has_audio:
        raise RuntimeError("Videoda ovoz yoʻq — tarjima qilinadigan nutq topilmadi.")
    if dur > MAX_MINUTES * 60:
        raise RuntimeError(f"Video juda uzun. Hozircha eng koʻpi {MAX_MINUTES} daqiqa.")

    p = stage(2, 35, "Nutq tanilmoqda…")
    wav = os.path.join(jdir, "a16k.wav")
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", "16000", wav])
    segs, lang = transcribe(wav)
    p(1)
    if not segs:
        raise RuntimeError("Videoda nutq topilmadi.")
    if lang == "uz":
        raise RuntimeError("Video allaqachon oʻzbek tilida.")

    p = stage(35, 40, "Ovoz turi aniqlanmoqda…")
    voices = pick_voices(wav, segs, j["voice"])
    p(1)

    p = stage(40, 65, "Tarjima qilinmoqda…")
    uz = translate_all([s["text"] for s in segs], lang, p)
    uz_lines = [use_loanwords(normalize_uz(u), sg["text"]) for u, sg in zip(uz, segs)]
    if j.get("style") != "formal":
        uz_lines = [informal_uz(u) for u in uz_lines]

    p = stage(65, 90, "Oʻzbekcha ovoz yaratilmoqda…")
    spoken = [speak_names(u, s["text"]) for s, u in zip(segs, uz_lines)]
    voice_wav, made = build_voice_track(jdir, segs, spoken, voices, int(dur * 1000), p)
    if made == 0:
        raise RuntimeError("Ovoz yaratib boʻlmadi. Birozdan keyin qayta urinib koʻring.")

    p = stage(90, 99, "Video yigʻilmoqda…")
    out = os.path.join(jdir, "dubbed.mp4")
    mix(src, voice_wav, out, has_audio)
    with open(os.path.join(jdir, "dubbed_uz.srt"), "w", encoding="utf-8") as f:
        for n, (s, u) in enumerate(zip(segs, uz_lines), 1):
            f.write(f"{n}\n{ts(s['start'])} --> {ts(s['end'])}\n{u}\n\n")
    with open(os.path.join(jdir, "lines.json"), "w", encoding="utf-8") as f:
        json.dump([{"start": s["start"], "end": s["end"], "src": s["text"], "uz": u}
                   for s, u in zip(segs, uz_lines)], f, ensure_ascii=False, indent=1)
    set_job(jid, state="done", progress=100, message="Tayyor!", lang=lang,
            lines=len(segs), voiced=made)

def worker():
    while True:
        jid = job_queue.get()
        try:
            set_job(jid, state="working", message="Boshlanmoqda…")
            process(jid)
        except Exception as e:
            set_job(jid, state="error", error=str(e)[:500], message="Xatolik")
        finally:
            j = jobs.get(jid)
            if j:
                for name in os.listdir(j["dir"]):
                    if name.startswith(("s", "f")) and name.endswith(".mp3"):
                        try: os.remove(os.path.join(j["dir"], name))
                        except OSError: pass

def janitor():
    while True:
        time.sleep(600)
        cutoff = time.time() - KEEP_HOURS * 3600
        for jid, j in list(jobs.items()):
            if j["updated"] < cutoff and j["state"] in ("done", "error"):
                shutil.rmtree(j["dir"], ignore_errors=True)
                jobs.pop(jid, None)

# ---------------------------------------------------------------- YouTube live dub
# The phone plays the video in YouTube's own player; the server only reads the video's
# subtitles, translates them and makes one short Uzbek voice clip per line.
# Nothing is downloaded from YouTube except the subtitle text.
YT_MAX_LINES = 8000            # about 3 hours and more
yt_jobs = {}          # jid -> job
yt_cache = {}         # (video_id, voice) -> jid
yt_queue = queue.Queue()
NOISE = re.compile(r"\[(?:music|musiqa|applause|laughter|__|[^\]]{0,20})\]|♪+|&gt;&gt;|>>", re.I)

def yt_id(text):
    m = re.search(r"(?:youtu\.be/|youtube\.com/(?:watch\?(?:.*&)?v=|shorts/|embed/|live/|v/))"
                  r"([A-Za-z0-9_-]{11})", text or "")
    if m:
        return m.group(1)
    t = (text or "").strip()
    return t if re.fullmatch(r"[A-Za-z0-9_-]{11}", t) else None

def get_captions(vid):
    """Best subtitles for the video: Uzbek if it has them, else a language NLLB knows,
    hand-made before automatic. Returns (snippets, lang)."""
    from youtube_transcript_api import YouTubeTranscriptApi
    import youtube_transcript_api as yta
    try:
        tl = YouTubeTranscriptApi().list(vid)
    except (yta.TranscriptsDisabled, yta.NoTranscriptFound):
        raise RuntimeError("Bu videoda subtitr yoʻq. Uni «Mening videom» orqali yuklang.")
    except (yta.RequestBlocked, yta.IpBlocked):
        raise RuntimeError("YouTube serverni vaqtincha blokladi. Birozdan keyin urinib koʻring.")
    except yta.VideoUnavailable:
        raise RuntimeError("Video topilmadi yoki yopiq.")
    tr = list(tl)
    known = ["uz"] + list(NLLB_CODES)
    pick = None
    for gen in (False, True):
        for code in known:
            pick = next((t for t in tr if t.is_generated == gen and t.language_code.split("-")[0] == code), None)
            if pick:
                break
        if pick:
            break
    if pick is None:
        trans = next((t for t in tr if t.is_translatable), None)
        if trans is None:
            raise RuntimeError("Bu video tili hozircha qoʻllab-quvvatlanmaydi.")
        pick = trans.translate("en")
    snippets = [{"start": float(x.start), "dur": float(x.duration), "text": x.text}
                for x in pick.fetch()]
    return snippets, pick.language_code.split("-")[0]

# ---- songs and sounds are never dubbed: only what people SAY is translated ----
_NOTE = "♪♫♩♬🎵🎶"
_TAGS = re.compile(r"\[[^\]]{0,120}\]|【[^】]{0,60}】")                      # [Music], [door slams], [in Spanish]
_SOUND_WORD = re.compile(
    r"\b(?:music|song|sing(?:s|ing)|hum(?:s|ming)|laugh\w*|chuckl\w*|giggl\w*|sigh\w*|gasp\w*|cough\w*|sneez\w*|sniff\w*|"
    r"sob(?:s|bing)|cry(?:ing)|cries|scream\w*|shout(?:s|ing)|yell(?:s|ing)|groan\w*|moan\w*|grunt\w*|pant(?:s|ing)|breath(?:es|ing)|exhales?|inhales?|"
    r"applau\w*|clap(?:s|ping)|cheer(?:s|ing)|crowd|audience|whistl\w*|bark\w*|growl\w*|meow\w*|chirp\w*|"
    r"slams?|creak\w*|bang(?:s|ing)|knock(?:s|ing)|beep\w*|buzz\w*|ring(?:s|ing)|thunder|explosions?|explod\w*|gunshots?|gunfire|"
    r"sirens?|honk\w*|engine|footsteps|static|silence|inaudible|indistinct|chatter|"
    r"музыка|песня|по[её]т|смех|сме[её]тся|аплодисменты|вздыхает|крик\w*|кашляет|стук|"
    r"música|canción|risas?|ríe|aplausos|suspira|grita\w*|risos|música|palmas|musique|rires?|applaudissements|musik|lachen|"
    r"müzik|gülüyor|alkış\w*|musiqa|kulgi|qarsaklar)\b|音楽|笑|拍手|歓声|ため息|موسيقى|ضحك|تصفيق", re.I)
_LAUGH = re.compile(r"(?<![\w'’-])(?:(?:b?w?a?h[ae]h[ae](?:h[ae]?)*|h[ae](?:[\s,-]+h[ae])+|(?:ха|хе|ja|je)(?:[\s,-]+(?:ха|хе|ja|je)){2,}|"
                    r"(?:ja|je){2,}j?|[ао]?(?:ха|хе){2,}х?|ع?ه{3,}|a{3,}r*g*h+|a{4,}|o{4,}h*|e{4,}k*|"
                    r"(la|na|da|doo|sha)(?:[\s,-]+\1){2,}|m+h*m+[\s-]?h+m+|[a-z]?z{3,}|sh{2,}))(?![\w'’-])\s*,?", re.I)

def _drop_parens(m):
    body = m.group(1).strip()
    # (LAUGHS), (door creaks): a sound. "(which is true)": the speaker's own words, kept
    letters = [c for c in body if c.isalpha()]
    caps = len(letters) > 3 and all(c == c.upper() for c in letters) and any(c != c.lower() for c in letters)
    return " " if not body or caps or (len(body.split()) <= 5 and not re.match(r"(?:i|you|he|she|we|they|it)\b", body, re.I) and _SOUND_WORD.search(body)) else m.group(0)

def only_speech(snips):
    """Takes songs (text between music notes) and sounds ([door slams], (laughs), *sighs*, ha-ha-ha) out of the
    subtitles, so nothing is translated or voiced there and the video's own sound is heard."""
    def is_note(c):
        return c in _NOTE
    texts = [str(x.get("text") or "") for x in snips]
    notes = [[k for k, c in enumerate(t) if is_note(c)] for t in texts]
    def words(t):
        return bool(re.search(r"\w", _TAGS.sub("", t)))
    drop_to = -1                                     # pieces up to this one are the middle of a song
    out = []
    for i, (x, t, nt) in enumerate(zip(snips, texts, notes)):
        if i <= drop_to and not nt:
            continue
        if nt:
            a, b = nt[0], nt[-1]
            before, after = t[:a], t[b + 1:]
            if a == b:
                if i <= drop_to:                     # "…last words ♪": the song that started earlier ends here
                    t = after
                elif words(after):                   # "♪ first words": a song starts
                    t = before
                    for k in range(i + 1, min(i + 7, len(snips))):
                        if notes[k]:
                            if words(texts[k][:notes[k][0]]) and len(notes[k]) == 1 and not words(texts[k][notes[k][0] + 1:]):
                                drop_to = k          # its closing note
                            break
                else:                                # a note alone, or after a sentence: only the note goes
                    t = before
            else:
                # "Hello ♪ la la ♪ bye": the words outside the notes are speech
                t = before + " " + after
        t = _TAGS.sub(" ", t)
        t = re.sub(r"[(（]([^()（）]{0,120})[)）]", _drop_parens, t)
        t = re.sub(r"\*([^*]{1,40})\*", lambda m: " " if _SOUND_WORD.search(m.group(1)) else m.group(1), t)
        t = _LAUGH.sub(" ", t)
        t = re.sub(r"\s+([,.!?…])", r"\1", t)
        t = re.sub(r",+([.!?…])", r"\1", t)
        t = re.sub(r"^[\s,.!?…-]+(?=\w)", "", t)
        if re.search(r"\w", t):
            out.append({**x, "text": t})
    return out

FILLER = re.compile(r"(?:u+m+|u+h+|u+h+m+|e+r+m+|h+m+|m+h*m+)[,.]?", re.I)

_CJK = re.compile(r"[\u3000-\u30ff\u3400-\u9fff\uff00-\uffef]")
def _join_words(ws):
    """Japanese and Chinese are written without spaces between words."""
    out = ""
    for w in ws:
        out += w if (out and _CJK.search(out[-1]) and _CJK.search(w[:1])) else ((" " if out else "") + w)
    return out

def merge_lines(snips):
    """Cut the subtitles into whole sentences, each with the time its first word is spoken.
    Caption pieces split sentences anywhere ("...and when I get them," / "I can be better"),
    and half sentences translate badly, so words are re-joined and split at . ! ? instead.
    Captions without punctuation (YouTube's automatic ones) are split at pauses."""
    words = []                                   # (word, time it is spoken)
    for s in only_speech(snips):
        t = NOISE.sub(" ", s["text"].replace("\n", " "))
        ws = re.sub(r"\s+", " ", t).strip().split()
        dur = max(s["dur"], 0.3)
        for k, w in enumerate(ws):
            if FILLER.fullmatch(w):
                continue                                 # "um", "uh": nothing to translate
            words.append((w, s["start"] + dur * k / max(len(ws), 1)))
    if not words:
        return []
    punctuated = sum(bool(re.search(r"[.!?…。！？؟]$", w)) for w, _ in words) >= max(2, len(words) // 60)
    max_len, max_words = (14.0, 40) if punctuated else (7.0, 20)
    short = re.compile(r"^(mr|mrs|ms|dr|st|vs|jr|sr|etc|no)\.$", re.I)   # not sentence ends

    lines, cur = [], []
    def flush():
        if cur:
            lines.append({"start": cur[0][1], "end": cur[-1][1] + 0.6,
                          "text": _join_words([w for w, _ in cur])})
            cur.clear()
    for i, (w, t) in enumerate(words):
        if cur and not punctuated and t - cur[-1][1] > 1.2:
            flush()                                      # a pause ends a line in unpunctuated captions
        elif cur and t - cur[-1][1] > 6:
            flush()                                      # a song or a long silence in between: not one sentence
        cur.append((w, t))
        ends = bool(re.search(r"[.!?…。！？؟][\"')\]」』]*$", w)) and not short.match(w)
        too_long = cur[-1][1] - cur[0][1] > max_len or len(cur) >= max_words
        if ends and (len(cur) >= 3 or (_CJK.search(w) and len(_join_words([x for x, _ in cur])) >= 5)):
            flush()
        elif too_long:
            # cut after the last comma if there is one, so the line still reads naturally
            cut = max((k for k, (x, _) in enumerate(cur[:-1]) if x.endswith((",", ";", ":", "、", "，", "،", "؛"))), default=None)
            if cut is not None and cut >= 3:
                rest = cur[cut + 1:]
                del cur[cut + 1:]
                flush()
                cur.extend(rest)
            else:
                flush()
    flush()
    # very short pieces ("Oh." / "Yeah.") join the next line
    out = []
    for l in lines:
        prev = out[-1]["text"] if out else ""
        size = len(prev.split()) if not _CJK.search(prev) else len(prev) // 3
        if out and size < 3 and l["start"] - out[-1]["end"] < 1.0:
            out[-1]["text"] += " " + l["text"]
            out[-1]["end"] = l["end"]
        else:
            out.append(l)
    for a, b in zip(out, out[1:]):
        a["end"] = min(a["end"], b["start"])
    return out[:YT_MAX_LINES]

def loud_clip(src, dst):
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-af",
         "acompressor=threshold=-24dB:ratio=3:attack=5:release=60,loudnorm=I=-13:TP=-1",
         "-ar", "44100", "-ac", "1", "-b:a", "96k", dst])

def yt_process(jid):
    j = yt_jobs[jid]
    j.update(state="working", message="Subtitrlar olinmoqda…")
    merged = False
    if j.get("captions"):                      # sent by the phone app (YouTube blocks most servers)
        snips, lang, merged = j["captions"]
    else:
        snips, lang = get_captions(j["vid"])
    lines = snips if merged else merge_lines(snips)
    if not lines:
        raise RuntimeError("Bu videoda gapirilgan soʻz topilmadi: faqat musiqa yoki tovushlar bor.")
    if j.get("stream"):                        # the phone is still translating the rest: lines keep arriving
        lines = j["src_lines"]
        j.update(lang=lang, message="Tarjima va ovoz…")
    else:
        j.update(total=len(lines), lang=lang, message="Tarjima va ovoz…")
    voice = voice_of(j["voice"])
    from concurrent.futures import ThreadPoolExecutor

    def make_clip(n, l, u):
        # loud straight from the voice service: re-encoding every clip with ffmpeg was the slowest
        # step on the small free server (about 2 s per sentence)
        clip = os.path.join(j["dir"], f"c{n}.mp3")
        if not u.strip(" ."):
            return False
        # speak a little faster when the sentence has little time, so the voice fits its place in the video
        # (the voice service keeps the voice natural; speeding up on the phone sounds rushed)
        nxt = lines[n + 1]["start"] if n + 1 < len(lines) else l["end"] + 0.5
        slot = max(nxt - l["start"], 0.8)
        speed = int(min(20, max(0, (len(u) / 13.0 / slot - 1) * 100 + 5)))
        text = speak_names(u, l.get("src", l["text"]))
        ok = tts(text, voice, clip, "+100%", f"+{speed}%")
        # check the real length: if the voice is still longer than the time the speaker talks,
        # make it again a bit faster so it ends together with the original line
        try:
            if ok:
                dur = _mp3_seconds(clip) - 0.15
                if dur > slot * 1.15 and speed < 30:
                    s2 = int(min(30, (1 + speed / 100.0) * dur / slot * 100 - 100 + 2))
                    if s2 > speed + 3:
                        ok = tts(text, voice, clip, "+100%", f"+{s2}%") or ok
        except Exception:
            pass
        return ok

    # Voices are made by 10 workers at once, while the next sentences are already being translated,
    # and every sentence is handed to the phone the moment its voice is ready (in order).
    from collections import deque
    pending = deque()                                          # (n, line, text, future) in order

    plock = threading.Lock()

    def publish(block=False):
        with plock:
            while pending and (block or pending[0][3].done()):
                publish_one()

    def publish_one():
            n, l, u, fut = pending.popleft()
            try:
                ok = bool(fut.result())
            except Exception:
                ok = False
            j["lines"].append({"n": n, "start": round(l["start"], 2), "end": round(l["end"], 2),
                               "src": l.get("src", l["text"]), "uz": u, "audio": ok})
            j["updated"] = time.time()
            j["progress"] = min(99, int(len(j["lines"]) / max(j.get("total") or len(lines), 1) * 100))

    stop_pub = threading.Event()

    def publisher():                                           # hands ready sentences to the phone at once,
        while not stop_pub.is_set() and yt_jobs.get(jid) is j and j.get("state") != "error":   # even while the next ones are translated
            publish()
            time.sleep(0.1)

    threading.Thread(target=publisher, daemon=True).start()
    def size_at(b):
        return 4 if b == 0 else (12 if b < 16 else (40 if GEMINI_KEY else 10))   # small first batch: voice starts in seconds

    ai_pool = ThreadPoolExecutor(max_workers=2)                # the next batch is translated while this one is voiced
    ahead = {}

    def ai_for(b, n):
        prt = lines[b:b + n]
        if not (GEMINI_KEY and (lang != "uz" or any(l.get("src") for l in prt))):
            return None
        ctx = [l.get("src", l["text"]) for l in lines[max(0, b - 4):b]]
        budgets = []
        for i, l in enumerate(prt):                       # how much Uzbek fits in the time this person talks
            nx = lines[b + i + 1]["start"] if b + i + 1 < len(lines) else l["end"] + 0.6
            room = max(nx - l["start"], 0.8)
            budgets.append(max(12, int(room * 14.5)))     # ~14.5 letters/second, a little faster than normal speech
        return ai_translate([l.get("src", l["text"]) for l in prt], ctx, j.get("style", "informal"),
                            j.get("src_lang") or ("en" if lang == "uz" else lang), budgets, j.get("voice") == "deep")

    def prefetch(b):
        n = size_at(b)
        if GEMINI_KEY and b not in ahead and b + n <= len(lines):   # only whole batches
            ahead[b] = (n, ai_pool.submit(ai_for, b, n))

    with ThreadPoolExecutor(max_workers=16) as pool:               # 16 clips at the same time
        i, idle = 0, time.time()
        while True:
            publish()
            if i >= len(lines):
                if not j.get("stream") or j.get("final"):
                    break
                if time.time() - j.get("last_push", idle) > 900:   # nothing new for 15 minutes: finish
                    j["total"] = len(lines)
                    break
                time.sleep(0.2)
                if time.time() - j.get("seen", time.time()) <= 180:
                    continue
            idle = time.time()
            if time.time() - j.get("seen", time.time()) > 180:
                # nobody has asked about this video for 3 minutes: stop and free the server.
                # If the phone comes back it gets "not found" and starts the job again.
                stop_pub.set()
                ai_pool.shutdown(wait=False, cancel_futures=True)
                for p in list(pending):
                    p[3].cancel()
                yt_jobs.pop(jid, None)
                yt_cache.pop((j["vid"], j["voice"], j.get("style")), None)
                shutil.rmtree(j["dir"], ignore_errors=True)
                return
            while len(pending) > 80:                               # far ahead already: let the voices catch up
                time.sleep(0.2)
                publish()
            size = size_at(i)
            part = lines[i:i + size]
            base = i
            i += len(part)
            pre = ahead.pop(base, None)
            if pre is None and GEMINI_KEY:                         # this batch first, then the next two in parallel
                pre = (len(part), ai_pool.submit(ai_for, base, len(part)))
            prefetch(i)
            prefetch(i + size_at(i))
            src = [l["text"] for l in part]
            orig = [l.get("src", l["text"]) for l in part]          # the speaker's own words
            ai = None
            if pre and pre[0] == len(part):
                ai = pre[1].result()
            if ai:
                uz, lang_used = ai, "ai"
            else:
                lang_used = lang
                if lang == "uz" and any(not (l["text"] or "").strip() and l.get("src") for l in part):
                    miss = [k for k, l in enumerate(part) if not (l["text"] or "").strip() and l.get("src")]
                    tr = translate_all([part[k]["src"] for k in miss], j.get("src_lang") or "en", lambda f: None)
                    src = list(src)
                    for k, x in zip(miss, tr):
                        src[k] = x or ""
                    lang_used = "en"
                uz = src if lang == "uz" else translate_all(protect_names([passive_to_active(plain_idioms(x)) for x in src])
                                                            if lang == "en" else [foreign_idioms(x, lang) for x in src],
                                                            lang, lambda f: None)
            if not ai and lang != "uz" and not any((u or "").strip() for u in uz):
                raise RuntimeError("Tarjima xizmati javob bermadi. Ilovadan foydalaning yoki keyinroq urinib koʻring.")
            texts = []
            for l, u in zip(part, uz):
                u = use_loanwords(normalize_uz(u), l.get("src", l["text"]))
                if j.get("style") != "formal" and lang_used != "ai":
                    u = informal_uz(u)
                texts.append(u)
            with plock:
                for k, (l, u) in enumerate(zip(part, texts)):
                    pending.append((base + k, l, u, pool.submit(make_clip, base + k, l, u)))
            publish()
        stop_pub.set()
        publish(block=True)
    ai_pool.shutdown(wait=False, cancel_futures=True)
    j.update(state="done", progress=100, message="Tayyor!")

def yt_worker():
    while True:
        jid = yt_queue.get()
        try:
            yt_process(jid)
        except Exception as e:
            j = yt_jobs.get(jid)
            if j:
                j.update(state="error", error=str(e)[:400], message="Xatolik")
                yt_cache.pop((j["vid"], j["voice"], j.get("style")), None)

def yt_janitor():
    while True:
        time.sleep(900)
        cutoff = time.time() - 24 * 3600     # translated videos stay ready for a day
        for jid, j in list(yt_jobs.items()):
            if j["updated"] < cutoff and j["state"] in ("done", "error"):
                shutil.rmtree(j["dir"], ignore_errors=True)
                yt_jobs.pop(jid, None)
                yt_cache.pop((j["vid"], j["voice"], j.get("style")), None)

threading.Thread(target=worker, daemon=True).start()
threading.Thread(target=janitor, daemon=True).start()
threading.Thread(target=yt_worker, daemon=True).start()
threading.Thread(target=yt_worker, daemon=True).start()       # two videos can be prepared at once
threading.Thread(target=yt_janitor, daemon=True).start()

# ---------------------------------------------------------------- API
@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...), voice: str = Form("auto")):
    if not UPLOAD_ON:
        raise HTTPException(503, "Bu serverda video yuklash rejimi yoqilmagan. YouTube havolasidan foydalaning.")
    return await _new_job(file, voice)

@app.post("/share")
async def share_target(file: Optional[UploadFile] = File(None), text: str = Form(""),
                       url: str = Form(""), title: str = Form("")):
    """Android 'Share' menu. A YouTube link opens the live-dub player; a video file starts a job."""
    vid = yt_id(" ".join([url, text, title]))
    if vid:
        return RedirectResponse(f"/?yt={vid}", status_code=303)
    if file is not None and file.filename and UPLOAD_ON:
        r = await _new_job(file, "auto")
        return RedirectResponse(f"/?job={r['job_id']}", status_code=303)
    return RedirectResponse("/?shared=bad", status_code=303)

@app.get("/sw.js")
def service_worker():
    return FileResponse(os.path.join(HERE, "static", "sw.js"), media_type="application/javascript")

async def _new_job(file: UploadFile, voice: str):
    if voice not in ("auto", "man", "woman"):
        voice = "auto"
    jid = uuid.uuid4().hex[:12]
    jdir = os.path.join(WORK, jid)
    os.makedirs(jdir)
    ext = os.path.splitext(file.filename or "")[1].lower() or ".mp4"
    path = os.path.join(jdir, "input" + ext)
    size = 0
    with open(path, "wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_MB * (1 << 20):
                f.close(); shutil.rmtree(jdir, ignore_errors=True)
                raise HTTPException(413, f"Fayl juda katta (eng koʻpi {MAX_MB} MB).")
            f.write(chunk)
    jobs[jid] = {"dir": jdir, "input": path, "voice": voice, "state": "queued",
                 "progress": 0, "message": "Navbatda…", "error": None, "updated": time.time()}
    job_queue.put(jid)
    return {"job_id": jid, "queue_position": job_queue.qsize()}

def _job(jid):
    j = jobs.get(jid)
    if not j:
        raise HTTPException(404, "Topilmadi (muddati oʻtgan boʻlishi mumkin).")
    return j

@app.get("/api/jobs/{jid}")
def job_status(jid: str):
    j = _job(jid)
    return {k: j.get(k) for k in ("state", "progress", "message", "error", "lang", "lines", "voiced")}

@app.get("/api/jobs/{jid}/video")
def job_video(jid: str):
    j = _job(jid)
    if j["state"] != "done":
        raise HTTPException(409, "Hali tayyor emas.")
    return FileResponse(os.path.join(j["dir"], "dubbed.mp4"), media_type="video/mp4",
                        filename=f"uzbek_{jid}.mp4")

@app.get("/api/jobs/{jid}/srt")
def job_srt(jid: str):
    j = _job(jid)
    if j["state"] != "done":
        raise HTTPException(409, "Hali tayyor emas.")
    return FileResponse(os.path.join(j["dir"], "dubbed_uz.srt"), media_type="text/plain",
                        filename=f"uzbek_{jid}.srt")

@app.get("/api/jobs/{jid}/lines")
def job_lines(jid: str):
    j = _job(jid)
    if j["state"] != "done":
        raise HTTPException(409, "Hali tayyor emas.")
    with open(os.path.join(j["dir"], "lines.json"), encoding="utf-8") as f:
        return JSONResponse(json.load(f))

def parse_phone_captions(raw):
    """Subtitles fetched by the phone: {"lang": "en", "snippets": [{"start", "dur", "text"}]}."""
    try:
        d = json.loads(raw)
        lang = str(d.get("lang") or "en").split("-")[0][:5]
        merged = bool(d.get("merged"))
        snips = []
        for x in d["snippets"][:40000]:          # raw caption pieces of a 3-hour video
            t = str(x.get("text", ""))[:800]
            if not t.strip() and not (merged and str(x.get("src", "")).strip()):
                continue                                   # nothing at all on this line
            item = {"start": float(x["start"]), "dur": float(x.get("dur") or 0), "text": t}
            if merged:
                item["end"] = float(x.get("end", item["start"] + item["dur"]))
                item["src"] = str(x.get("src", t))[:800]
            snips.append(item)
    except Exception:
        raise HTTPException(400, "Subtitrlar notoʻgʻri.")
    if not snips:
        raise HTTPException(400, "Bu videoda gapirilgan soʻz topilmadi: faqat musiqa yoki tovushlar bor.")
    return snips, lang, merged

@app.post("/api/yt/merge")
def yt_merge(captions: str = Form(...)):
    """Phone app: join caption pieces into sentences before it translates them."""
    snips, lang, _ = parse_phone_captions(captions)
    lines = merge_lines(snips)
    texts = [fix_names(l["text"]) for l in lines]
    if lang.startswith("en"):
        texts = protect_names([passive_to_active(plain_idioms(t)) for t in texts])
    elif lang in FOREIGN_IDIOMS:
        texts = [foreign_idioms(t, lang) for t in texts]
    return {"lang": lang, "lines": [{"start": round(l["start"], 2), "end": round(l["end"], 2),
                                     "text": t} for l, t in zip(lines, texts)]}

@app.post("/api/yt")
def yt_start(url: str = Form(...), voice: str = Form("man"), captions: str = Form(""),
             style: str = Form("informal"), stream: str = Form(""), total: int = Form(0), src_lang: str = Form("")):
    vid = yt_id(url)
    if not vid:
        raise HTTPException(400, "Bu YouTube havolasi emas.")
    voice = voice if voice in ("woman", "deep") else "man"
    style = "formal" if style == "formal" else "informal"
    caps = parse_phone_captions(captions) if captions else None
    old = yt_cache.get((vid, voice, style))
    if old and old in yt_jobs and yt_jobs[old]["state"] != "error":
        return {"job_id": old, "video_id": vid}
    jid = uuid.uuid4().hex[:12]
    jdir = os.path.join(WORK, "yt_" + jid)
    os.makedirs(jdir)
    yt_jobs[jid] = {"dir": jdir, "vid": vid, "voice": voice, "state": "queued", "progress": 0,
                    "message": "Navbatda…", "error": None, "lines": [], "total": None,
                    "lang": None, "updated": time.time(), "captions": caps, "style": style,
                    "src_lang": (src_lang or "").split("-")[0][:5].lower() or None}
    if stream == "1" and caps and caps[2]:
        # the phone sends the first sentences now and the rest while the video is already playing
        yt_jobs[jid].update(stream=True, final=False, src_lines=list(caps[0]), total=max(total, len(caps[0])),
                            got=len(json.loads(captions).get("snippets", [])))
    yt_cache[(vid, voice, style)] = jid
    yt_queue.put(jid)
    return {"job_id": jid, "video_id": vid}

@app.post("/api/yt/{jid}/append")
def yt_append(jid: str, captions: str = Form(...), offset: int = Form(0), final: str = Form(""), total: int = Form(0)):
    """Phone: more translated sentences for a video that has already started."""
    j = yt_jobs.get(jid)
    if not j:
        raise HTTPException(404, "Topilmadi (muddati oʻtgan boʻlishi mumkin).")
    j["seen"] = time.time()
    if not j.get("stream"):
        return {"have": j.get("got", 0), "final": True}
    try:
        raw = json.loads(captions).get("snippets", [])
    except Exception:
        raise HTTPException(400, "Subtitrlar notoʻgʻri.")
    if total > 0:
        j["total"] = max(total, j.get("got", 0))
    got = j["got"]
    if offset <= got:                                    # repeated or overlapping send: keep only the new part
        new = raw[got - offset:]
        if new:
            try:
                snips = parse_phone_captions(json.dumps({"lang": "uz", "merged": True, "snippets": new}))[0]
            except HTTPException:
                snips = []                               # all empty lines: nothing to add
            j["src_lines"].extend(snips)
            j["got"] = got + len(new)
            j["last_push"] = time.time()
        if final == "1" and j["got"] >= offset + len(raw):
            j["final"] = True
    return {"have": j["got"], "final": bool(j.get("final"))}

def _yt(jid):
    j = yt_jobs.get(jid)
    if not j:
        raise HTTPException(404, "Topilmadi (muddati oʻtgan boʻlishi mumkin).")
    return j

@app.get("/api/yt/{jid}")
def yt_status(jid: str, since: int = 0):
    j = _yt(jid)
    j["seen"] = time.time()                     # the phone is still watching this video
    return {"state": j["state"], "progress": j["progress"], "message": j["message"],
            "error": j["error"], "total": j["total"], "lang": j["lang"], "video_id": j["vid"],
            "lines": j["lines"][max(since, 0):]}

@app.get("/api/yt/{jid}/clip/{n}")
def yt_clip(jid: str, n: int):
    j = _yt(jid)
    p = os.path.join(j["dir"], f"c{n}.mp3")
    if not os.path.exists(p):
        raise HTTPException(404, "Hali tayyor emas.")
    return FileResponse(p, media_type="audio/mpeg", headers={"Cache-Control": "max-age=86400"})

def _mp3_seconds(path):
    """Exact length of an MP3 by walking its frames (fast: only the 4-byte headers are read)."""
    br1 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]
    br2 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]
    sr_tab = {3: [44100, 48000, 32000], 2: [22050, 24000, 16000], 0: [11025, 12000, 8000]}
    with open(path, "rb") as f:
        data = f.read()
    k, secs = 0, 0.0
    if data[:3] == b"ID3" and len(data) > 10:
        k = 10 + ((data[6] & 0x7f) << 21 | (data[7] & 0x7f) << 14 | (data[8] & 0x7f) << 7 | (data[9] & 0x7f))
    n = len(data)
    while k + 4 <= n:
        if data[k] != 0xFF or (data[k + 1] & 0xE0) != 0xE0:
            k += 1
            continue
        ver = (data[k + 1] >> 3) & 3
        bi, si, pad = (data[k + 2] >> 4) & 15, (data[k + 2] >> 2) & 3, (data[k + 2] >> 1) & 1
        if ver == 1 or bi in (0, 15) or si == 3 or ((data[k + 1] >> 1) & 3) != 1:   # not a layer III frame
            k += 1
            continue
        sr = sr_tab[ver][si]
        kbps = (br1 if ver == 3 else br2)[bi]
        size = (144 if ver == 3 else 72) * kbps * 1000 // sr + pad
        if size < 5:
            k += 1
            continue
        secs += (1152 if ver == 3 else 576) / sr
        k += size
    return secs

_track_lock = threading.Lock()

@app.get("/api/yt/{jid}/audio")
def yt_audio(jid: str):
    """The whole Uzbek voice of the video as one MP3 file, each sentence at its own time (for listening offline)."""
    j = yt_jobs.get(jid)
    if not j:
        raise HTTPException(404, "Topilmadi (muddati oʻtgan boʻlishi mumkin).")
    j["seen"] = time.time()
    ready = [l for l in j["lines"] if l.get("audio") and os.path.exists(os.path.join(j["dir"], f"c{l['n']}.mp3"))]
    if not ready:
        raise HTTPException(400, "Hali ovoz tayyor emas.")
    out = os.path.join(j["dir"], f"uzbek_{len(ready)}.mp3")
    with _track_lock:
        if not os.path.exists(out):
            sil = os.path.join(j["dir"], "silence.mp3")
            if not os.path.exists(sil):
                run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", "30",
                     "-c:a", "libmp3lame", "-b:a", "48k", sil])
            rows, t = [], 0.0
            for l in ready:
                gap = l["start"] - t
                while gap > 0.05:                                   # silence until the sentence's own moment
                    d = min(gap, 29.0)
                    rows += [f"file '{sil}'", f"outpoint {d:.3f}"]
                    gap -= d
                    t += d
                f = os.path.join(j["dir"], f"c{l['n']}.mp3")
                rows.append(f"file '{f}'")
                t += _mp3_seconds(f)
            lst = os.path.join(j["dir"], "track.txt")
            with open(lst, "w") as fh:
                fh.write("\n".join(rows) + "\n")
            tmp = out + ".part.mp3"
            run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                 "-c", "copy", tmp])
            os.replace(tmp, out)
    name = f"uzbek_{j['vid']}.mp3"
    return FileResponse(out, media_type="audio/mpeg", filename=name,
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

@app.get("/api/yt/{jid}/srt")
def yt_srt(jid: str):
    j = _yt(jid)
    body = "".join(f"{k}\n{ts(l['start'])} --> {ts(max(l['end'], l['start'] + 1))}\n{l['uz']}\n\n"
                   for k, l in enumerate([x for x in j["lines"] if (x["uz"] or "").strip()], 1))
    return Response(body, media_type="text/plain; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="uzbek_{j["vid"]}.srt"'})


# ---------------------------------------------------------------- live translation (phone listens to any app)
# The phone sends a few seconds of sound at a time. Gemini hears it and answers with natural spoken Uzbek
# in one step; the server turns that into a voice clip and sends it straight back.
LIVE_CTX = {}          # session -> recent sentences, so each piece continues the last one
LIVE_STATS = {"ok": 0, "silent": 0, "fail": 0}

def ai_listen(wav, context, style="informal"):
    import urllib.request, urllib.error, base64
    tone = ("everyday spoken Uzbek, natural and warm, like a popular Uzbek YouTuber") if style != "formal" else \
           ("polite literary Uzbek, like a TV narrator, but natural")
    prompt = (
        "This audio is a few seconds of a video someone is watching on their phone. "
        "Listen to the speech and translate it into Uzbek (Latin script, use oʻ, gʻ, ʼ) for a live voice-over.\n"
        f"Style: {tone}.\n"
        "- Translate the meaning, not word by word; idioms and slang get the Uzbek expression people really use.\n"
        "- Names of people, brands and places stay names, written as they sound in Uzbek Latin.\n"
        "- The piece may start or end in the middle of a sentence: translate only what you hear in THIS audio, "
        "do not repeat the earlier lines.\n"
        "- This is a live dub: be BRIEF. Say the same meaning in fewer words than the original, drop fillers "
        "(um, you know, like, I mean) and repetitions, so it can be spoken quickly.\n"
        "- Translate only people TALKING. Never translate a song, singing, rap over music or lyrics, even when the words are clear, "
        "and never describe or imitate sounds (laughing, crying, screaming, noises, music). If someone talks while music plays, "
        "translate only the talking.\n"
        "- If nobody is talking (only music, singing, sounds or silence), or the speech is already Uzbek, "
        "return an empty src and an empty uz.\n"
        'Return ONLY JSON: {"src": "what was said", "uz": "Uzbek translation"}\n'
        + ("Earlier lines (context only): " + " | ".join(context) if context else ""))
    parts = [{"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(wav).decode()}}, {"text": prompt}]
    for attempt in range(2):
        cfg = {"temperature": 0.4, "responseMimeType": "application/json"}
        if _AI_NOTHINK[0]:
            cfg["thinkingConfig"] = {"thinkingBudget": 0} if re.search(r"gemini-2\.", _AI_MODEL[0]) else {"thinkingLevel": "minimal"}
        body = json.dumps({"contents": [{"parts": parts}], "generationConfig": cfg}).encode()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{_AI_MODEL[0]}:generateContent?key={GEMINI_KEY}"
        with _AI_LOCK:
            wait = _AI_LAST[0] + 1.0 - time.time()        # live pieces come every few seconds anyway
            if wait > 0:
                time.sleep(wait)
            _AI_LAST[0] = time.time()
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read().decode())
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            text = re.sub(r"^```(?:json)?|```$", "", text).strip()
            out = json.loads(text)
            if isinstance(out, list):
                out = out[0] if out else {}
            return {"src": str(out.get("src", "")).strip(), "uz": str(out.get("uz", "")).strip()}
        except urllib.error.HTTPError as e:
            AI_STATS["last_error"] = f"live HTTP {e.code}"
            if e.code == 400 and _AI_NOTHINK[0]:
                _AI_NOTHINK[0] = False
                continue
            if e.code == 404:
                m = _pick_model()
                if m and m != _AI_MODEL[0]:
                    _AI_MODEL[0] = m
                    continue
            if e.code in (429, 500, 502, 503):
                time.sleep(2)
                continue
            break
        except Exception as e:
            AI_STATS["last_error"] = "live " + str(e)[:100]
    return None

@app.post("/api/live")
def live_piece(audio: UploadFile = File(...), session: str = Form(""), style: str = Form("informal"),
               seq: int = Form(0), voice: str = Form("man"), dur: float = Form(0)):
    if not GEMINI_KEY:
        raise HTTPException(503, "Jonli tarjima uchun AI kaliti sozlanmagan.")
    wav = audio.file.read(3_000_000)
    if len(wav) < 8000:
        return {"uz": "", "audio": ""}
    session = re.sub(r"[^a-zA-Z0-9-]", "", session)[:40] or "anon"
    ctx = LIVE_CTX.get(session, [])
    res = ai_listen(wav, ctx[-3:], "formal" if style == "formal" else "informal")
    if res is None:
        LIVE_STATS["fail"] += 1
        return {"uz": "", "audio": "", "error": AI_STATS["last_error"]}
    uz = res["uz"]
    if res["src"]:
        LIVE_CTX[session] = (ctx + [res["src"]])[-6:]
    if len(LIVE_CTX) > 500:
        LIVE_CTX.clear()
    if not uz.strip(" .…"):
        LIVE_STATS["silent"] += 1
        return {"src": res["src"], "uz": "", "audio": ""}
    uz = normalize_uz(uz)
    path = os.path.join(WORK, f"live-{uuid.uuid4().hex}.mp3")
    # Uzbek is longer than English: speak faster so the voice fits the time of the original piece
    secs = dur or len(wav) / 32000
    need = len(uz) / 14.0                           # about 14 letters a second at normal speed
    rate = int(min(45, max(10, (need / max(secs, 1.0) - 1) * 100 + 10)))
    ok = tts(uz, voice_of(voice), path, "+100%", f"+{rate}%")
    audio_b64 = ""
    if ok and os.path.exists(path):
        import base64
        with open(path, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode()
        os.remove(path)
    LIVE_STATS["ok"] += 1
    return {"src": res["src"], "uz": uz, "audio": audio_b64}

@app.get("/api/ai/check")
def ai_check(model: str = ""):
    """Times one short translation; optional ?model= to try another model. Never shows the key."""
    if not GEMINI_KEY:
        return {"ai": False}
    if model:
        _AI_MODEL[0] = model
    t0 = time.time()
    out = ai_translate(["Hey guys, it was a piece of cake!"], [], "informal", "en")
    return {"model": _AI_MODEL[0], "no_thinking": _AI_NOTHINK[0], "seconds": round(time.time() - t0, 1),
            "result": out, "error": AI_STATS["last_error"]}

@app.get("/api/ai/models")
def ai_models():
    if not GEMINI_KEY:
        return {"ai": False}
    import urllib.request
    try:
        with urllib.request.urlopen(f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_KEY}&pageSize=200", timeout=20) as r:
            ms = json.loads(r.read().decode()).get("models", [])
        return [m["name"].split("/", 1)[-1] for m in ms if "generateContent" in m.get("supportedGenerationMethods", [])]
    except Exception as e:
        return {"error": str(e)[:120]}

@app.get("/api/health")
def health():
    return {"ok": True, "queued": job_queue.qsize(), "light": LIGHT, "upload": UPLOAD_ON,
            "ai": bool(GEMINI_KEY), "ai_model": _AI_MODEL[0] if GEMINI_KEY else None,
            "ai_ok": AI_STATS["ok"], "ai_fail": AI_STATS["fail"], "ai_error": AI_STATS["last_error"],
            "live": LIVE_STATS}

@app.get("/", response_class=HTMLResponse)
def home():
    with open(os.path.join(HERE, "index.html"), encoding="utf-8") as f:
        return f.read()

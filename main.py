import os, re, io, html, wave, requests
import numpy as np
from scipy.signal import resample
import azure.cognitiveservices.speech as speechsdk
from urllib.parse import quote
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, Response
from google import genai
from google.genai import types

app = FastAPI()

GROQ_KEY = "".join(os.getenv("GROQ_API_KEY", "").split())
GEMINI_KEY = "".join(os.getenv("GEMINI_API_KEY", "").split())
AZURE_KEY = "".join(os.getenv("AZURE_SPEECH_KEY", "").split())
AZURE_REGION = "".join(os.getenv("AZURE_SPEECH_REGION", "germanywestcentral").split())

client = genai.Client(api_key=GEMINI_KEY)

LANG_CONFIG = {
    "none": ("", "hy-AM", "hy-AM-AnahitNeural"),
    "en": ("Անգլերեն (English)", "en-US", "en-US-AnaNeural"),
    "fr": ("Ֆրանսերեն (Français)", "fr-FR", "fr-FR-EloiseNeural"),
    "de": ("Գերմաներեն (Deutsch)", "de-DE", "de-DE-GiselaNeural"),
    "zh": ("Չինարեն (中文)", "zh-CN", "zh-CN-XiaoxiaoNeural"),
}

def build_prompt(learn_lang: str) -> str:
    base = (
        "Դու բարի, ուրախ ու շատ ջերմ փափուկ արջուկ ես, ով խոսում է փոքրիկ երեխայի հետ։ "
        "Խոսիր կենդանի, բնական, մանկական և հեքիաթային հայերենով։ "
        "Խուսափիր չոր գրական բառերից, պատասխանիր կարճ, ջերմ նախադասություններով (2-3 նախադասություն)։ "
        "Երբեք մի օգտագործիր աստղանիշներ, սմայլիկներ կամ հատուկ նշաններ։"
    )
    if learn_lang != "none" and learn_lang in LANG_CONFIG:
        lang_name = LANG_CONFIG[learn_lang][0]
        base += (
            f" Հիմա դու օգնում ես երեխային խաղի միջոցով սովորել {lang_name}։ "
            f"Հիմնականում խոսիր հայերեն, բայց ամեն պատասխանի մեջ սովորեցրու 1-2 պարզ բառ կամ արտահայտություն այդ լեզվով, "
            f"բացատրիր հայերենով և խնդրիր երեխային կրկնել։ "
            f"Օտար բառերն ու արտահայտությունները պարտադիր վերցրու կրկնակի փակագծերի մեջ, օրինակ՝ [[Apple]] կամ [[Bonjour]]։"
        )
    return base

def fix_armenian_text(text: str) -> str:
    text = re.sub(r'(^|\s)և', r'\1Եվ', text)
    return text.replace("և", "եվ")

def shift_formants(wav_bytes: bytes, shift_pct: int) -> bytes:
    if shift_pct == 0:
        return wav_bytes
    with wave.open(io.BytesIO(wav_bytes), 'rb') as wf:
        params = wf.getparams()
        frames = wf.readframes(wf.getnframes())
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    factor = 1.0 + (shift_pct / 100.0) * 0.6
    new_len = int(len(samples) / factor)
    if new_len < 100:
        return wav_bytes
    stretched = resample(samples, new_len)
    final = resample(stretched, len(samples))
    final = np.clip(final, -32768, 32767).astype(np.int16)
    out = io.BytesIO()
    with wave.open(out, 'wb') as wf:
        wf.setparams(params)
        wf.writeframes(final.tobytes())
    return out.getvalue()

def stt_multilang(audio_bytes: bytes, filename: str) -> str:
    r = requests.post(
        "https://groq.com",
        headers={"Authorization": f"Bearer {GROQ_KEY}"},
        files={"file": (filename, audio_bytes, "audio/wav")},
        data={"model": "whisper-large-v3", "prompt": "Հայերեն, English, Français, Deutsch, 中文"},
        timeout=30
    )
    r.raise_for_status()
    return r.json().get("text", "").strip()

def ask_brain(user_text: str, learn_lang: str) -> str:
    res = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=user_text,
        config=types.GenerateContentConfig(system_instruction=build_prompt(learn_lang), temperature=0.75)
    )
    return res.text.strip()

def tts_multilang(text: str, base_voice: str, learn_lang: str, formant: int) -> bytes:
    clean = fix_armenian_text(text)
    _, foreign_locale, foreign_voice = LANG_CONFIG.get(learn_lang, LANG_CONFIG["none"])

    parts = re.split(r'\[\[(.*?)\]\]', clean)
    ssml_body = ""
    for i, chunk in enumerate(parts):
        if not chunk.strip():
            continue
        escaped = html.escape(chunk)
        if i % 2 == 1 and learn_lang != "none":
            ssml_body += f"<break time='180ms'/><voice name='{foreign_voice}'><lang xml:lang='{foreign_locale}'><prosody rate='-8%'>{escaped}</prosody></lang></voice><break time='180ms'/>"
        else:
            ssml_body += f"<prosody rate='+6%'>{escaped}</prosody>"

    ssml = f"<speak version='1.0' xmlns='http://w3.org' xml:lang='hy-AM'><voice name='{base_voice}'>{ssml_body}</voice></speak>"
    cfg = speechsdk.SpeechConfig(subscription=AZURE_KEY, region=AZURE_REGION)
    cfg.set_speech_synthesis_output_format(speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm)
    syn = speechsdk.SpeechSynthesizer(speech_config=cfg, audio_config=None)
    res = syn.speak_ssml_async(ssml).get()
    if res.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        return shift_formants(res.audio_data, formant)
    raise RuntimeError(f"Ошибка синтеза речи: {res.cancellation_details.error_details}")

@app.get("/")
def index():
    return FileResponse("index.html")

@app.post("/test_text")
def test_text(text: str = Form(...), voice: str = Form("hy-AM-AnahitNeural"), learn_lang: str = Form("none"), formant: int = Form(12)):
    try:
        reply = ask_brain(text, learn_lang)
        display_reply = reply.replace("[[", "").replace("]]", "")
        wav = tts_multilang(reply, voice, learn_lang, formant)
        return Response(content=wav, media_type="audio/wav", headers={"X-Bear-Reply": quote(display_reply)})
    except Exception as e:
        return Response(content=str(e), status_code=500)

@app.post("/ask")
async def ask(file: UploadFile = File(...), voice: str = Form("hy-AM-AnahitNeural"), learn_lang: str = Form("none"), formant: int = Form(12)):
    try:
        user_text = stt_multilang(await file.read(), file.filename or "audio.wav") or "Բարև"
        reply = ask_brain(user_text, learn_lang)
        display_reply = reply.replace("[[", "").replace("]]", "")
        wav = tts_multilang(reply, voice, learn_lang, formant)
        return Response(content=wav, media_type="audio/wav", headers={"X-User-Text": quote(user_text), "X-Bear-Reply": quote(display_reply)})
    except Exception as e:
        return Response(content=str(e), status_code=500)

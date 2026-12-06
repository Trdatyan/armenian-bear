import os, re, io, html, wave, requests
import numpy as np
from scipy.signal import butter, lfilter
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
    "none": "",
    "en": "Անգլերեն (English)",
    "fr": "Ֆրանսերեն (Français)",
    "de": "Գերմաներեն (Deutsch)",
    "zh": "Չինարեն (中文)",
}

def build_prompt(learn_lang: str) -> str:
    base = (
        "Դու բարի, ուրախ ու շատ ջերմ փափուկ արջուկ ես, ով խոսում է փոքրիկ երեխայի հետ։ "
        "Խոսիր կենդանի, բնական, մանկական և հեքիաթային հայերենով։ "
        "Խուսափիր չոր գրական բառերից, պատասխանիր կարճ, ջերմ նախադասություններով (2-3 նախադասություն)։ "
        "Օգտագործիր հայկական կետադրական նշաններ (՞, ՛, ։), որպեսզի ձայնդ հնչի արտահայտիչ։ "
        "Երբեք մի օգտագործիր աստղանիշներ, սմայլիկներ կամ հատուկ նշաններ։"
    )
    if learn_lang != "none" and learn_lang in LANG_CONFIG:
        lang_name = LANG_CONFIG[learn_lang]
        base += (
            f" Հիմա դու օգնում ես երեխային խաղի միջոցով սովորել {lang_name}։ "
            f"Հիմնականում խոսիր հայերեն, բայց ամեն պատասխանի մեջ սովորեցրու 1-2 պարզ բառ կամ արտահայտություն այդ լեզվով, "
            f"բացատրիր հայերենով և խնդրիր երեխային կրկնել։ "
            f"Օտար բառերը գրիր բնօրինակ տառերով (օրինակ՝ Apple, Bonjour), իսկ չինարեն բառերի համար գրիր հնչողությունը հայերեն տառերով։"
        )
    return base

def fix_armenian_text(text: str) -> str:
    text = re.sub(r'(^|\s)և', r'\1Եվ', text)
    return text.replace("և", "եվ")

def make_expressive_ssml(text: str, base_voice: str) -> str:
    clean = fix_armenian_text(text).replace("[[", "").replace("]]", "")
    # Разбиваем на предложения для живой интонации и естественного дыхания
    sentences = re.split(r'(?<=[։.!?])\s+', clean)
    body = ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        esc = html.escape(s)
        if "՞" in s or "?" in s:
            # Вопросительная, любопытная интонация
            body += f'<prosody pitch="+6Hz" rate="+4%" contour="(70%,+8Hz) (95%,+18Hz)">{esc}</prosody><break time="260ms"/>'
        elif "՛" in s or "!" in s:
            # Радостная, теплая интонация
            body += f'<prosody pitch="+8Hz" rate="+7%">{esc}</prosody><break time="220ms"/>'
        else:
            # Мягкое сказочное повествование
            body += f'<prosody pitch="+2Hz" rate="+3%">{esc}</prosody><break time="200ms"/>'

    return (
        f'<speak version="1.0" xmlns="http://w3.org" xml:lang="hy-AM">'
        f'<voice name="{base_voice}">{body}</voice>'
        f'</speak>'
    )

def warm_studio_filter(wav_bytes: bytes, warmth: int) -> bytes:
    with wave.open(io.BytesIO(wav_bytes), 'rb') as wf:
        params = wf.getparams()
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

    # Убираем резкий «металлический» звон синтезатора мягким фильтром низких частот (4800 Гц)
    cutoff = max(3500.0, 5600.0 - warmth * 60.0)
    nyq = 0.5 * sr
    b, a = butter(2, cutoff / nyq, btype='low')
    filtered = lfilter(b, a, samples)

    # Мягкая сатурация (теплый ламповый/плюшевый оттенок) + выравнивание громкости
    drive = 1.0 + max(0, warmth) * 0.03
    warm = np.tanh(filtered * drive) / np.tanh(drive)
    peak = np.max(np.abs(warm))
    if peak > 0:
        warm = warm / peak * 0.92

    out_samples = (warm * 32767.0).astype(np.int16)
    out = io.BytesIO()
    with wave.open(out, 'wb') as wf:
        wf.setparams(params)
        wf.writeframes(out_samples.tobytes())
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
        config=types.GenerateContentConfig(system_instruction=build_prompt(learn_lang), temperature=0.8)
    )
    return res.text.strip()

def tts_multilang(text: str, base_voice: str, warmth: int) -> bytes:
    ssml = make_expressive_ssml(text, base_voice)
    cfg = speechsdk.SpeechConfig(subscription=AZURE_KEY, region=AZURE_REGION)
    cfg.set_speech_synthesis_output_format(speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm)
    syn = speechsdk.SpeechSynthesizer(speech_config=cfg, audio_config=None)
    res = syn.speak_ssml_async(ssml).get()
    if res.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        return warm_studio_filter(res.audio_data, warmth)
    raise RuntimeError(f"Ошибка синтеза речи: {res.cancellation_details.error_details}")

@app.get("/")
def index():
    return FileResponse("index.html")

@app.post("/test_text")
def test_text(text: str = Form(...), voice: str = Form("hy-AM-AnahitNeural"), learn_lang: str = Form("none"), formant: int = Form(12)):
    try:
        reply = ask_brain(text, learn_lang)
        wav = tts_multilang(reply, voice, formant)
        return Response(content=wav, media_type="audio/wav", headers={"X-Bear-Reply": quote(reply)})
    except Exception as e:
        return Response(content=str(e), status_code=500)

@app.post("/ask")
async def ask(file: UploadFile = File(...), voice: str = Form("hy-AM-AnahitNeural"), learn_lang: str = Form("none"), formant: int = Form(12)):
    try:
        user_text = stt_multilang(await file.read(), file.filename or "audio.wav") or "Բարև"
        reply = ask_brain(user_text, learn_lang)
        wav = tts_multilang(reply, voice, formant)
        return Response(content=wav, media_type="audio/wav", headers={"X-User-Text": quote(user_text), "X-Bear-Reply": quote(reply)})
    except Exception as e:
        return Response(content=str(e), status_code=500)

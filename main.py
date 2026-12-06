import os, re, html, requests
import azure.cognitiveservices.speech as speechsdk
from urllib.parse import quote
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, Response
from google import genai
from google.genai import types

app = FastAPI()

GROQ_KEY = "".join(os.getenv("GROQ_API_KEY", "").split())
GEMINI_KEY = "".join(os.getenv("GEMINI_API_KEY", "").split())
ELEVEN_KEY = "".join(os.getenv("ELEVENLABS_API_KEY", "").split())
AZURE_KEY = "".join(os.getenv("AZURE_SPEECH_KEY", "").split())
AZURE_REGION = "".join(os.getenv("AZURE_SPEECH_REGION", "germanywestcentral").split())

client = genai.Client(api_key=GEMINI_KEY)

BEAR_PROMPT = (
    "Դու բարի, ուրախ ու շատ ջերմ փափուկ արջուկ ես, ով խոսում է փոքրիկ երեխայի հետ։ "
    "Խոսիր կենդանի, բնական, մանկական և հեքիաթային հայերենով, ինչպես սիրելի մուլտֆիլմի հերոս։ "
    "Խուսափիր չոր գրական բառերից, պատասխանիր կարճ, ջերմ նախադասություններով։ "
    "Երբեք մի օգտագործիր աստղանիշներ, սմայլիկներ կամ հատուկ նշաններ։"
)

def fix_armenian_text(text: str) -> str:
    text = re.sub(r'(^|\s)և', r'\1Եվ', text)
    return text.replace("և", "եվ")

def stt_armenian(audio_bytes: bytes, filename: str) -> str:
    r = requests.post(
        "https://groq.com",
        headers={"Authorization": f"Bearer {GROQ_KEY}"},
        files={"file": (filename, audio_bytes, "audio/wav")},
        data={"model": "whisper-large-v3", "language": "hy"},
        timeout=30
    )
    r.raise_for_status()
    return r.json().get("text", "").strip()

def ask_brain(user_text: str) -> str:
    res = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=user_text,
        config=types.GenerateContentConfig(system_instruction=BEAR_PROMPT, temperature=0.75)
    )
    return res.text.strip()

def tts_voice(text: str, engine: str, pitch: str, rate: str) -> bytes:
    clean = fix_armenian_text(text)
    if engine.startswith("eleven:"):
        if not ELEVEN_KEY:
            raise RuntimeError("Не добавлен ключ ELEVENLABS_API_KEY в настройках Render!")
        voice_id = engine.split(":", 1)[1]
        url = f"https://elevenlabs.io{voice_id}"
        headers = {
            "xi-api-key": ELEVEN_KEY,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg"
        }
        payload = {
            "text": clean,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {
                "stability": 0.45,
                "similarity_boost": 0.75,
                "style": 0.35
            }
        }
        r = requests.post(url, headers=headers, json=payload, timeout=35)
        if r.status_code != 200:
            raise RuntimeError(f"ElevenLabs ({r.status_code}): {r.text}")
        return r.content

    cfg = speechsdk.SpeechConfig(subscription=AZURE_KEY, region=AZURE_REGION)
    cfg.set_speech_synthesis_output_format(speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm)
    syn = speechsdk.SpeechSynthesizer(speech_config=cfg, audio_config=None)
    ssml = f"<speak version='1.0' xml:lang='hy-AM'><voice name='{engine}'><prosody pitch='{pitch}' rate='{rate}'>{html.escape(clean)}</prosody></voice></speak>"
    res = syn.speak_ssml_async(ssml).get()
    if res.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        return res.audio_data
    raise RuntimeError("Ошибка синтеза речи Azure")

@app.get("/")
def index():
    return FileResponse("index.html")

@app.post("/test_text")
def test_text(text: str = Form(...), voice: str = Form("eleven:TX3LPaxmHKxFdv7VOQHJ"), pitch: str = Form("+5Hz"), rate: str = Form("+5%")):
    try:
        reply = ask_brain(text)
        audio = tts_voice(reply, voice, pitch, rate)
        mtype = "audio/mpeg" if voice.startswith("eleven:") else "audio/wav"
        return Response(content=audio, media_type=mtype, headers={"X-Bear-Reply": quote(reply)})
    except Exception as e:
        return Response(content=str(e), status_code=500)

@app.post("/ask")
async def ask(file: UploadFile = File(...), voice: str = Form("eleven:TX3LPaxmHKxFdv7VOQHJ"), pitch: str = Form("+5Hz"), rate: str = Form("+5%")):
    try:
        user_text = stt_armenian(await file.read(), file.filename or "audio.wav") or "Բարև"
        reply = ask_brain(user_text)
        audio = tts_voice(reply, voice, pitch, rate)
        mtype = "audio/mpeg" if voice.startswith("eleven:") else "audio/wav"
        return Response(content=audio, media_type=mtype, headers={"X-User-Text": quote(user_text), "X-Bear-Reply": quote(reply)})
    except Exception as e:
        return Response(content=str(e), status_code=500)

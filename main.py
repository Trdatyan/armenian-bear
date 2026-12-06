import os, re, html, base64, struct, requests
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

BEAR_PROMPT = (
    "Դու բարի, ուրախ ու շատ ջերմ փափուկ արջուկ ես, ով խոսում է փոքրիկ երեխայի հետ։ "
    "Խոսիր կենդանի, բնական, մանկական և հեքիաթային հայերենով, ինչպես սիրելի մուլտֆիլմի հերոս։ "
    "Խուսափիր չոր գրական բառերից, պատասխանիր կարճ, ջերմ նախադասություններով։ "
    "Երբեք մի օգտագործիր աստղանիշներ, սմայլիկներ կամ հատուկ նշաններ։"
)

def fix_armenian_text(text: str) -> str:
    text = re.sub(r'(^|\s)և', r'\1Եվ', text)
    return text.replace("և", "եվ")

def pcm_to_wav(pcm: bytes, rate: int = 24000) -> bytes:
    hdr = struct.pack('<4sI4s4sIHHIIHH4sI', b'RIFF', 36+len(pcm), b'WAVE', b'fmt ', 16, 1, 1, rate, rate*2, 2, 16, b'data', len(pcm))
    return hdr + pcm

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
    if engine.startswith("gemini:"):
        vname = engine.split(":", 1)[1]
        prompt = f"Կարդա հետևյալ հայերեն տեքստը շատ բարի, ջերմ, կենդանի մանկական արջուկի ձայնով, ճիշտ հայկական առոգանությամբ (մի ավելացրու ուրիշ բառեր).\n\n{clean}"
        url = "https://googleapis.com"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_KEY
        }
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {
                            "voiceName": vname
                        }
                    }
                }
            }
        }
        r = requests.post(url, headers=headers, json=payload, timeout=40)
        if r.status_code != 200:
            raise RuntimeError(f"Gemini TTS ({r.status_code}): {r.text}")
        data = r.json()
        for part in data["candidates"][0]["content"]["parts"]:
            if "inlineData" in part and "data" in part["inlineData"]:
                raw = base64.b64decode(part["inlineData"]["data"])
                return raw if raw.startswith(b"RIFF") else pcm_to_wav(raw, 24000)
        raise RuntimeError("Gemini не вернул аудиопоток")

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
def test_text(text: str = Form(...), voice: str = Form("gemini:Puck"), pitch: str = Form("+5Hz"), rate: str = Form("+5%")):
    try:
        reply = ask_brain(text)
        wav = tts_voice(reply, voice, pitch, rate)
        return Response(content=wav, media_type="audio/wav", headers={"X-Bear-Reply": quote(reply)})
    except Exception as e:
        return Response(content=str(e), status_code=500)

@app.post("/ask")
async def ask(file: UploadFile = File(...), voice: str = Form("gemini:Puck"), pitch: str = Form("+5Hz"), rate: str = Form("+5%")):
    try:
        user_text = stt_armenian(await file.read(), file.filename or "audio.wav") or "Բարև"
        reply = ask_brain(user_text)
        wav = tts_voice(reply, voice, pitch, rate)
        return Response(content=wav, media_type="audio/wav", headers={"X-User-Text": quote(user_text), "X-Bear-Reply": quote(reply)})
    except Exception as e:
        return Response(content=str(e), status_code=500)

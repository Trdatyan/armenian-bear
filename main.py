import os
import re
import html
import struct
import requests
import azure.cognitiveservices.speech as speechsdk
from urllib.parse import quote
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, Response
from google import genai
from google.genai import types

app = FastAPI()

GROQ_KEY = os.getenv("GROQ_API_KEY", "").strip()
GEMINI_KEY = os.getenv("GEMINI_API_KEY", "").strip()
AZURE_KEY = os.getenv("AZURE_SPEECH_KEY", "").strip()
AZURE_REGION = os.getenv("AZURE_SPEECH_REGION", "germanywestcentral").strip()

client = genai.Client(api_key=GEMINI_KEY)

BEAR_PROMPT = (
    "Դու բարի, ուրախ ու շատ ջերմ փափուկ արջուկ ես, ով խոսում է փոքրիկ երեխայի հետ։ "
    "Խոսիր կենդանի, բնական, մանկական և հեքիաթային հայերենով, ինչպես սիրելի մուլտֆիլմի հերոս։ "
    "Խուսափիր չոր գրական բառերից, պատասխանիր կարճ, ջերմ նախադասություններով։ "
    "Երբեք մի օգտագործիր աստղանիշներ, սմայլիկներ կամ հատուկ նշաններ։"
)

def fix_armenian_text_for_tts(text: str) -> str:
    # Заменяем лигатуру և на եվ, чтобы ни один синтезатор не проглатывал звук "ев"
    text = re.sub(r'(^|\s)և', r'\1Եվ', text)
    text = text.replace("և", "եվ")
    return text

def pcm_to_wav(pcm_data: bytes, sample_rate: int = 24000) -> bytes:
    header = struct.pack(
        '<4sI4s4sIHHIIHH4sI',
        b'RIFF',
        36 + len(pcm_data),
        b'WAVE',
        b'fmt ',
        16, 1, 1, sample_rate, sample_rate * 2, 2, 16,
        b'data',
        len(pcm_data)
    )
    return header + pcm_data

def speech_to_text_armenian(audio_bytes: bytes, filename: str) -> str:
    url = "https://groq.com"
    headers = {"Authorization": f"Bearer {GROQ_KEY}"}
    files = {"file": (filename, audio_bytes, "audio/wav")}
    data = {"model": "whisper-large-v3", "language": "hy"}
    r = requests.post(url, headers=headers, files=files, data=data, timeout=30)
    r.raise_for_status()
    return r.json().get("text", "").strip()

def ask_bear_brain(user_text: str) -> str:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=user_text,
        config=types.GenerateContentConfig(
            system_instruction=BEAR_PROMPT,
            temperature=0.75,
        ),
    )
    return response.text.strip()

def tts_gemini_native(text: str, voice_name: str) -> bytes:
    clean_text = fix_armenian_text_for_tts(text)
    prompt = (
        f"Կարդա հետևյալ հայերեն տեքստը շատ բարի, ջերմ, կենդանի մանկական արջուկի ձայնով, "
        f"ճիշտ հայկական առոգանությամբ և շեշտադրումներով (մի ավելացրու ուրիշ բառեր).\n\n{clean_text}"
    )
    response = client.models.generate_content(
        model="gemini-2.5-flash-preview-tts",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                )
            ),
        ),
    )
    for part in response.candidates[0].content.parts:
        if part.inline_data and part.inline_data.data:
            raw = part.inline_data.data
            if raw.startswith(b"RIFF"):
                return raw
            return pcm_to_wav(raw, 24000)
    raise RuntimeError("Gemini не вернул аудиопоток")

def tts_azure_fallback(text: str, voice: str, pitch: str, rate: str) -> bytes:
    clean_text = fix_armenian_text_for_tts(text)
    speech_config = speechsdk.SpeechConfig(subscription=AZURE_KEY, region=AZURE_REGION)
    speech_config.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm
    )
    synthesizer = speechsdk.SpeechSynthesizer(speech_config=speech_config, audio_config=None)
    safe_text = html.escape(clean_text)
    ssml = f"<speak version='1.0' xml:lang='hy-AM'><voice name='{voice}'><prosody pitch='{pitch}' rate='{rate}'>{safe_text}</prosody></voice></speak>"
    result = synthesizer.speak_ssml_async(ssml).get()
    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        return result.audio_data
    raise RuntimeError("Ошибка синтеза речи Azure")

def synthesize_voice(text: str, engine: str, pitch: str, rate: str) -> bytes:
    if engine.startswith("gemini:"):
        voice_name = engine.split(":", 1)[1]
        return tts_gemini_native(text, voice_name)
    return tts_azure_fallback(text, engine, pitch, rate)

@app.get("/", response_class=HTMLResponse)
async def test_page():
    return """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Пульт Армянского Медвежонка</title>
<style>
body { font-family: sans-serif; max-width: 560px; margin: 30px auto; padding: 15px; background: #fdf6ec; color: #333; }
.card { background: white; padding: 20px; border-radius: 16px; box-shadow: 0 4px 15px rgba(0,0,0,0.08); }
h2 { margin-top: 0; color: #8b5a2b; }
label { display: block; margin-top: 12px; font-weight: bold; font-size: 14px; }
select, input, textarea, button { width: 100%; padding: 10px; margin-top: 6px; border-radius: 8px; border: 1px solid #ccc; box-sizing: border-box; font-size: 15px; }
button { background: #d97706; color: white; border: none; font-weight: bold; cursor: pointer; margin-top: 15px; }
button:hover { background: #b45309; }
.rec-btn { background: #059669; }
.rec-btn.recording { background: #dc2626; }
.dl-btn { display: none; text-align: center; background: #2563eb; color: white; padding: 10px; border-radius: 8px; text-decoration: none; font-weight: bold; margin-top: 10px; }
audio { width: 100%; margin-top: 15px; }
.log { background: #f3f4f6; padding: 10px; border-radius: 8px; margin-top: 15px; font-size: 14px; white-space: pre-wrap; }
</style>
</head>
<body>
<div class="card">
<h2>🧸 Живой голос медвежонка</h2>
<label>Выберите голосовой движок:</label>
<select id="voice">
<option value="gemini:Puck">🌟 Gemini Puck (живой, озорной голос медвежонка)</option>
<option value="gemini:Aoede">🌟 Gemini Aoede (мягкий, теплый, сказочный)</option>
<option value="gemini:Kore">🌟 Gemini Kore (нежный, ласковый)</option>
<option value="gemini:Fenrir">🌟 Gemini Fenrir (добрый, глубокий)</option>
<option value="hy-AM-AnahitNeural">Azure Anahit (запасной, с фиксом буквы և)</option>
<option value="hy-AM-HaykNeural">Azure Hayk (запасной, с фиксом буквы և)</option>
</select>
<label>Высота (только для запасного Azure): <span id="pitchVal">+5Hz</span></label>
<input type="range" id="pitch" min="-20" max="30" value="5" oninput="document.getElementById('pitchVal').innerText = (this.value>=0?'+':'')+this.value+'Hz'">
<label>Скорость (только для запасного Azure): <span id="rateVal">+5%</span></label>
<input type="range" id="rate" min="-20" max="25" value="5" oninput="document.getElementById('rateVal').innerText = (this.value>=0?'+':'')+this.value+'%'">
<label>Написать медвежонку по-армянски:</label>
<textarea id="textInput" rows="2" placeholder="Բարև արջուկ, պատմիր մի փոքրիկ հեքիաթ..."></textarea>
<button type="button" onclick="sendText()">💬 Отправить текст и послушать</button>
<button type="button" id="recBtn" class="rec-btn" onclick="toggleRecord()">🎤 Нажать и сказать в микрофон</button>
<audio id="player" controls></audio>
<a id="dlLink" class="dl-btn" download="bear_voice.wav">📥 Скачать аудиофайл (bear_voice.wav)</a>
<div id="log" class="log">Готов к проверке...</div>
</div>
<script>
let mediaRecorder, chunks = [];
function getParams() {
  const v = document.getElementById('voice').value;
  const p = (document.getElementById('pitch').value >= 0 ? '+' : '') + document.getElementById('pitch').value + 'Hz';
  const r = (document.getElementById('rate').value >= 0 ? '+' : '') + document.getElementById('rate').value + '%';
  return {v, p, r};
}
function playBlob(blob, statusText) {
  const wavBlob = new Blob([blob], {type: 'audio/wav'});
  const url = URL.createObjectURL(wavBlob);
  const player = document.getElementById('player');
  player.src = url;
  const dl = document.getElementById('dlLink');
  dl.href = url;
  dl.style.display = 'block';
  document.getElementById('log').innerText = statusText;
  player.play().catch(e => {});
}
async function sendText() {
  const log = document.getElementById('log');
  const txt = document.getElementById('textInput').value.trim();
  if (!txt) { log.innerText = '⚠️ Сначала впишите текст в поле выше!'; return; }
  const {v, p, r} = getParams();
  log.innerText = 'Медвежонок думает и готовит голос...';
  try {
    const fd = new FormData();
    fd.append('text', txt); fd.append('voice', v); fd.append('pitch', p); fd.append('rate', r);
    const res = await fetch('/test_text', {method: 'POST', body: fd});
    if (!res.ok) { const err = await res.text(); log.innerText = '❌ Ошибка сервера: ' + err; return; }
    const answerText = decodeURIComponent(res.headers.get('X-Bear-Reply') || '');
    const blob = await res.blob();
    playBlob(blob, '🔊 Готово (' + Math.round(blob.size/1024) + ' КБ)\\n🧸 Ответ мишки: ' + answerText);
  } catch (e) { log.innerText = '❌ Ошибка: ' + e.message; }
}
async function toggleRecord() {
  const log = document.getElementById('log');
  const btn = document.getElementById('recBtn');
  try {
    if (!mediaRecorder || mediaRecorder.state === 'inactive') {
      const stream = await navigator.mediaDevices.getUserMedia({audio: true});
      mediaRecorder = new MediaRecorder(stream);
      chunks = [];
      mediaRecorder.ondataavailable = e => chunks.push(e.data);
      mediaRecorder.onstop = async () => {
        const blob = new Blob(chunks, {type: 'audio/webm'});
        const {v, p, r} = getParams();
        log.innerText = 'Слушаю и думаю...';
        const fd = new FormData();
        fd.append('file', blob, 'voice.webm'); fd.append('voice', v); fd.append('pitch', p); fd.append('rate', r);
        const res = await fetch('/ask', {method: 'POST', body: fd});

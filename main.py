import os
import html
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
    "Դու բարի, ուրախ և խելացի փափուկ արջուկ ես, ով շփվում է երեխայի հետ։ "
    "Պատասխանիր պարզ, ջերմ, հեքիաթային և բացառապես հայերեն լեզվով։ "
    "Եթե երեխան խնդրում է հեքիաթ պատմել, հորինիր հետաքրքիր ու բարի հեքիաթ։ "
    "Մի օգտագործիր աստղանիշներ, սմայլիկներ կամ հատուկ նշաններ, որպեսզի տեքստը հարմար լինի բարձրաձայն կարդալու համար։"
)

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
            temperature=0.7,
        ),
    )
    return response.text.strip()

def text_to_speech_armenian(text: str, voice: str, pitch: str, rate: str) -> bytes:
    speech_config = speechsdk.SpeechConfig(subscription=AZURE_KEY, region=AZURE_REGION)
    speech_config.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm
    )
    synthesizer = speechsdk.SpeechSynthesizer(speech_config=speech_config, audio_config=None)
    safe_text = html.escape(text)
    ssml = f"<speak version='1.0' xml:lang='hy-AM'><voice name='{voice}'><prosody pitch='{pitch}' rate='{rate}'>{safe_text}</prosody></voice></speak>"
    result = synthesizer.speak_ssml_async(ssml).get()
    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        return result.audio_data
    elif result.reason == speechsdk.ResultReason.Canceled:
        details = result.cancellation_details
        raise RuntimeError(f"Azure отказал: {details.reason} | {details.error_details}")
    raise RuntimeError("Неизвестная ошибка синтеза речи")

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
<h2>🧸 Тест голоса медвежонка</h2>
<label>Голос Azure (Армянский):</label>
<select id="voice">
<option value="hy-AM-AnahitNeural">Anahit (мягкий женский / детский)</option>
<option value="hy-AM-HaykNeural">Hayk (добрый мужской / мультяшный)</option>
</select>
<label>Высота голоса (Pitch): <span id="pitchVal">+35Hz</span></label>
<input type="range" id="pitch" min="-40" max="80" value="35" oninput="document.getElementById('pitchVal').innerText = (this.value>=0?'+':'')+this.value+'Hz'">
<label>Скорость речи (Rate): <span id="rateVal">0%</span></label>
<input type="range" id="rate" min="-30" max="30" value="0" oninput="document.getElementById('rateVal').innerText = (this.value>=0?'+':'')+this.value+'%'">
<label>Написать медвежонку по-армянски:</label>
<textarea id="textInput" rows="2" placeholder="Բարև արջուկ, մի փոքրիկ հեքիաթ պատմիր..."></textarea>
<button type="button" onclick="sendText()">💬 Отправить текст и послушать</button>
<button type="button" id="recBtn" class="rec-btn" onclick="toggleRecord()">🎤 Нажать и сказать в микрофон</button>
<audio id="player" controls></audio>
<a id="dlLink" class="dl-btn" download="bear_voice.wav">📥 Скачать и открыть аудиофайл (bear_voice.wav)</a>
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
  log.innerText = 'Медвежонок думает...';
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
        if (!res.ok) { const err = await res.text(); log.innerText = '❌ Ошибка сервера: ' + err; return; }
        const heard = decodeURIComponent(res.headers.get('X-User-Text') || '');
        const reply = decodeURIComponent(res.headers.get('X-Bear-Reply') || '');
        const audioBlob = await res.blob();
        playBlob(audioBlob, '🔊 Готово (' + Math.round(audioBlob.size/1024) + ' КБ)\\n🗣 Вы сказали: ' + heard + '\\n🧸 Ответ мишки: ' + reply);
      };
      mediaRecorder.start();
      btn.innerText = '⏹ Остановить и отправить';
      btn.classList.add('recording');
    } else {
      mediaRecorder.stop();
      btn.innerText = '🎤 Нажать и сказать в микрофон';
      btn.classList.remove('recording');
    }
  } catch (e) { log.innerText = '❌ Микрофон недоступен: ' + e.message; }
}
</script>
</body>
</html>"""

@app.post("/test_text")
def handle_text(
    text: str = Form(...),
    voice: str = Form("hy-AM-AnahitNeural"),
    pitch: str = Form("+35Hz"),
    rate: str = Form("0%")
):
    try:
        reply = ask_bear_brain(text)
        audio_bytes = text_to_speech_armenian(reply, voice, pitch, rate)
        return Response(content=audio_bytes, media_type="audio/wav", headers={"X-Bear-Reply": quote(reply)})
    except Exception as e:
        return Response(content=str(e), status_code=500)

@app.post("/ask")
async def handle_voice(
    file: UploadFile = File(...),
    voice: str = Form("hy-AM-AnahitNeural"),
    pitch: str = Form("+35Hz"),
    rate: str = Form("0%")
):
    try:
        audio_data = await file.read()
        user_text = speech_to_text_armenian(audio_data, file.filename or "audio.wav")
        if not user_text:
            user_text = "Բարև"
        reply = ask_bear_brain(user_text)
        audio_bytes = text_to_speech_armenian(reply, voice, pitch, rate)
        return Response(
            content=audio_bytes,
            media_type="audio/wav",
            headers={"X-User-Text": quote(user_text), "X-Bear-Reply": quote(reply)}
        )
    except Exception as e:
        return Response(content=str(e), status_code=500)

import os
import html
import httpx
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, Response
from google import genai
from google.genai import types

app = FastAPI()

GROQ_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
AZURE_KEY = os.getenv("AZURE_SPEECH_KEY", "")
AZURE_REGION = os.getenv("AZURE_SPEECH_REGION", "germanywestcentral")

client = genai.Client(api_key=GEMINI_KEY)

BEAR_PROMPT = (
    "Դու բարի, ուրախ և խելացի փափուկ արջուկ ես, ով շփվում է երեխայի հետ։ "
    "Պատասխանիր պարզ, ջերմ, հեքիաթային և բացառապես հայերեն լեզվով։ "
    "Եթե երեխան խնդրում է հեքիաթ պատմել, հորինիր հետաքրքիր ու բարի հեքիաթ։ "
    "Մի օգտագործիր աստղանիշներ, սմայլիկներ կամ հատուկ նշաններ, որպեսզի տեքստը հարմար լինի բարձրաձայն կարդալու համար։"
)

async def speech_to_text_armenian(audio_bytes: bytes, filename: str) -> str:
    url = "https://groq.com"
    headers = {"Authorization": f"Bearer {GROQ_KEY}"}
    files = {"file": (filename, audio_bytes, "audio/wav")}
    data = {"model": "whisper-large-v3", "language": "hy"}
    async with httpx.AsyncClient(timeout=30.0) as http:
        r = await http.post(url, headers=headers, files=files, data=data)
        r.raise_for_status()
        return r.json().get("text", "").strip()

def ask_bear_brain(user_text: str) -> str:
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=user_text,
        config=types.GenerateContentConfig(
            system_instruction=BEAR_PROMPT,
            temperature=0.7,
        ),
    )
    return response.text.strip()

async def text_to_speech_armenian(text: str, voice: str, pitch: str, rate: str) -> bytes:
    url = f"https://{AZURE_REGION}about:sanitized"
    headers = {
        "Ocp-Apim-Subscription-Key": AZURE_KEY,
        "Content-Type": "application/ssml+xml",
        "X-Microsoft-OutputFormat": "riff-16khz-16bit-mono-pcm",
        "User-Agent": "ArmenianBearServer"
    }
    safe_text = html.escape(text)
    ssml = f"""<speak version='1.0' xml:lang='hy-AM'>
        <voice name='{voice}'>
            <prosody pitch='{pitch}' rate='{rate}'>{safe_text}</prosody>
        </voice>
    </speak>"""
    async with httpx.AsyncClient(timeout=30.0) as http:
        r = await http.post(url, headers=headers, content=ssml.encode("utf-8"))
        r.raise_for_status()
        return r.content

@app.get("/", response_class=HTMLResponse)
async def test_page():
    return """
    <!DOCTYPE html>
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

            <label>Высота голоса (Pitch): <span id="pitchVal">+18%</span></label>
            <input type="range" id="pitch" min="-20" max="40" value="18" oninput="document.getElementById('pitchVal').innerText = (this.value>=0?'+':'')+this.value+'%'">

            <label>Скорость речи (Rate): <span id="rateVal">-5%</span></label>
            <input type="range" id="rate" min="-30" max="30" value="-5" oninput="document.getElementById('rateVal').innerText = (this.value>=0?'+':'')+this.value+'%'">

            <label>Написать медвежонку по-армянски (или нажать ниже и сказать в микрофон):</label>
            <textarea id="textInput" rows="2" placeholder="Բարև արջուկ, մի փոքրիկ հեքիաթ պատմիր..."></textarea>
            <button onclick="sendText()">💬 Отправить текст и послушать</button>

            <button id="recBtn" class="rec-btn" onclick="toggleRecord()">🎤 Нажать и сказать в микрофон</button>

            <audio id="player" controls autoplay></audio>
            <div id="log" class="log">Готов к проверке...</div>
        </div>

        <script>
            let mediaRecorder, chunks = [];
            function getParams() {
                const v = document.getElementById('voice').value;
                const p = (document.getElementById('pitch').value >= 0 ? '+' : '') + document.getElementById('pitch').value + '%';
                const r = (document.getElementById('rate').value >= 0 ? '+' : '') + document.getElementById('rate').value + '%';
                return {v, p, r};
            }
            async function sendText() {
                const txt = document.getElementById('textInput').value.trim();
                if (!txt) return;
                const {v, p, r} = getParams();
                document.getElementById('log').innerText = 'Медвежонок думает...';
                const fd = new FormData();
                fd.append('text', txt); fd.append('voice', v); fd.append('pitch', p); fd.append('rate', r);
                const res = await fetch('/test_text', {method: 'POST', body: fd});
                const answerText = decodeURIComponent(res.headers.get('X-Bear-Reply') || '');
                document.getElementById('log').innerText = '🧸 Ответ мишки:\\n' + answerText;
                const blob = await res.blob();
                document.getElementById('player').src = URL.createObjectURL(blob);
            }
            async function toggleRecord() {
                const btn = document.getElementById('recBtn');
                if (!mediaRecorder || mediaRecorder.state === 'inactive') {
                    const stream = await navigator.mediaDevices.getUserMedia({audio: true});
                    mediaRecorder = new MediaRecorder(stream);
                    chunks = [];
                    mediaRecorder.ondataavailable = e => chunks.push(e.data);
                    mediaRecorder.onstop = async () => {
                        const blob = new Blob(chunks, {type: 'audio/webm'});
                        const {v, p, r} = getParams();
                        document.getElementById('log').innerText = 'Слушаю и думаю...';
                        const fd = new FormData();
                        fd.append('file', blob, 'voice.webm'); fd.append('voice', v); fd.append('pitch', p); fd.append('rate', r);
                        const res = await fetch('/ask', {method: 'POST', body: fd});
                        const heard = decodeURIComponent(res.headers.get('X-User-Text') || '');
                        const reply = decodeURIComponent(res.headers.get('X-Bear-Reply') || '');
                        document.getElementById('log').innerText = '🗣 Вы сказали: ' + heard + '\\n\\n🧸 Ответ мишки:\\n' + reply;
                        const audioBlob = await res.blob();
                        document.getElementById('player').src = URL.createObjectURL(audioBlob);
                    };
                    mediaRecorder.start();
                    btn.innerText = '⏹ Остановить и отправить';
                    btn.classList.add('recording');
                } else {
                    mediaRecorder.stop();
                    btn.innerText = '🎤 Нажать и сказать в микрофон';
                    btn.classList.remove('recording');
                }
            }
        </script>
    </body>
    </html>
    """

@app.post("/test_text")
async def handle_text(
    text: str = Form(...),
    voice: str = Form("hy-AM-AnahitNeural"),
    pitch: str = Form("+18%"),
    rate: str = Form("-5%")
):
    reply = ask_bear_brain(text)
    wav_bytes = await text_to_speech_armenian(reply, voice, pitch, rate)
    from urllib.parse import quote
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"X-Bear-Reply": quote(reply)}
    )

@app.post("/ask")
async def handle_voice(
    file: UploadFile = File(...),
    voice: str = Form("hy-AM-AnahitNeural"),
    pitch: str = Form("+18%"),
    rate: str = Form("-5%")
):
    audio_data = await file.read()
    user_text = await speech_to_text_armenian(audio_data, file.filename or "audio.wav")
    if not user_text:
        user_text = "Բարև"
    reply = ask_bear_brain(user_text)
    wav_bytes = await text_to_speech_armenian(reply, voice, pitch, rate)
    from urllib.parse import quote
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-User-Text": quote(user_text),
            "X-Bear-Reply": quote(reply)
        }
    )

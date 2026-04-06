"""
app.py - VERIDEX Flask Web Application
Fake News Detection Using Multi-Agent AI
"""
import os
import time
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Ensure working directory is the project root
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, render_template, request, redirect, url_for, flash, session
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'veridex-dev-key-change-in-production')
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB max
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif'}

# Initialize controller ONCE at startup (loads FAISS — slow)
print("[VERIDEX] Initializing multi-agent pipeline...")
from agents.controller import AgentController
controller = AgentController()
print("[VERIDEX] System online.")

# ─── OCR FUNCTIONS ─────────────────────────────────────────────

def _vlm_ocr(filepath):
    """
    Vision-Language Model OCR — priority chain:
      1. Groq Vision (LLaMA 4 Scout) — via centralized call_llm_vision()
      2. Gemini Vision (Google) — cloud, free fallback
      3. Ollama minicpm-v — local dev only
    If all fail, returns "" and _easyocr_fallback() handles it.
    """
    import base64
    import requests
    import re as _re

    with open(filepath, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("utf-8")

    ext = filepath.rsplit(".", 1)[-1].lower()
    mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
            "webp": "image/webp", "gif": "image/gif", "bmp": "image/bmp"}.get(ext, "image/jpeg")

    ocr_prompt = (
        "Extract ALL text visible in this image. "
        "Return ONLY the raw text as plain sentences. "
        "Do NOT use markdown, bold, or labels. "
        "Just output the text as-is, one sentence after another. "
        "Do not add any commentary or explanation."
    )

    def _clean(text):
        text = _re.sub(r'\*\*[A-Za-z ]+:\*\*\s*', '', text)
        text = _re.sub(r'\*\*|\*|#{1,3}\s*', '', text)
        text = _re.sub(r'\n+', '. ', text)
        return _re.sub(r'\.\s*\.', '.', text).strip()

    # ── 1. Groq Vision (via centralized utils/llm.py) ──
    from utils.llm import USE_GROQ
    if USE_GROQ:
        print("[OCR] Using Groq Vision (call_llm_vision) for image text extraction...")
        try:
            from utils.llm import call_llm_vision
            text = _clean(call_llm_vision(image_b64, ocr_prompt, mime_type=mime))
            print(f"[OCR] Groq Vision extracted {len(text)} chars: {text[:100]}...")
            return text
        except Exception as e:
            print(f"[OCR] Groq Vision failed ({str(e)[:60]})")

    # ── 2. Gemini Vision (fallback) ──
    # NOTE: Gemini API requires the key in the URL query string (Google's design).
    # This is standard for their REST API — not a security oversight.
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    if gemini_key:
        print("[OCR] Falling back to Gemini Vision API...")
        try:
            resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gemini_key}",
                json={
                    "contents": [{"parts": [
                        {"text": ocr_prompt},
                        {"inline_data": {"mime_type": mime, "data": image_b64}}
                    ]}],
                    "generationConfig": {"temperature": 0.1, "maxOutputTokens": 512}
                },
                timeout=30,
            )
            if resp.status_code == 200:
                text = _clean(resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip())
                print(f"[OCR] Gemini extracted {len(text)} chars: {text[:100]}...")
                return text
            else:
                print(f"[OCR] Gemini failed (HTTP {resp.status_code})")
        except Exception as e:
            print(f"[OCR] Gemini error ({str(e)[:60]})")

    # ── 3. Ollama minicpm-v (local dev only) ──
    print("[OCR] Trying Ollama minicpm-v (local)...")
    try:
        resp = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "minicpm-v",
                "prompt": ocr_prompt,
                "images": [image_b64],
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": 300},
            },
            timeout=120,
        )
        if resp.status_code == 200:
            text = resp.json().get("response", "").strip()
            if "<think>" in text:
                parts = text.split("</think>")
                text = parts[-1].strip() if len(parts) > 1 else text
            text = _clean(text)
            print(f"[OCR] Ollama VLM extracted {len(text)} chars: {text[:100]}...")
            return text
        else:
            print(f"[OCR] Ollama VLM failed (HTTP {resp.status_code})")
    except Exception as e:
        print(f"[OCR] Ollama unavailable ({str(e)[:50]})")

    print("[OCR] All VLM backends failed — will try EasyOCR next")
    return ""


# Fallback OCR chain: Surya (best traditional) → EasyOCR (last resort)
_ocr_reader = None

def _easyocr_fallback(filepath):
    """
    Fallback OCR using Surya OCR (primary) → EasyOCR (last resort).
    Surya uses deep learning and is state-of-the-art for document/image OCR.
    """
    # Try Surya OCR first (best traditional OCR)
    try:
        print("[OCR] Trying Surya OCR (deep learning)...")
        from surya.recognition import RecognitionPredictor
        from surya.detection import DetectionPredictor
        from PIL import Image

        recognition_predictor = RecognitionPredictor()
        detection_predictor = DetectionPredictor()

        img = Image.open(filepath)
        predictions = recognition_predictor([img], [["en"]], detection_predictor)
        
        # Extract text from predictions
        text_parts = []
        if predictions and len(predictions) > 0:
            for line in predictions[0].text_lines:
                text_parts.append(line.text)

        surya_text = ' '.join(text_parts)
        print(f"[OCR] Surya extracted {len(surya_text)} chars: {surya_text[:100]}...")

        if len(surya_text.strip()) >= 10:
            return surya_text
        else:
            print("[OCR] Surya gave poor results, trying EasyOCR...")
    except Exception as e:
        print(f"[OCR] Surya failed ({str(e)[:60]}), trying EasyOCR...")

    # Last resort: EasyOCR
    try:
        global _ocr_reader
        if _ocr_reader is None:
            print("[OCR] Loading EasyOCR (last resort)...")
            import easyocr
            _ocr_reader = easyocr.Reader(['en'], gpu=False)

        results = _ocr_reader.readtext(filepath, detail=1, paragraph=False)
        text = ' '.join([t for (_, t, c) in results if c > 0.1])
        print(f"[OCR] EasyOCR extracted {len(text)} chars: {text[:100]}...")
        return text
    except Exception as e:
        print(f"[OCR] EasyOCR also failed: {str(e)[:60]}")
        return ""


# Global history for demo purposes
_demo_history = []

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/verify', methods=['POST'])
def verify():
    news_text = ''
    input_type = 'text'
    extracted_text = None

    # Check for image upload first
    if 'screenshot' in request.files:
        file = request.files['screenshot']
        if file and file.filename and allowed_file(file.filename):
            input_type = 'image'
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            try:
                extracted_text = _vlm_ocr(filepath)
                if not extracted_text or len(extracted_text.strip()) < 5:
                    # Fallback to EasyOCR if VLM fails
                    extracted_text = _easyocr_fallback(filepath)
                news_text = extracted_text
                print(f"[OCR] Final text ({len(extracted_text)} chars): {extracted_text[:150]}")
            except Exception as e:
                flash(f'OCR failed: {str(e)[:100]}')
                return redirect(url_for('index'))
            finally:
                if os.path.exists(filepath):
                    os.remove(filepath)

    # Fall back to text input
    if not news_text:
        news_text = request.form.get('news_text', '').strip()
        input_type = 'text'

    if not news_text:
        flash('Please enter a news claim or upload a screenshot.')
        return redirect(url_for('index'))

    # Run the multi-agent pipeline
    start = time.time()
    try:
        result = controller.process_news(news_text)
    except Exception as e:
        return render_template('error.html', error=str(e))
    processing_time = round(time.time() - start, 1)
    
    # Enforce minimum 10-second delay for UI animations
    if processing_time < 10.0:
        time.sleep(10.0 - processing_time)

    # Generate a dossier ID
    dossier_id = f"VRX-{int(time.time()) % 9999:04d}-ALPHA"
    timestamp = time.strftime('%Y.%m.%d // %H:%M UTC')

    # Save to history for demo
    dossier = {
        'id': dossier_id,
        'timestamp': timestamp,
        'claim': news_text[:120] + ('...' if len(news_text) > 120 else ''),
        'verdict': result['final_verdict'],
        'confidence': result['confidence'],
        'full_context': {
            'result': result,
            'news_text': news_text,
            'extracted_text': extracted_text,
            'input_type': input_type,
            'processing_time': processing_time,
            'dossier_id': dossier_id,
            'timestamp': timestamp
        }
    }
    _demo_history.insert(0, dossier)
    # Issue 4B: Cap history to prevent unbounded memory growth
    del _demo_history[50:]

    return render_template(
        'result.html',
        result=result,
        news_text=news_text,
        extracted_text=extracted_text,
        input_type=input_type,
        processing_time=processing_time,
        dossier_id=dossier_id,
        timestamp=timestamp
    )


@app.route('/history')
def history():
    return render_template('history.html', history=_demo_history)


@app.route('/dossier/<id>')
def view_dossier(id):
    # Find the dossier in history
    for dossier in _demo_history:
        if dossier['id'] == id:
            return render_template('result.html', **dossier['full_context'])
    return redirect(url_for('history'))


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000, use_reloader=False)

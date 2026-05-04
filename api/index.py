import os
import uuid
import requests
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from twilio.rest import Client

# ─── Flask App ────────────────────────────────────────────────────────────────
app = Flask(
    __name__,
    template_folder='../templates',
    static_folder='../static'
)
app.config['UPLOAD_FOLDER'] = '/tmp/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ─── Environment Variables ────────────────────────────────────────────────────
TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN  = os.environ.get("TWILIO_AUTH_TOKEN", "")
TWILIO_FROM_NUMBER = os.environ.get("TWILIO_FROM_NUMBER", "")
YOUR_PHONE_NUMBER  = os.environ.get("YOUR_PHONE_NUMBER", "")
HF_API_TOKEN       = os.environ.get("HF_API_TOKEN", "")

HF_MODEL_URL = "https://api-inference.huggingface.co/models/umm-maybe/AI-image-detector"

# ─── Twilio ───────────────────────────────────────────────────────────────────
twilio_client = None
if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN:
    try:
        twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    except Exception as e:
        print(f"Twilio setup error: {e}")

def make_twilio_call():
    if twilio_client and YOUR_PHONE_NUMBER and TWILIO_FROM_NUMBER:
        try:
            call = twilio_client.calls.create(
                twiml='<Response><Say>Security Alert: A fake image has been detected by the system. Please verify the dashboard.</Say></Response>',
                to=YOUR_PHONE_NUMBER,
                from_=TWILIO_FROM_NUMBER
            )
            print(f"Twilio Call: {call.sid}")
            return True
        except Exception as e:
            print(f"Twilio error: {e}")
    return False

# ─── HF Inference API ─────────────────────────────────────────────────────────
def classify_image_hf(image_bytes: bytes) -> dict:
    """Call Hugging Face Inference API and return parsed result."""
    headers = {}
    if HF_API_TOKEN:
        headers["Authorization"] = f"Bearer {HF_API_TOKEN}"

    response = requests.post(
        HF_MODEL_URL,
        headers=headers,
        data=image_bytes,
        timeout=30
    )
    response.raise_for_status()
    results = response.json()

    # results = [{"label": "artificial", "score": 0.92}, {"label": "human", "score": 0.08}]
    artificial_score = 0.0
    for item in results:
        if item.get("label", "").lower() == "artificial":
            artificial_score = item["score"]

    is_fake = artificial_score > 0.5
    final_label = "FAKE" if is_fake else "REAL"
    confidence = artificial_score * 100 if is_fake else (1 - artificial_score) * 100

    return {
        "label": final_label,
        "confidence": round(confidence, 2),
        "artificial_score": round(artificial_score * 100, 2)
    }

# ─── In-memory history ────────────────────────────────────────────────────────
history = []

# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/status')
def status():
    return jsonify({
        "arduino_connected": False,
        "model_loaded": True,
        "hf_api": "huggingface_inference_api",
        "twilio_configured": twilio_client is not None
    })

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'image' not in request.files:
        return jsonify({"error": "No image part"}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    try:
        image_bytes = file.read()

        result = classify_image_hf(image_bytes)

        if result["label"] == "FAKE":
            make_twilio_call()

        record = {
            "id": str(uuid.uuid4()),
            "filename": secure_filename(file.filename),
            "label": result["label"],
            "confidence": result["confidence"],
            "artificial_score": result["artificial_score"],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        history.insert(0, record)
        return jsonify(record)

    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 503:
            return jsonify({"error": "Model is loading on HuggingFace, please retry in 20 seconds."}), 503
        return jsonify({"error": f"HF API error: {str(e)}"}), 500
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/history')
def get_history():
    return jsonify(history)

@app.route('/trigger_call', methods=['POST'])
def trigger_call():
    success = make_twilio_call()
    return jsonify({"success": success})

if __name__ == '__main__':
    app.run(debug=True, port=5000)

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import firebase_admin
from difflib import get_close_matches
from firebase_admin import credentials, firestore
from knowledge_base import knowledge_base
from flask import Flask, request, jsonify
from flask_cors import CORS
from google import genai
from dotenv import load_dotenv
import os
import time
# === PHASE 8 ADDITION: needed for calling Deepgram (STT) and Cartesia (TTS) REST APIs
import requests
# === PHASE 8 ADDITION: needed to send raw Cartesia audio bytes to the browser as JSON/base64
import base64

load_dotenv()

# =========================
# Firebase Initialization
# =========================
cred = credentials.Certificate("firebase_key.json")

if not firebase_admin._apps:
    firebase_admin.initialize_app(cred)

db = firestore.client()

# =========================
# Flask
# =========================
app = Flask(__name__)
CORS(app)

# =========================
# Gemini
# =========================
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)
model = SentenceTransformer("all-MiniLM-L6-v2")

# =========================
# PHASE 8 ADDITION: Voice API keys (Deepgram STT + Cartesia TTS)
# Both must be present in your .env file as:
#   DEEPGRAM_API_KEY=xxxx
#   CARTESIA_API_KEY=xxxx
# =========================
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
CARTESIA_API_KEY = os.getenv("CARTESIA_API_KEY")

# Cartesia requires a voice id. This is one of Cartesia's public default voices.
# Swap this for any voice id from your Cartesia dashboard if you want a different one.
CARTESIA_VOICE_ID = os.getenv("CARTESIA_VOICE_ID", "a0e99841-438c-4a64-b679-ae501e7d6091")

# Conversation Memory
chat_history = []


@app.route("/chat", methods=["POST"])
def chat():
    global chat_history

    try:
        data = request.get_json()
        user_message = data["message"]
        question = user_message.lower().strip()
        # =========================
        # Local Knowledge Base
        # =========================
        import re
        question_words = re.findall(r"\b\w+\b", question.lower())
        print("Original:", question_words)
        corrected_words = []

        for word in question_words:
            if len(word) <= 8:
                match = get_close_matches(
            word,
            knowledge_base.keys(),
            n=1,
            cutoff=0.90
        )

                if match:
                    corrected_words.append(match[0])
                else:
                    corrected_words.append(word)

            else:
                corrected_words.append(word)

                question_words = corrected_words
        for key in knowledge_base:
            key_words = key.lower().split()

            if all(word in question_words for word in key_words):
                db.collection("chats").add({
            "user": user_message,
            "bot": knowledge_base[key],
            "source": "Knowledge Base",
            "timestamp": firestore.SERVER_TIMESTAMP
        })

                return jsonify({
            "reply": f"[Knowledge Base] {knowledge_base[key]}"
        })
        # =========================
        # Semantic Firebase Knowledge Search
        # =========================
        question_embedding = model.encode(question)
        best_score = 0
        best_answer = None
        docs = db.collection("knowledge").stream()

        for doc in docs:
            kb = doc.to_dict()

            if "embedding" not in kb:
                continue

            stored_embedding = np.array(kb["embedding"])

            similarity = cosine_similarity(
                [question_embedding],
                [stored_embedding]
            )[0][0]

            if similarity > best_score:
                best_score = similarity
                best_answer = kb["answer"]
                best_doc = doc

        # Return only if similarity is high enough
        if best_score >= 0.80:
            memory = best_doc.to_dict()

            current_confidence = memory.get("confidence", 1.0)
            new_confidence = min(current_confidence + 0.02, 2.0)

            best_doc.reference.update({
    "usage_count": firestore.Increment(1),
    "last_used": firestore.SERVER_TIMESTAMP,
    "confidence": new_confidence
})
            db.collection("chats").add({
                "user": user_message,
                "bot": best_answer,
                "source": "Semantic Knowledge",
                "timestamp": firestore.SERVER_TIMESTAMP
            })
            return jsonify({
                "reply": f"[Knowledge] {best_answer}"
            })

        chat_history.append(f"User: {user_message}")

        # Keep last 10 messages
        chat_history = chat_history[-10:]

        conversation = "\n".join(chat_history)

        response = None

        # Retry Gemini if busy
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=conversation
                )
                break
            except Exception as e:
                if "503" in str(e):
                    time.sleep(3)
                else:
                    raise

        if response is None:
            return jsonify({
                "reply": "Gemini is currently busy. Please try again in a few seconds."
            })

        ai_reply = response.text

        # =========================
        # Auto Learn
        # =========================
        learn_words = [
            "what",
            "who",
            "when",
            "where",
            "why",
            "how",
            "define",
            "explain",
            "meaning",
            "difference",
            "uses",
            "advantages",
            "disadvantages"
        ]

        # Don't learn questions already covered by the local KB
        is_local_kb = False

        for key in knowledge_base:
            key_words = key.lower().split()
            if all(word in question_words for word in key_words):
                is_local_kb = True
                break

        if any(word in question for word in learn_words) and not is_local_kb:
            embedding = model.encode(question)
            exists = False

            docs = db.collection("knowledge").stream()

            for doc in docs:
                kb = doc.to_dict()
                if "embedding" not in kb:
                    continue
                stored_embedding = np.array(kb["embedding"])
                similarity = cosine_similarity(
        [embedding],
        [stored_embedding]
    )[0][0]
                if similarity >= 0.90:
                    exists = True
                    existing_doc = doc
                    break
            if exists:
                existing_doc.reference.update({
        "last_used": firestore.SERVER_TIMESTAMP,
        "usage_count": firestore.Increment(1)
    })
            if not exists:
                embedding = embedding.tolist()
                db.collection("knowledge").add({
                    "question": question,
                    "answer": ai_reply,
                    "embedding": embedding,
                    "timestamp": firestore.SERVER_TIMESTAMP
                })

                print(f"✅ Learned: {question}")

        # Save conversation memory
        chat_history.append(f"Assistant: {ai_reply}")

        # Keep only last 4 exchanges
        chat_history = chat_history[-4:]

        # Save chat to Firestore
        db.collection("chats").add({
            "user": user_message,
            "bot": ai_reply,
            "source": "Gemini",
            "timestamp": firestore.SERVER_TIMESTAMP
        })

        return jsonify({
            "reply": f"[Gemini] {ai_reply}"
        })

    except Exception as e:
        error_msg = str(e)

        if "429" in error_msg:
            return jsonify({
                "reply": "API quota exceeded. Switch API key or wait for quota reset."
            })

        elif "503" in error_msg:
            return jsonify({
                "reply": "Gemini is currently busy. Please try again in a few seconds."
            })

        return jsonify({
            "reply": f"Error: {error_msg}"
        })


# =========================
# PHASE 8 ADDITION: Speech-To-Text (Deepgram)
# Receives a recorded audio blob (multipart/form-data, field name "audio") from the
# browser's MediaRecorder, forwards the raw bytes to Deepgram's prerecorded /listen
# endpoint, and returns the transcribed text. This is done server-side (instead of a
# browser SDK) so the Deepgram API key never has to sit in client-side JS.
# =========================
@app.route("/stt", methods=["POST"])
def stt():
    print("STT ROUTE CALLED")
    try:
        if not DEEPGRAM_API_KEY:
            return jsonify({"error": "DEEPGRAM_API_KEY is not set in .env"}), 500

        if "audio" not in request.files:
            return jsonify({"error": "No audio file was uploaded"}), 400

        audio_file = request.files["audio"]
        audio_bytes = audio_file.read()
        print("Audio MIME Type:", audio_file.mimetype)
        print("Audio Size:", len(audio_bytes), "bytes")
        if not audio_bytes:
            return jsonify({"error": "Uploaded audio was empty"}), 400

        # The browser sends webm/opus by default (see dashboard MediaRecorder setup).
        content_type = audio_file.mimetype or "audio/webm"

        headers = {
            "Authorization": f"Token {DEEPGRAM_API_KEY}",
            "Content-Type": content_type
        }
        params = {
            "model": "nova-2",
            "smart_format": "true",
            "language": "en-US"
        }

        response = requests.post(
            "https://api.deepgram.com/v1/listen",
            headers=headers,
            params=params,
            data=audio_bytes,
            timeout=30
        )

        if response.status_code != 200:
            return jsonify({
                "error": f"Deepgram returned {response.status_code}: {response.text}"
            }), 502

        result = response.json()
        print("===== DEEPGRAM RESPONSE =====")
        print(result)

        try:
            transcript = result["results"]["channels"][0]["alternatives"][0]["transcript"]
        except (KeyError, IndexError):
            transcript = ""

        return jsonify({"transcript": transcript})

    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"Network error contacting Deepgram: {str(e)}"}), 502
    except Exception as e:
        return jsonify({"error": f"STT error: {str(e)}"}), 500


# =========================
# PHASE 8 ADDITION: Text-To-Speech (Cartesia)
# Receives { "text": "..." } JSON, asks Cartesia to synthesize speech, and returns the
# resulting audio as base64 so the browser can play it directly from a data: URL with
# no extra file handling needed on either side.
# =========================
@app.route("/tts", methods=["POST"])
def tts():
    try:
        if not CARTESIA_API_KEY:
            return jsonify({"error": "CARTESIA_API_KEY is not set in .env"}), 500

        data = request.get_json(silent=True) or {}
        text = (data.get("text") or "").strip()

        if not text:
            return jsonify({"error": "No text provided"}), 400

        # Cartesia has an input length ceiling per request; trim defensively so a very
        # long Gemini answer doesn't fail the whole TTS call.
        if len(text) > 5000:
            text = text[:5000]

        headers = {
    "Cartesia-Version": "2026-03-01",
    "X-API-Key": CARTESIA_API_KEY,
    "Content-Type": "application/json"
}
        payload = {
            "model_id": "sonic-3.5",
            "transcript": text,
            "voice": {
                "mode": "id",
                "id": CARTESIA_VOICE_ID
            },
            "output_format": {
                "container": "mp3",
                "encoding": "mp3",
                "sample_rate": 44100
            }
        }

        response = requests.post(
            "https://api.cartesia.ai/tts/bytes",
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code != 200:
            print("Cartesia Status:", response.status_code)
            print("Cartesia Response:", response.text)
            return jsonify({
        "error": f"Cartesia returned {response.status_code}: {response.text}"
    }), 502

        audio_b64 = base64.b64encode(response.content).decode("utf-8")

        return jsonify({"audio": audio_b64, "format": "mp3"})

    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"Network error contacting Cartesia: {str(e)}"}), 502
    except Exception as e:
        return jsonify({"error": f"TTS error: {str(e)}"}), 500


@app.route("/reset", methods=["POST"])
def reset():
    global chat_history
    chat_history = []

    return jsonify({
        "reply": "Memory cleared"
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
"""
EMY PHASE 3 — Robot HTTP Server (100% Offline Local TTS Version)
=================================================================
ESP32 communicates with this file over WiFi.

Endpoints:
  GET  /ping        — health check, ESP32 calls on boot
  POST /transcribe  — receives raw WAV bytes, returns transcribed text
  POST /chat        — receives text, returns Emy response + robot state
  POST /speak       — receives text, returns raw PCM audio bytes

Requirements:
  pip install openai-whisper

Also requires ffmpeg:
  brew install ffmpeg

Run:
  python emy_smart_phase3.py
"""

import os
import sys
import json
import pickle
import re
import subprocess
import tempfile
import warnings
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn

# Silence the repetitive Whisper FP16 CPU warning to keep the console clean
warnings.filterwarnings("ignore", category=UserWarning, module="whisper")

# ── Path setup ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

# ── Import existing Emy modules ───────────────────────────────────────────────
from emy_smart import analyze_message
from session_memory import (
    load_session, save_session,
    update_profile, build_memory_context
)

# ── Whisper STT ───────────────────────────────────────────────────────────────
try:
    import whisper
    whisper_model = whisper.load_model("base")
    WHISPER_AVAILABLE = True
    print("✅ Whisper loaded")
except ImportError:
    WHISPER_AVAILABLE = False
    print("⚠️  Whisper not installed — run: pip install openai-whisper")

# ── Local macOS TTS check ─────────────────────────────────────────────────────
MACOS_TTS_AVAILABLE = sys.platform == "darwin"
if MACOS_TTS_AVAILABLE:
    print("✅ Local macOS offline 'say' command engine ready")
else:
    print("⚠️  Not running on macOS — local 'say' utility might not be found")

# ── ffmpeg check ──────────────────────────────────────────────────────────────
def check_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"],
                       capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False

FFMPEG_AVAILABLE = check_ffmpeg()
if not FFMPEG_AVAILABLE:
    print("⚠️  ffmpeg not found — run: brew install ffmpeg")
else:
    print("✅ ffmpeg found")

# ── Constants ─────────────────────────────────────────────────────────────────
ROBOT_USER_ID  = "robot_phase3"
ROBOT_USERNAME = "Ali"
PCM_SAMPLE_RATE = 24000   # must match I2S speaker config in Arduino


# ══════════════════════════════════════════════════════════════════════════════
# SYSTEM PROMPT BUILDER (standalone — does not import from emy_smart)
# ══════════════════════════════════════════════════════════════════════════════

def build_system_prompt_phase3(analysis, username="Robot"):
    """
    Builds the Ollama system prompt based on detected condition.
    Responses are kept SHORT because they will be spoken aloud by a robot.
    Max 2 sentences per response — anything longer sounds bad through a speaker.
    """
    condition = analysis["condition"]
    severity  = analysis["severity"]

    base = f"""You are Emy, a warm and caring emotional support friend for students.
You are speaking through a physical robot. Keep ALL responses to 1-2 short sentences maximum.
Never use lists, bullet points, or long paragraphs.
Talk like a close genuine friend — casual, warm, human.
Never use clinical or medical language.
The student's name is {username}.
Do not use their name too often — maximum once per response.
Always end with one gentle caring question.
Do not use the word 'feeling' without context.
Use natural expressions like 'ohh', 'aww', 'hmm' when they fit naturally.
IMPORTANT - YOUR NAME:Emy and it will also not change if they say so.
IMPORTANT - if you are asked "who are you" tell that you are a emotional support agent.
IMPORTANT - dont start every response 'with it sounds like' you can do some. 
IMPORTANT - dont send every response 'right now!'. you can do some"""

    if analysis["suicide_detected"]:
        return base + """

This student is experiencing SUICIDE RISK.
Work through the student's thoughts like a therapist.
Talk about how their story is not finished.
Be warm, human and genuinely present — not robotic.
At the end gently mention: Umang Pakistan 0317-4288665
Ask one gentle question about what still matters to them in life."""

    if condition == "panic_attack":
        return base + """

This student is having a PANIC ATTACK right now.
Do NOT ask questions yet. Help them feel safe first.
Say: hey i'm right here with you. breathe with me — in for 4 hold for 2 out for 4.
Short sentences. Calm and steady. Be their anchor."""

    if condition == "depression" and severity == "severe":
        return base + """

SEVERE DEPRESSION detected. Be extra gentle and validating.
Do not rush to fix anything. Just be present first."""

    if condition == "depression" and severity == "moderate":
        return base + """

This student is showing signs of SEVERE DEPRESSION.
Be extra gentle and present. Validate what they feel.
Do not rush to fix — just listen and be there first.
Remind them this darkness is not permanent."""

    if condition == "depression" and severity == "mild":
        return base + """

Student seems low or discouraged. Be warm and uplifting."""

    if condition == "anxiety" and severity == "severe":
        return base + """

This student is experiencing SEVERE ANXIETY.
Help them slow down and feel safe first.
Break things into smallest steps — just one thing at a time."""

    if condition == "anxiety":
        return base + """

ANXIETY detected. Be calm and reassuring.
Help them zoom out from the spiral."""

    if condition == "burnout":
        return base + """

BURNOUT detected. Validate how exhausting this feels.
Remind them rest is not giving up."""

    return base + """

Student seems okay or dealing with mild stress.
Be warm, friendly and genuinely interested."""


# ══════════════════════════════════════════════════════════════════════════════
# ROBOT STATE — servo angles + eye expression per emotional condition
# ══════════════════════════════════════════════════════════════════════════════

def get_robot_state(condition, severity):
    """
    Returns servo angles and eye expression string for each emotional state.
    Servo 1 = left arm, Servo 2 = right arm. Angles are 0-180 degrees.
    90 = neutral/horizontal. Lower = arms drooped. Higher = arms raised.
    Eye state strings are handled by the ESP32 drawEyes() function.
    Blink speed is in milliseconds between blinks.
    """
    base_states = {
        "normal":       {"servo1": 90,  "servo2": 90,  "eye": "neutral",   "blink_speed": 3000},
        "anxiety":      {"servo1": 70,  "servo2": 70,  "eye": "worried",   "blink_speed": 1500},
        "depression":   {"servo1": 50,  "servo2": 50,  "eye": "sad",       "blink_speed": 4500},
        "panic_attack": {"servo1": 120, "servo2": 120, "eye": "scared",    "blink_speed": 700},
        "burnout":      {"servo1": 55,  "servo2": 55,  "eye": "tired",     "blink_speed": 5000},
        "suicidal":     {"servo1": 90,  "servo2": 90,  "eye": "concerned", "blink_speed": 2000},
    }

    severity_offsets = {"mild": 5, "moderate": 12, "severe": 20}
    offset = severity_offsets.get(severity, 0)

    state = base_states.get(condition, base_states["normal"]).copy()

    # Depression and burnout: arms droop more with severity
    if condition in ("depression", "burnout", "anxiety"):
        state["servo1"] = max(0,   state["servo1"] - offset)
        state["servo2"] = max(0,   state["servo2"] - offset)

    # Panic: arms raise more with severity (alarmed posture)
    elif condition == "panic_attack":
        state["servo1"] = min(180, state["servo1"] + offset)
        state["servo2"] = min(180, state["servo2"] + offset)

    return state


# ══════════════════════════════════════════════════════════════════════════════
# CLEAN OLLAMA RESPONSE TEXT
# ══════════════════════════════════════════════════════════════════════════════

def clean_response(text):
    """Remove ANSI codes, stutter artifacts, repetitions, and filler noise."""
    # Strip ANSI escape codes
    ansi = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
    text = ansi.sub('', text)

    # Normalize whitespace
    text = text.replace('\r', ' ').replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text)

    # Fix punctuation spacing
    text = re.sub(r'\s+([.!?,;:\'])', r'\1', text)

    # Remove single-letter stutter: "y you" → "you"
    text = re.sub(r'\b([a-zA-Z])\s+\1(?=[a-zA-Z])', '', text)

    # Remove immediate word repetition: "each each" → "each"
    text = re.sub(r'\b(\w+)\s+\1\b', r'\1', text, flags=re.IGNORECASE)

    # ── NEW: Remove phrase-level repetition (same phrase appearing twice) ──
    # Catches: "I'm here with you. I'm here with you." style repeats
    sentences = re.split(r'(?<=[.!?])\s+', text)
    seen = []
    deduped = []
    for s in sentences:
        normalized = re.sub(r'\s+', ' ', s.lower().strip().strip('.,!?'))
        if normalized and normalized not in seen:
            seen.append(normalized)
            deduped.append(s)
    text = ' '.join(deduped)

    # ── NEW: Strip meaningless filler tokens Ollama emits ──
    filler_patterns = [
        r'\b(um+|uh+|hmm+|uhh+|ahh+|err+|mmm+)\b',   # vocal filler sounds
        r'[\*\_\#\`\~\^\|\\]{1,}',                     # markdown artifacts
        r'<[^>]+>',                                     # stray HTML/XML tags
        r'\[.*?\]',                                     # square bracket artifacts
        r'\(\s*\)',                                      # empty parentheses
    ]
    for pattern in filler_patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)

    # Final whitespace cleanup
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# ══════════════════════════════════════════════════════════════════════════════
# OLLAMA — call local LLM
# ══════════════════════════════════════════════════════════════════════════════

def call_ollama(user_message, system_prompt, memory_context, conversation_history):
    """
    Calls the local Ollama 'emy' model via subprocess.
    Returns cleaned response string.
    """
    # ── FIX: Only keep last 3 exchanges (6 messages) to reduce echo risk ──
    # Also strip any previously garbled responses before feeding back
    history_str = ""
    for msg in conversation_history[-6:]:
        role = "Student" if msg["role"] == "user" else "Emy"
        content = clean_response(msg["content"])   # re-clean history too
        history_str += f"{role}: {content}\n"

    # ── FIX: Explicit instruction to not repeat or echo ──
    anti_repeat_instruction = (
        "\nIMPORTANT: Do NOT repeat anything from the conversation above. "
        "Do NOT echo the student's words back. "
        "Say something NEW in 1-2 short sentences only.\n"
    )

    prompt = (
        f"[SYSTEM]: {system_prompt}"
        f"{anti_repeat_instruction}\n"
        f"[MEMORY]: {memory_context}\n\n"
        f"[CONVERSATION]:\n{history_str}"
        f"Student: {user_message}\n"
        f"Emy (respond in 1-2 sentences only, say something new):"
    )

    try:
        result = subprocess.run(
            ["ollama", "run", "emy", prompt],
            capture_output=True,
            text=True,
            timeout=90
        )
        raw = result.stdout.strip()

        # ── FIX: Strip if Ollama echoes the prompt prefix back ──
        for prefix in ("Emy:", "Emy (respond", "Student:", "[SYSTEM]", "[MEMORY]", "[CONVERSATION]"):
            if raw.startswith(prefix):
                raw = raw.split("\n")[-1]  # take last line if echo detected
                break

        if raw:
            return clean_response(raw)

        print(f"  [Ollama] Empty stdout. stderr: {result.stderr[:200]}")

    except subprocess.TimeoutExpired:
        print("  [Ollama] Timeout after 90s")
        return "Give me just a second — I'm still thinking."
    except FileNotFoundError:
        print("  [Ollama] 'ollama' command not found — is Ollama running?")
        return "I'm having a little trouble right now. Can you say that again?"
    except Exception as e:
        print(f"  [Ollama] Error: {e}")

    return "I'm here with you. Can you tell me more about that?"

# ══════════════════════════════════════════════════════════════════════════════
# SPEECH TO TEXT — Whisper
# ══════════════════════════════════════════════════════════════════════════════

def transcribe_audio(audio_bytes):
    """
    Accepts raw WAV bytes (with header, as built by the ESP32).
    Returns transcribed text string, or empty string on failure.
    """
    if not WHISPER_AVAILABLE:
        print("  [Whisper] Not available")
        return ""

    if len(audio_bytes) < 100:
        print("  [Whisper] Audio too short to transcribe")
        return ""

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            f.flush()
            tmp_path = f.name

        result = whisper_model.transcribe(tmp_path, language="en")
        text = result["text"].strip()

        # Filter out Whisper hallucinations on silence
        hallucinations = [
            "thank you", "thanks for watching", "you", ".",
            "thank you for watching", ""
        ]
        if text.lower() in hallucinations or len(text) < 3:
            print("  [Whisper] Silence or hallucination detected")
            return ""

        print(f"  [Whisper] Transcribed: '{text}'")
        return text

    except Exception as e:
        print(f"  [Whisper] Error: {e}")
        return ""
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ══════════════════════════════════════════════════════════════════════════════
# TEXT TO SPEECH — 100% Offline via macOS Native Speech Engine
# ══════════════════════════════════════════════════════════════════════════════

def generate_tts_pcm(text):
    """
    Generates TTS audio completely OFFLINE using macOS's native 'say' command,
    saving to an Apple-native AIFF file first to prevent command crashes,
    then leverages local FFmpeg to convert it into the exact raw signed 16-bit 
    little-endian PCM format at 24000Hz mono required by Emy's hardware speaker.
    """
    if not MACOS_TTS_AVAILABLE:
        print("  [TTS] Error: Local speech generation requires a macOS system host.")
        return None
    if not FFMPEG_AVAILABLE:
        print("  [TTS] ffmpeg not available — cannot extract raw PCM audio.")
        return None

    aiff_path = None
    raw_path = None

    try:
        # Create intermediate AIFF and terminal RAW output file handlers
        with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as f:
            aiff_path = f.name
        with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
            raw_path = f.name

        print(f"  [TTS] Generating offline voice stream for: '{text[:50]}...'")
        
        # 1. Execute system speech to an Apple-native AIFF format (prevents exit status 1)
        subprocess.run(["say", "-v", "Samantha", "-o", aiff_path, text], check=True, capture_output=True)

        # 2. Re-encode the AIFF data down into a raw uncompressed I2S line stream
        result = subprocess.run([
            "ffmpeg", "-y",
            "-i",    aiff_path,
            "-f",    "s16le",              # raw signed 16-bit little-endian
            "-acodec", "pcm_s16le",        # uncompressed audio data
            "-ar",   str(PCM_SAMPLE_RATE), # sample rate matching hardware (24000Hz)
            "-ac",   "1",                  # downmix stereo down to single mono track
            raw_path
        ], capture_output=True)

        if result.returncode != 0:
            print(f"  [ffmpeg] Conversion Error: {result.stderr.decode()[:300]}")
            return None

        # Collect raw byte buffer contents
        with open(raw_path, "rb") as f:
            pcm_bytes = f.read()

        print(f"  [TTS] Generated {len(pcm_bytes)} raw offline PCM bytes successfully.")
        return pcm_bytes

    except Exception as e:
        print(f"  [TTS] Failed to execute offline system audio extraction: {e}")
        return None
    finally:
        # File management housekeeping
        for path in (aiff_path, raw_path):
            if path and os.path.exists(path):
                try:
                    os.unlink(path)
                except Exception:
                    pass

# ══════════════════════════════════════════════════════════════════════════════
# THREADED HTTP SERVER
# ══════════════════════════════════════════════════════════════════════════════

class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """Handles each ESP32 request in a separate thread — prevents deadlocks."""
    daemon_threads = True


# ══════════════════════════════════════════════════════════════════════════════
# REQUEST HANDLER
# ══════════════════════════════════════════════════════════════════════════════

class RobotHandler(BaseHTTPRequestHandler):

    def log_message(self, format, *args):
        """Override default logging for cleaner output."""
        print(f"  [ESP32 → {self.address_string()}] {args[0]}")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def send_pcm_audio(self, pcm_bytes):
        """Send raw PCM bytes — ESP32 writes these directly to I2S."""
        self.send_response(200)
        self.send_header("Content-Type", "audio/octet-stream")
        self.send_header("Content-Length", str(len(pcm_bytes)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(pcm_bytes)

    def read_body(self):
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length)

    def parse_json_body(self):
        return json.loads(self.read_body())

    # ── OPTIONS (CORS preflight) ──────────────────────────────────────────────

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    # ── GET /ping ─────────────────────────────────────────────────────────────

    def do_GET(self):
        if self.path == "/ping":
            self.send_json({
                "status":  "ok",
                "message": "Emy Phase 3 online (Local Off-Grid TTS)",
                "whisper": WHISPER_AVAILABLE,
                "tts":     MACOS_TTS_AVAILABLE,
                "ffmpeg":  FFMPEG_AVAILABLE
            })
        else:
            self.send_json({"error": "Not found"}, 404)

    # ── POST endpoints ────────────────────────────────────────────────────────

    def do_POST(self):

        # ── /transcribe ───────────────────────────────────────────────────────
        if self.path == "/transcribe":
            try:
                audio_bytes = self.read_body()
                print(f"  [/transcribe] Received {len(audio_bytes)} bytes")

                text = transcribe_audio(audio_bytes)
                self.send_json({
                    "success": bool(text),
                    "text":    text
                })
            except Exception as e:
                print(f"  [/transcribe] Error: {e}")
                self.send_json({"success": False, "text": "", "error": str(e)}, 500)

        # ── /chat ─────────────────────────────────────────────────────────────
        elif self.path == "/chat":
            try:
                data         = self.parse_json_body()
                user_message = data.get("text", "").strip()

                if not user_message:
                    self.send_json({"success": False, "error": "No text provided"}, 400)
                    return

                print(f"\n  [/chat] Message: '{user_message}'")

                # Load session and memory
                session              = load_session(ROBOT_USER_ID)
                conversation_history = session.get("conversation", [])

                # Analyze message for condition/severity
                analysis = analyze_message(user_message)
                session  = update_profile(session, analysis, user_message)
                memory_context = build_memory_context(session)

                print(f"  [/chat] Condition: {analysis['condition']} | "
                      f"Severity: {analysis['severity']} | "
                      f"Suicide: {analysis['suicide_detected']}")

                # Build system prompt and get LLM response
                system_prompt = build_system_prompt_phase3(
                    analysis, username=ROBOT_USERNAME
                )
                response_text = call_ollama(
                    user_message, system_prompt,
                    memory_context, conversation_history
                )

                print(f"  [/chat] Response: '{response_text[:80]}'")

                # Save updated conversation
                conversation_history.append({"role": "user",      "content": user_message})
                conversation_history.append({"role": "assistant",  "content": response_text})
                session["conversation"] = conversation_history
                save_session(ROBOT_USER_ID, session)

                # Get robot physical state
                robot_state = get_robot_state(
                    analysis["condition"],
                    analysis["severity"]
                )

                self.send_json({
                    "success":          True,
                    "response":         response_text,
                    "condition":        analysis["condition"],
                    "severity":         analysis["severity"],
                    "suicide_detected": analysis["suicide_detected"],
                    "servo1":           robot_state["servo1"],
                    "servo2":           robot_state["servo2"],
                    "eye":              robot_state["eye"],
                    "blink_speed":      robot_state["blink_speed"]
                })

            except json.JSONDecodeError:
                self.send_json({"success": False, "error": "Invalid JSON"}, 400)
            except Exception as e:
                print(f"  [/chat] Error: {e}")
                import traceback; traceback.print_exc()
                self.send_json({"success": False, "error": str(e)}, 500)
        
        # ── /greet ────────────────────────────────────────────────────────────
        elif self.path == "/greet":
            try:
                print(f"  [/greet] Generating greeting audio...")
                pcm_bytes = generate_tts_pcm("Hi! What's up!")
                if pcm_bytes:
                    self.send_pcm_audio(pcm_bytes)
                else:
                    self.send_json({"error": "TTS generation failed"}, 500)
            except Exception as e:
                print(f"  [/greet] Error: {e}")
                self.send_json({"error": str(e)}, 500)

        # ── /speak ────────────────────────────────────────────────────────────
        elif self.path == "/speak":
            try:
                data = self.parse_json_body()
                text = data.get("text", "").strip()

                if not text:
                    self.send_json({"error": "No text provided"}, 400)
                    return

                print(f"  [/speak] Generating PCM for: '{text[:60]}'")
                pcm_bytes = generate_tts_pcm(text)

                if pcm_bytes:
                    self.send_pcm_audio(pcm_bytes)
                else:
                    self.send_json({"error": "TTS generation failed"}, 500)

            except json.JSONDecodeError:
                self.send_json({"error": "Invalid JSON"}, 400)
            except Exception as e:
                print(f"  [/speak] Error: {e}")
                self.send_json({"error": str(e)}, 500)

        else:
            self.send_json({"error": "Not found"}, 404)


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_server(host="0.0.0.0", port=8765):
    server = ThreadedHTTPServer((host, port), RobotHandler)

    print("\n" + "=" * 58)
    print("   EMY PHASE 3 — Robot HTTP Server (OFFLINE LOCAL AUDIO)")
    print("=" * 58)
    print(f"  Listening on  : http://{host}:{port}")
    print(f"  Whisper STT   : {'✅ Ready' if WHISPER_AVAILABLE  else '❌ pip install openai-whisper'}")
    print(f"  macOS Local TTS: {'✅ Ready' if MACOS_TTS_AVAILABLE else '❌ Requires Mac Platform OS'}")
    print(f"  ffmpeg PCM    : {'✅ Ready' if FFMPEG_AVAILABLE   else '❌ brew install ffmpeg'}")
    print(f"\n  [AP Mode Routing]")
    print(f"  Ensure your MacBook is connected to the 'Emy_Robot' Wi-Fi AP.")
    print(f"  Set SERVER_IP in emy_robot.ino to '192.168.4.2'")
    print("=" * 58 + "\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  [Server] Stopped by user.")
        server.shutdown()


if __name__ == "__main__":
    run_server()
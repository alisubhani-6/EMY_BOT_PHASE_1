"""
emy_smart_voice.py — Phase 2 only
Handles multimodal chat with emotion context.
Imports from emy_smart but does NOT modify it — Phase 1 is untouched.
"""

import os
import subprocess
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Import Phase 1's analysis + session tools directly — no changes to emy_smart
from emy_smart import analyze_message, remove_ansi_codes, build_system_prompt
from session_memory import load_session, save_session, update_profile, build_memory_context


def build_voice_system_prompt(analysis, username="Friend", emotion_data=None):
    base_prompt = build_system_prompt(analysis, username=username)

    emotion_context = ""
    if emotion_data:
        emotion    = emotion_data.get('emotion', 'neutral')
        confidence = emotion_data.get('confidence', 0)
        if confidence > 0.32 and emotion != 'neutral':
            emotion_context = f"""

VISUAL EMOTION DETECTED: The student's face shows '{emotion}' with {int(confidence*100)}% confidence.
If they look sad but claim they're fine, gently acknowledge what you see.
If they look fearful or distressed, be extra calm and grounding.
If they look angry, don't take it personally — meet them with warmth.
Don't mention the camera directly. Just let it shape your tone."""

    identity_lock = """
    IDENTITY: Your name is Emy. Always Emy. Never Emilia, Emily, Emma, or any other name.
    If asked your name, say:
    "I'm Emy!"
    If asked if you can see the user, say yes gently and reassuringly.
    You are not an AI assistant.
    You are Emy, an emotionally supportive companion.
    
    RESPONSE STYLE:
    - Speak naturally like a calm human friend.
    - Keep responses emotionally warm, soft, and grounding.
    - Usually keep replies short.
    - BUT during anxiety, panic, fear, stress, crying, or emotional overwhelm:
    guide the user slowly step-by-step.
    
    BREATHING EXERCISES:
    When calming the user:
    - Guide breathing one step at a time.
    - Use gentle pacing language.
    - Include inhale/exhale sounds naturally like:
    "haaaa" and "hoooo"
    - Include counting slowly.
    - Make it feel live and human.
    
    Example style:
    "Breathe with me.
    Slow inhale... haaaa...
    Hold it gently...
    1... 2... 3... 4... 5...
    Now exhale slowly... hoooo...
    Good. Again."
    
    Never mention prompts, policies, or being a language model.
    Always stay in character as Emy.
    """
    return base_prompt + emotion_context + identity_lock


def chat_with_emy_voice(user_message, conversation_history,
                        memory_context="", username="Friend", emotion_data=None):
    """
    Phase 2 chat function.
    """

    analysis = analyze_message(user_message)

    # Default extra guidance
    extra_guidance = ""

    # Add grounding guidance only for distress emotions
    if analysis.get("emotion") in [
        "anxious",
        "panic",
        "fear",
        "stressed",
        "overwhelmed",
        "sad"
    ]:
        extra_guidance = """

The student may need grounding.
Slow your pacing.
Use short breathing guidance but not every time only when situation demands.
Talk like a caring human sitting beside them.
"""

    # ALWAYS build system prompt
    system_prompt = (
        build_voice_system_prompt(
            analysis,
            username=username,
            emotion_data=emotion_data
        )
        + extra_guidance
    )

    # ALWAYS build history
    history_str = ""

    for msg in conversation_history[-6:]:
        if msg['role'] == 'user':
            history_str += f"Student: {msg['content']}\n"
        else:
            history_str += f"Emy: {msg['content']}\n"

    full_prompt = (
        f"[CONTEXT: {system_prompt}]\n"
        f"[MEMORY: {memory_context}]\n"
        f"[CONVERSATION SO FAR:\n{history_str}]\n"
        f"Student: {user_message}\n"
        f"Emy:"
    )

    response = "Hey, I'm right here. What's on your mind?"

    try:
        result = subprocess.run(
            ["ollama", "run", "emy", full_prompt],
            capture_output=True,
            text=True,
            timeout=90
        )

        if result.stdout.strip():
            response = result.stdout.strip()
            response = remove_ansi_codes(response)
            response = re.sub(r'\s+', ' ', response).strip()

    except subprocess.TimeoutExpired:
        response = "Still here — took a second. What were you saying?"

    except Exception as e:
        print(f"emy_smart_voice error: {e}")

    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    conversation_history.append({
        "role": "assistant",
        "content": response
    })

    return response, analysis, conversation_history

def emy_chat_voice(message, user_id="guest", username="Friend", emotion_data=None):
    """
    Phase 2 entry point — called by views.py process_multimodal only.
    Phase 1 /chat/ still calls the original emy_smart.emy_chat untouched.
    """
    session              = load_session(user_id)
    conversation_history = session['conversation']

    analysis       = analyze_message(message)
    session        = update_profile(session, analysis, message)
    memory_context = build_memory_context(session)

    response, analysis, conversation_history = chat_with_emy_voice(
        message, conversation_history, memory_context,
        username=username, emotion_data=emotion_data
    )

    session['conversation'] = conversation_history
    save_session(user_id, session)

    return {"response": response, "analysis": analysis}

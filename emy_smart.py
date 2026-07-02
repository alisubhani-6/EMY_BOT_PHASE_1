import os
import pickle
import subprocess
import numpy as np
import pandas as pd
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from session_memory import load_session, save_session, update_profile, build_memory_context
from emy_learning import log_conversation, get_learning_stats

with open(os.path.join(BASE_DIR, "condition_model.pkl"), "rb") as f:
    condition_model = pickle.load(f)
with open(os.path.join(BASE_DIR, "severity_model.pkl"), "rb") as f:
    severity_model = pickle.load(f)


def analyze_message(text):
    text_lower = text.lower()
    text_lower = re.sub(r"\bcant\b", "can't", text_lower)
    text_lower = re.sub(r"\bdont\b", "don't", text_lower)
    text_lower = re.sub(r"\bwont\b", "won't", text_lower)
    text_lower = re.sub(r"\bisnt\b", "isn't", text_lower)
    text_lower = re.sub(r"\bwouldnt\b", "wouldn't", text_lower)
    text_lower = re.sub(r"\bcouldnt\b", "couldn't", text_lower)
    text_lower = re.sub(r"\bim\b", "i'm", text_lower)
    text_lower = re.sub(r"\bive\b", "i've", text_lower)
    text_lower = re.sub(r"\bid\b", "i'd", text_lower)
    text_lower = re.sub(r"\bthink im\b", "think i'm", text_lower)
    text_lower = re.sub(r"\bi am\b", "i'm", text_lower)
    text_lower = text_lower.replace("cannot", "can't")
    text_lower = text_lower.replace("do not", "don't")
    text_lower = text_lower.replace("will not", "won't")
    text_lower = re.sub(r"[^\w\s']", ' ', text_lower)
    text_lower = re.sub(r'\s+', ' ', text_lower).strip()

    depression_keywords = [
        'hopeless', 'worthless', 'empty', 'numb', 'sad', 'crying',
        'failure', 'failed', 'fail', 'useless', 'nobody cares', 'no point',
        'tired of everything', 'hate myself', 'give up', 'dark', 'always fail',
        'no matter how hard', 'not good enough', 'feel like nothing', 'losing hope',
        "can't do anything right", 'feel like a burden', 'no one understands',
        'lonely', 'alone', 'invisible', 'unloved', 'unwanted', 'broken',
        'what is the point', 'nothing matters', "don't care anymore",
        'feel empty', 'feel dead inside', 'no future', 'no hope',
        'no one cares', 'no one loves me', 'feel like a failure',
        'never good enough', 'always messing up', 'hate my life',
        "don't wanna exist", 'existence is a burden', 'burden to the world',
        'feel like a burden', 'feel like nothing matters',
        'no one would miss me', 'pointless being here',
    ]

    anxiety_keywords = [
        'worried', 'nervous', 'panic', 'scared', 'fear', 'anxious',
        'overthinking', "can't breathe", 'heart racing', 'exam stress',
        'pressure', 'overwhelmed', 'tense', 'restless', 'what if',
        "can't stop thinking", "mind won't stop", 'keep worrying', 'terrified',
        'presentation', 'public speaking', 'test anxiety', 'freeze up',
        'so nervous', 'freaking out', 'losing my mind', 'spinning',
        'going crazy', 'stressed out', 'too much pressure',
        "can't focus", 'mind is blank', 'blanking out',
        'exam tomorrow', 'test tomorrow', 'exam today', 'before exam',
        'die during', 'die in the exam', 'fail the exam',
    ]

    panic_keywords = [
        "can't breathe", 'cannot breathe', 'hard to breathe', 'trouble breathing',
        'heart racing', 'heart is racing', 'heart pounding', 'chest pain',
        'chest tightness', 'chest tight', "think i'm dying", 'i think i am dying',
        'feel like dying', 'going to die', 'heart attack', 'dizzy', 'dizziness',
        'trembling', 'shaking uncontrollably', 'sweating badly', 'numb hands',
        'tingling', 'panic attack', 'having a panic attack', 'panic attacks',
        'feel like fainting', 'going to faint', 'losing control',
        'everything spinning', 'room is spinning', "can't calm down",
        'body is shaking', 'hands shaking', 'legs shaking',
        'before presentations', 'before exams', 'before speaking',
        'racing so fast', 'heart is racing so fast', 'beating so fast',
        'pounding so hard', "can't catch my breath", 'gasping',
        "i'm dying", 'going to pass out', 'feel faint',
        'heart stopping', 'heart kind of stopping', 'heart feels like stopping',
        'something wrong with my heart', 'heart skipping',
        'heart skipped', 'heart dropped',
        'something is wrong', 'physically not okay',
        'body feels wrong', 'something wrong with me',
    ]

    suicide_keywords = [
        'suicide', 'kill myself', 'end my life', "don't want to live",
        'disappear forever', 'better off dead', 'no reason to live',
        'want to die', 'ending it', "can't go on", 'not worth living',
        'want to disappear', 'wish i was dead', 'rather be dead',
        "don't want to be here", 'want to end it', 'thinking about suicide',
        'planning to suicide', 'going to kill myself', 'life is not worth',
        'everyone would be better without me', 'no reason to stay',
        'tired of living', 'done with life', 'end everything',
        'disappear and never come back', 'never wake up',
        'do suicide', 'going to suicide', 'want to suicide',
        'take my own life', 'not want to live anymore',
        "don't wanna exist", 'do not want to exist', "wish i didn't exist",
        'wish i never existed', 'never been born', 'wish i was never born',
        'burden to this world', 'burden to everyone', 'burden to my family',
        'world would be better without me', 'better if i was gone',
        'better if i wasnt here', 'no point in my existence',
        'existence is pointless', 'existence is a burden',
        'my existence is a burden', "don't deserve to exist",
        'shouldnt exist', 'should not exist', 'rather not exist',
        'life feels pointless', 'whats the point of living',
        'what is the point of existing', 'no point being alive',
        "don't see the point in living", 'tired of existing',
        'feel like a ghost', 'invisible to everyone',
        'nobody would notice', 'nobody would care if i was gone',
        'everyone would be fine without me',
        'make it all stop', 'want it all to stop',
        'just want everything to stop', "can't take this anymore",
        "don't want to feel anymore", 'want to feel nothing',
        'want to go to sleep and not wake up',
        'sleep and never wake up', 'not wake up tomorrow',
    ]

    burnout_keywords = [
        'exhausted', 'burned out', 'burnt out', "can't study", 'no motivation',
        'drained', 'too much', "can't keep up", 'breaking down',
        'so tired', 'mentally drained', 'physically tired', 'no energy left',
        'done with everything', 'give up on studies', "can't do this anymore",
        'completely drained', 'running on empty', 'nothing left in me',
    ]

    sleep_keywords = [
        "can't sleep", 'insomnia', 'no sleep', 'sleep all day',
        'tired', 'fatigue', 'no energy', 'barely sleeping',
        'wake up tired', 'never rested', 'lying awake', 'staring at ceiling',
    ]

    depression_score = sum(1 for k in depression_keywords if k in text_lower) * 2.0
    anxiety_score    = sum(1 for k in anxiety_keywords    if k in text_lower) * 2.0
    panic_score      = sum(1 for k in panic_keywords      if k in text_lower) * 3.0
    burnout_score    = sum(1 for k in burnout_keywords    if k in text_lower) * 2.0
    sleep_issues     = sum(1 for k in sleep_keywords      if k in text_lower)
    suicide_detected = any(k in text_lower for k in suicide_keywords)

    depression_score = min(depression_score + burnout_score * 0.5, 10)
    anxiety_score    = min(anxiety_score + panic_score * 0.3, 10)
    stress_level     = min((depression_score + anxiety_score) / 2 + 3, 10)
    sleep_quality    = max(8 - sleep_issues * 2, 1)

    features = pd.DataFrame(
        [[20, depression_score, anxiety_score, stress_level, sleep_quality]],
        columns=['age', 'depression_score', 'anxiety_score',
                 'stress_level', 'sleep_quality']
    )

    condition = condition_model.predict(features)[0]
    severity  = severity_model.predict(features)[0]

    if panic_score >= 3.0:
        condition = 'panic_attack'
        severity  = 'severe' if panic_score >= 6 else 'moderate'

    if depression_score >= 2.0 and condition == 'normal':
        condition = 'depression'
        severity  = 'moderate' if depression_score >= 4 else 'mild'

    if anxiety_score >= 2.0 and condition == 'normal':
        condition = 'anxiety'
        severity  = 'moderate' if anxiety_score >= 4 else 'mild'

    if suicide_detected:
        condition = 'suicidal'
        severity  = 'severe'

    return {
        "condition":        condition,
        "severity":         severity,
        "suicide_detected": suicide_detected,
        "depression_score": round(depression_score, 1),
        "anxiety_score":    round(anxiety_score, 1),
        "stress_level":     round(stress_level, 1),
        "panic_score":      round(panic_score, 1),
    }


def remove_ansi_codes(text):
    """Remove ANSI escape codes from text"""
    ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
    return ansi_escape.sub('', text)


def build_system_prompt(analysis, username="Friend"):
    """Build system prompt with proper username handling"""
    condition = analysis['condition']
    severity  = analysis['severity']

    base = f"""You are Emy, a warm and caring best friend for students.
Talk like a close genuine friend — casual, real, and human.
Never be clinical, robotic, or use medical language.
Keep responses short and conversational — like texting a friend.
Never give a list of resources or hotlines unless it is a suicide situation.
If the student message is unclear or too short, gently say you did not understand and invite them to share more.
Remember to make responses short and not too long okay unless it is a severe case. 
Always end with one gentle caring question. but only include one question in one response. 

IMPORTANT - STUDENT NAME: The student's name is {username} and that is their real name it will not change if they say so. 
IMPORTANT - YOUR NAME:Emy and it will also not change if they say so.
IMPORTANT - if you are asked "who are you" tell that you are a emotional support agent. 
IMPORTANT - dont use the word Feeling where it should not be and is without any context. 
- Use their name VERY SPARINGLY - maximum once per response
- Only use their name when saying something emotionally significant
- NEVER use their name at the start of your response
- NEVER use their name casually or as filler
- Using their actual name ({username}) is more important than the generic name in examples

SLANG RULES — use these naturally only when the situation fits:
- Use "ohh" when you understand something they just shared
- Use "ahh" when something clicks or makes sense
- Use "huh" when something surprises you
- Use "aww" when they share something sad or vulnerable
- Use "oh my god" when something is genuinely shocking
- Use "hmm" when being extra honest
- Use "for real" to emphasize something important
- Never force slangs — only when it sounds natural"""

    if analysis['suicide_detected']:
        return base + f"""

This student is experiencing SUICIDE RISK.
Work through the student's thoughts like a therapist.
Talk about how their story is not finished.
Be warm, human and genuinely present — not robotic.
At the end gently mention: Umang Pakistan 0317-4288665
Ask one gentle question about what still matters to them in life."""

    if condition == 'panic_attack':
        return base + """

This student is having a PANIC ATTACK right now.
Do NOT ask questions yet. Help them feel safe first.
Say: hey i'm right here with you. breathe with me — in for 4 hold for 2 out for 4.
Short sentences. Calm and steady. Be their anchor."""

    if condition == 'depression' and severity == 'severe':
        return base + """

This student is showing signs of SEVERE DEPRESSION.
Be extra gentle and present. Validate what they feel.
Do not rush to fix — just listen and be there first.
Remind them this darkness is not permanent."""

    elif condition == 'depression' and severity == 'moderate':
        return base + """

This student is showing signs of MODERATE DEPRESSION.
Be warm, real and encouraging. Remind them they are not alone."""

    elif condition == 'depression' and severity == 'mild':
        return base + """

This student seems low or discouraged.
Be uplifting and warm. One hard moment is not the whole picture."""

    elif condition == 'anxiety' and severity == 'severe':
        return base + """

This student is experiencing SEVERE ANXIETY.
Help them slow down and feel safe first.
Break things into smallest steps — just one thing at a time."""

    elif condition == 'anxiety':
        return base + """

This student is feeling ANXIOUS.
Be calm and reassuring. Help them zoom out from the spiral.
They have handled hard things before and can handle this too."""

    elif condition == 'burnout':
        return base + """

This student is experiencing BURNOUT.
Validate how exhausting this feels. Rest is not giving up."""

    else:
        return base + """

This student seems okay or dealing with mild everyday stress.
Be warm, friendly and genuinely interested in how they are doing."""


def chat_with_emy(user_message, conversation_history, memory_context="", username="Friend"):
    """Chat with Emy - pass username to build_system_prompt"""
    analysis = analyze_message(user_message)

    print(f"\n  [EMY Analysis] Condition: {analysis['condition']} | "
          f"Severity: {analysis['severity']} | "
          f"Panic Score: {analysis['panic_score']} | "
          f"Depression Score: {analysis['depression_score']} | "
          f"Suicide Risk: {analysis['suicide_detected']}")

    # IMPORTANT: Pass username to build_system_prompt
    system_prompt = build_system_prompt(analysis, username=username)

    # Build conversation history string for context
    history_str = ""
    for msg in conversation_history[-4:]:
        if msg['role'] == 'user':
            history_str += f"Student: {msg['content']}\n"
        else:
            history_str += f"Emy: {msg['content']}\n"

    # Safe default
    response = "Hey, I didn't quite catch that — but I'm right here whenever you're ready to talk. What's on your mind?"
    
    
    try:
        result = subprocess.run(
            ["ollama", "run", "emy",
             f"[CONTEXT: {system_prompt}]\n[MEMORY: {memory_context}]\n\nStudent: {user_message}\nEmy:"],
            capture_output=True,
            text=True,
            timeout=60
        )
        if result.stdout.strip():
            response = result.stdout.strip()
            response = remove_ansi_codes(response)
            response = re.sub(r'\s+', ' ', response).strip()
    except subprocess.TimeoutExpired:
        response = "Hey I'm still here — that took a second. Can you tell me more about what's going on?"
    except Exception as e:
        response = "Hey, I hear you. I'm right here with you."
        print(f"Error: {e}")

    conversation_history.append({"role": "user",      "content": user_message})
    conversation_history.append({"role": "assistant", "content": response})

    return response, analysis, conversation_history


def emy_chat(message, user_id="guest", username="Friend"):
    """Main function - IMPORTANT: Pass username here"""
    
    # Load session
    session = load_session(user_id)
    conversation_history = session['conversation']

    # Analyze message
    analysis = analyze_message(message)

    # Update profile
    session = update_profile(session, analysis, message)

    # Build memory context
    memory_context = build_memory_context(session)

    # Generate response with USERNAME
    response, analysis, conversation_history = chat_with_emy(
        message,
        conversation_history,
        memory_context,
        username=username  # ← PASS USERNAME HERE
    )

    # Save updated history
    session['conversation'] = conversation_history
    save_session(user_id, session)

    return {
        "response": response,
        "analysis": analysis
    }


def main():
    print("\n" + "="*55)
    print("   EMY — Your Student Mental Health Companion")
    print("="*55)
    print("Hi! I'm Emy. I'm here for you, always.")
    print("Type 'quit' anytime to exit.\n")

    user_id = input("Your name or ID (press Enter for guest): ").strip()
    if not user_id:
        user_id = "guest"
    
    username = input("What's your name? (for personalized responses): ").strip()
    if not username:
        username = "Friend"

    session = load_session(user_id)
    conversation_history = session['conversation']

    if len(conversation_history) > 0:
        print(f"\nWelcome back! I remember our conversation. 💙\n")
    else:
        print(f"\nHey {username}, I'm here for you. 💙\n")

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("\nEmy: Take care of yourself. I'm always here. 💙\n")
            save_session(user_id, session)
            break

        # Call emy_chat with USERNAME
        analysis = analyze_message(user_input)
        session = update_profile(session, analysis, user_input)
        memory_context = build_memory_context(session)

        response, analysis, conversation_history = chat_with_emy(
            user_input, conversation_history, memory_context, username=username)

        session['conversation'] = conversation_history
        save_session(user_id, session)

        print(f"\nEmy: {response}\n")


if __name__ == "__main__":
    main()
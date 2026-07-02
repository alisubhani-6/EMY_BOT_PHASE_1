import json
import os
from datetime import datetime

SESSIONS_DIR = "sessions"
os.makedirs(SESSIONS_DIR, exist_ok=True)

def get_session_file(user_id):
    return f"{SESSIONS_DIR}/{user_id}.json"

def load_session(user_id):
    path = get_session_file(user_id)
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {
        "user_id": user_id,
        "created": datetime.now().isoformat(),
        "last_seen": datetime.now().isoformat(),
        "conversation": [],
        "profile": {
            "detected_conditions": [],
            "topics_discussed": [],
            "name_mentioned": None,
            "crisis_history": False
        }
    }

def save_session(user_id, session_data):
    session_data["last_seen"] = datetime.now().isoformat()
    path = get_session_file(user_id)
    with open(path, "w") as f:
        json.dump(session_data, f, indent=2)

def update_profile(session, analysis, user_message):
    condition = analysis['condition']
    if condition not in session['profile']['detected_conditions']:
        session['profile']['detected_conditions'].append(condition)
    if analysis['suicide_detected']:
        session['profile']['crisis_history'] = True
    words = user_message.lower().split()
    name_triggers = ['my name is', 'i am ', "i'm "]
    for trigger in name_triggers:
        if trigger in user_message.lower():
            idx = user_message.lower().find(trigger) + len(trigger)
            possible_name = user_message[idx:idx+20].split()[0].strip('.,!')
            if len(possible_name) > 1:
                session['profile']['name_mentioned'] = possible_name.capitalize()
    return session

def build_memory_context(session):
    profile = session['profile']
    context = ""
    if profile.get('name_mentioned'):
        context += f"The student's name is {profile['name_mentioned']}. "
    if profile.get('detected_conditions'):
        clean = [c for c in profile['detected_conditions'] if c != 'normal']
        if clean:
            context += f"In this session they have shown signs of: {', '.join(clean)}. "
    if profile.get('crisis_history'):
        context += "This student has expressed crisis thoughts earlier in this session — be extra gentle. "
    recent = session['conversation'][-6:]
    if recent:
        context += "\nRecent conversation:\n"
        for msg in recent:
            role = "Student" if msg['role'] == 'user' else "Emy"
            context += f"{role}: {msg['content']}\n"
    return context

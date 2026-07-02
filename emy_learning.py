import json
import os
from datetime import datetime

LEARNING_FILE = "emy_learned_responses.json"

def load_learning_data():
    if os.path.exists(LEARNING_FILE):
        with open(LEARNING_FILE, "r") as f:
            return json.load(f)
    return {
        "total_conversations": 0,
        "condition_counts": {},
        "good_responses": [],
        "patterns_learned": []
    }

def save_learning_data(data):
    with open(LEARNING_FILE, "w") as f:
        json.dump(data, f, indent=2)

def log_conversation(user_message, emy_response, condition, severity, continued):
    """
    Log every conversation silently.
    continued = True means student kept talking (good response)
    continued = False means student went quiet (possibly bad response)
    """
    data = load_learning_data()
    data['total_conversations'] += 1

    if condition not in data['condition_counts']:
        data['condition_counts'][condition] = 0
    data['condition_counts'][condition] += 1

    if continued and len(emy_response) > 20:
        entry = {
            "timestamp": datetime.now().isoformat(),
            "condition": condition,
            "severity": severity,
            "user_message": user_message,
            "emy_response": emy_response,
            "engagement": "continued"
        }
        data['good_responses'].append(entry)
        if len(data['good_responses']) > 500:
            data['good_responses'] = data['good_responses'][-500:]

    save_learning_data(data)

def get_learning_stats():
    data = load_learning_data()
    print("\n=== EMY Learning Stats ===")
    print(f"Total conversations: {data['total_conversations']}")
    print(f"Conditions seen: {data['condition_counts']}")
    print(f"Good responses saved: {len(data['good_responses'])}")
    print("==========================\n")
    return data

def export_for_finetuning():
    data = load_learning_data()
    good = data['good_responses']
    if len(good) < 50:
        print(f"Only {len(good)} good responses — need at least 50 to fine-tune")
        return
    training_data = []
    for entry in good:
        training_data.append({
            "messages": [
                {"role": "user", "content": entry['user_message']},
                {"role": "assistant", "content": entry['emy_response']}
            ]
        })
    filename = f"data/emy_learned_{datetime.now().strftime('%Y%m%d')}.jsonl"
    with open(filename, "w") as f:
        for item in training_data:
            f.write(json.dumps(item) + "\n")
    print(f"Exported {len(training_data)} conversations to {filename}")
    print("You can now use this file to fine-tune EMY!")

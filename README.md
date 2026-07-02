# EMY (Emotional Support Agent)

## Overview

**EMY (Emotional Support Agent)** is an AI-powered emotional support system designed to assist users by identifying mental health concerns, emotional distress patterns, and providing empathetic conversational support. The project combines machine learning, psychological assessment datasets, and a Large Language Model (LLM) to understand user emotions and generate supportive responses.

> **Note:** EMY is intended as a supportive tool and is not a substitute for professional medical, psychological, or psychiatric care.

---

## Features

* Emotion and stress detection
* Mental health risk assessment
* Depression and anxiety analysis
* Loneliness and social connection evaluation
* Burnout detection
* Panic attack prediction support
* Internet addiction and behavioral pattern analysis
* Context-aware emotional conversations powered by an LLM
* Personalized emotional support responses

---

## Tech Stack

### Machine Learning

* Python
* Pandas
* NumPy
* Scikit-learn
* TensorFlow / PyTorch

### Large Language Model

* Ollama
* Llama 3.2 3B

LLM Model Link:

https://ollama.com/library/llama3.2

---

## Datasets

The following datasets were used for training, evaluation, and research purposes:

### Mental Health Disorders

https://www.kaggle.com/datasets/guriya79/mental-health-disorder

### Stress Detection Dataset

https://www.kaggle.com/datasets/swadeshi/stress-detection-dataset

### Mental Health Dataset (Mendeley)

https://data.mendeley.com/datasets/3sjms2g2mf/1

### Panic Attacks Dataset

https://www.kaggle.com/datasets/arshmankhalid/panic-attacks-ml-ready-dataset

### Unhealthy Eating Habits Study

https://www.kaggle.com/datasets/lamebusang/unhealthy-eating-habits-tlokweng-village-study

### Social Anxiety Dataset

https://www.kaggle.com/datasets/natezhang123/social-anxiety-dataset

### Stress and Well-being of College Students

https://www.kaggle.com/datasets/ashutoshsingh22102/stress-and-well-being-data-of-college-students

### Loneliness and Social Connections

https://www.kaggle.com/datasets/arashnic/loneliness-and-social-connections

### Student Depression Dataset

https://www.kaggle.com/datasets/hopesb/student-depression-dataset

### Student Mental Health and Burnout Dataset

https://www.kaggle.com/datasets/sehaj1104/student-mental-health-and-burnout-dataset

### Internet Addiction, Depression and Anxiety Dataset

https://www.kaggle.com/datasets/mdismielhossenabir/internet-addiction-with-depression-anxiety

### PHQ-9 Depression Assessment Dataset

https://www.kaggle.com/datasets/thedevastator/phq-9-depression-assessment

### Suicide Watch Dataset

https://www.kaggle.com/datasets/nikhileswarkomati/suicide-watch

### Psychological Data Files (Figshare)

https://figshare.com/articles/dataset/Data_Files_SPSS_and_XLSX_Format_and_Variable_Codes_PDF_/24052236/2

### Student Mental Health Assessment Visualizations

https://github.com/NidhiU-24/Student-Mental-Health-Assessment/blob/main/Visualizations.pdf

---

## Project Structure

```text
EMY/
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
├── models/
├── notebooks/
├── src/
│   ├── preprocessing/
│   ├── training/
│   ├── inference/
│   └── chatbot/
├── api/
├── frontend/
├── README.md
└── requirements.txt
```

---

## Installation

### Clone the Repository

```bash
git clone <repository-url>
cd EMY
```

### Create a Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running Ollama

Install Ollama and pull the Llama 3.2 3B model:

```bash
ollama pull llama3.2
```

Run the model:

```bash
ollama run llama3.2
```

---

## Future Improvements

* Voice-based emotional support
* Multi-language support
* Crisis detection and escalation system
* Therapist recommendation module
* Personalized mental wellness plans
* Mobile application integration

---

## Ethical Considerations

EMY is designed to support mental wellness and emotional understanding. The system should not be used for medical diagnosis or emergency intervention. Users experiencing a mental health crisis should seek immediate assistance from qualified healthcare professionals or local emergency services.

---

## License

This project is intended for educational and research purposes. Please ensure compliance with the licensing terms of all datasets and third-party models used in this project.

---

## Authors

**EMY Development Team**

Building AI-powered emotional support through machine learning and large language models.

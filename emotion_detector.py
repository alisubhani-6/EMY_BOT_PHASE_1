"""
EMY PHASE 2 - EMOTION DETECTOR (FIXED VERSION)

Key changes:
- analyze_frame() now accepts the payload sent by face-api.js from the browser
  (which already did the heavy ML work), so no OpenCV heuristics needed for
  the multimodal flow.
- The old OpenCV path is kept as a fallback for any server-side usage.
- detect_suicide_risk_visual() now correctly maps face-api.js emotion names
  (which use 'fearful' not 'fear', 'disgusted' not 'disgust').
"""

import cv2
import numpy as np
import json
import base64
from collections import Counter
from io import BytesIO
import os

try:
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("⚠️  TensorFlow not available - emotion detection will use basic heuristics")


class EmotionDetector:

    # FIX: face-api.js uses these names — must match exactly
    FACEAPI_EMOTIONS = ['happy', 'sad', 'angry', 'fearful', 'surprised', 'neutral', 'disgusted']
    # Legacy names kept for backward compat
    LEGACY_EMOTIONS  = ['happy', 'sad', 'angry', 'fear',    'surprise',  'neutral', 'disgust']

    def __init__(self):
        self.emotions_list = self.FACEAPI_EMOTIONS
        self.model_loaded  = False
        self._load_emotion_model()

    def _load_emotion_model(self):
        try:
            if not TENSORFLOW_AVAILABLE:
                print("TensorFlow not available — using browser-side face-api.js")
                return False
            print("✅ Emotion detector initialized")
            self.model_loaded = True
            return True
        except Exception as e:
            print(f"⚠️  Could not load emotion model: {e}")
            return False

    # ─────────────────────────────────────────────────────────────
    #  PRIMARY PATH: accept pre-processed data from face-api.js
    # ─────────────────────────────────────────────────────────────
    def analyze_from_browser(self, emotion_data: dict) -> dict:
        """
        Accept the emotion payload already computed by face-api.js in the browser.
        emotion_data shape: { emotion: str, confidence: float, all_emotions: dict }

        This is the correct path for the multimodal view — no server-side
        CV processing needed since the browser already ran the ML model.
        """
        emotion    = emotion_data.get('emotion', 'neutral')
        confidence = float(emotion_data.get('confidence', 0.5))
        all_emo    = emotion_data.get('all_emotions', {emotion: confidence})

        # Normalise legacy names just in case frontend sends old names
        emotion = self._normalise_emotion_name(emotion)

        return {
            'emotion':     emotion,
            'confidence':  round(confidence, 2),
            'all_emotions': {self._normalise_emotion_name(k): round(v, 2)
                             for k, v in all_emo.items()},
            'source':  'browser_faceapi',
            'success': True
        }

    def _normalise_emotion_name(self, name: str) -> str:
        """Map legacy names to face-api.js canonical names."""
        mapping = {'fear': 'fearful', 'surprise': 'surprised', 'disgust': 'disgusted'}
        return mapping.get(name.lower(), name.lower())

    # ─────────────────────────────────────────────────────────────
    #  LEGACY PATH: server-side OpenCV heuristic (fallback only)
    # ─────────────────────────────────────────────────────────────
    def analyze_frame(self, frame_base64: str) -> dict:
        """
        Server-side analysis of a raw base64 frame.
        Still used by the /api/analyze-emotion/ endpoint for backward compat,
        but the multimodal flow now prefers analyze_from_browser().
        """
        try:
            if ',' in frame_base64:
                frame_data = base64.b64decode(frame_base64.split(',')[1])
            else:
                frame_data = base64.b64decode(frame_base64)

            nparr = np.frombuffer(frame_data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None or frame.size == 0:
                return self._empty_result('Invalid frame')

            emotion, confidence, all_emotions = self._detect_emotion_from_frame(frame)
            return {
                'emotion':     emotion,
                'confidence':  round(confidence, 2),
                'all_emotions': {k: round(v, 2) for k, v in all_emotions.items()},
                'source':  'server_opencv',
                'success': True
            }
        except Exception as e:
            print(f"Error analyzing frame: {e}")
            return self._empty_result(str(e))

    def _empty_result(self, error: str) -> dict:
        return {
            'emotion': 'neutral', 'confidence': 0,
            'all_emotions': {}, 'success': False, 'error': error
        }

    def _detect_emotion_from_frame(self, frame):
        try:
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            if len(faces) == 0:
                return 'neutral', 0.5, self._uniform_dist('neutral', 0.5)

            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            face_roi   = gray[y:y+h, x:x+w]
            emotion, confidence = self._analyze_face_features(face_roi)
            return emotion, confidence, self._uniform_dist(emotion, confidence)
        except Exception as e:
            print(f"Error detecting emotion: {e}")
            return 'neutral', 0.3, self._uniform_dist('neutral', 0.3)

    def _analyze_face_features(self, face_roi):
        try:
            mean_brightness = np.mean(face_roi)
            std_brightness  = np.std(face_roi)
            h = face_roi.shape[0]
            mouth_brightness = np.mean(face_roi[int(h*0.6):h, :])

            if std_brightness < 20:
                return 'neutral', 0.6
            elif mouth_brightness > mean_brightness + 10:
                return 'happy', 0.7
            elif mean_brightness < 80:
                return 'angry' if std_brightness > 40 else 'sad', 0.65
            elif mean_brightness > 150:
                return 'surprised', 0.55
            else:
                return 'neutral', 0.5
        except Exception:
            return 'neutral', 0.3

    def _uniform_dist(self, primary: str, confidence: float) -> dict:
        emotions = {e: 0.0 for e in self.FACEAPI_EMOTIONS}
        emotions[primary] = confidence
        remaining = (1.0 - confidence) / (len(self.FACEAPI_EMOTIONS) - 1)
        for e in self.FACEAPI_EMOTIONS:
            if e != primary:
                emotions[e] = remaining
        return emotions

    # ─────────────────────────────────────────────────────────────
    #  SEQUENCE ANALYSIS
    # ─────────────────────────────────────────────────────────────
    def analyze_sequence(self, frames_base64_list):
        if not frames_base64_list:
            return {
                'dominant_emotion': 'unknown', 'emotion_progression': [],
                'confidence_average': 0, 'emotion_change': 'unknown',
                'sadness_percentage': 0, 'frames_analyzed': 0,
                'success': False, 'error': 'No frames provided'
            }

        emotions_seq, confidences = [], []
        step = max(1, len(frames_base64_list) // 10)
        for i, frame_b64 in enumerate(frames_base64_list):
            if i % step == 0:
                result = self.analyze_frame(frame_b64)
                if result['success']:
                    emotions_seq.append(result['emotion'])
                    confidences.append(result['confidence'])

        if not emotions_seq:
            return {
                'dominant_emotion': 'unknown', 'emotion_progression': [],
                'confidence_average': 0, 'emotion_change': 'unknown',
                'sadness_percentage': 0, 'frames_analyzed': 0,
                'success': False, 'error': 'No valid frames analyzed'
            }

        dominant = Counter(emotions_seq).most_common(1)[0][0]
        sadness_pct = round(emotions_seq.count('sad') / len(emotions_seq) * 100, 1)

        trend = 'unknown'
        mid = len(emotions_seq) // 2
        if mid > 0:
            first_sad = emotions_seq[:mid].count('sad') / mid
            second_sad = emotions_seq[mid:].count('sad') / (len(emotions_seq) - mid)
            if second_sad > first_sad + 0.2:
                trend = 'deteriorating'
            elif second_sad < first_sad - 0.2:
                trend = 'improving'
            else:
                trend = 'stable'

        return {
            'dominant_emotion':   dominant,
            'emotion_progression': emotions_seq,
            'confidence_average': round(np.mean(confidences), 2),
            'emotion_change':     trend,
            'sadness_percentage': sadness_pct,
            'frames_analyzed':    len(emotions_seq),
            'success': True
        }

    # ─────────────────────────────────────────────────────────────
    #  RISK ANALYSIS
    # ─────────────────────────────────────────────────────────────
    def detect_suicide_risk_visual(self, emotion_analysis: dict) -> dict:
        """
        FIX: Now handles both face-api.js emotion names ('fearful', 'disgusted')
        and legacy names ('fear', 'disgust') correctly.
        """
        if not emotion_analysis.get('success'):
            return {
                'risk_score': 0, 'risk_level': 'unknown',
                'visual_indicators': [], 'confidence': 0,
                'warning': 'Analysis failed'
            }

        risk_score = 0.0
        indicators = []

        sadness_pct    = emotion_analysis.get('sadness_percentage', 0)
        emotion_change = emotion_analysis.get('emotion_change', '')
        confidence     = emotion_analysis.get('confidence_average', 0)
        dominant       = emotion_analysis.get('dominant_emotion', '')

        # Normalise dominant to handle both naming conventions
        dominant_norm = self._normalise_emotion_name(dominant)

        if sadness_pct > 70:
            risk_score += 0.3;  indicators.append('prolonged_sadness')
        elif sadness_pct > 50:
            risk_score += 0.15; indicators.append('moderate_sadness')

        if emotion_change == 'deteriorating':
            risk_score += 0.2;  indicators.append('deteriorating_mood')
        elif emotion_change == 'improving':
            risk_score -= 0.1

        # FIX: check normalised name so 'fearful' also registers
        if dominant_norm in ('sad', 'fearful') and confidence > 0.6:
            risk_score += 0.15; indicators.append('sustained_negative_emotion')

        risk_score = min(max(risk_score, 0), 1.0)
        risk_level = 'high' if risk_score >= 0.7 else ('moderate' if risk_score >= 0.4 else 'low')

        return {
            'risk_score':       round(risk_score, 2),
            'risk_level':       risk_level,
            'visual_indicators': indicators,
            'confidence':       round(confidence, 2),
            'warning': 'Visual analysis is supplementary. Always combine with text analysis.'
        }

    def combine_with_text_analysis(self, visual_analysis: dict, text_suicide_detected: bool) -> dict:
        visual_risk = visual_analysis.get('risk_score', 0)
        text_risk   = 0.9 if text_suicide_detected else 0.1
        combined    = (visual_risk + text_risk) / 2

        if visual_risk > 0.6 and text_risk > 0.6:
            agreement    = 'both_agree_high_risk'
            recommendation = 'IMMEDIATE_SUPPORT_NEEDED'
        elif visual_risk > 0.4 and text_risk > 0.4:
            agreement    = 'both_agree_moderate_risk'
            recommendation = 'ESCALATED_SUPPORT'
        elif abs(visual_risk - text_risk) > 0.3:
            agreement    = 'partial_agreement'
            recommendation = 'INVESTIGATE_FURTHER'
        else:
            agreement    = 'both_low_risk'
            recommendation = 'STANDARD_SUPPORT'

        combined_level = 'high' if combined >= 0.7 else ('moderate' if combined >= 0.4 else 'low')

        return {
            'combined_risk':  round(combined, 2),
            'combined_level': combined_level,
            'agreement':      agreement,
            'visual_risk':    round(visual_risk, 2),
            'text_risk':      round(text_risk, 2),
            'recommendation': recommendation
        }


# Singleton
detector = EmotionDetector()
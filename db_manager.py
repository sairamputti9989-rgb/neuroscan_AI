"""
db_manager.py - Patient Record Manager
"""
import json
import os
from datetime import datetime
from typing import Optional, List, Dict

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "patients.json")


def load_patients() -> List[Dict]:
    try:
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_patients(patients: List[Dict]) -> bool:
    try:
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        with open(DATA_PATH, "w", encoding="utf-8") as f:
            json.dump(patients, f, indent=2, ensure_ascii=False)
        return True
    except Exception:
        return False


def get_patient_by_id(patient_id: str) -> Optional[Dict]:
    for p in load_patients():
        if p.get("id") == patient_id:
            return p
    return None


def save_patient(patient: Dict) -> bool:
    patients = load_patients()
    for i, p in enumerate(patients):
        if p.get("id") == patient.get("id"):
            patients[i] = patient
            return save_patients(patients)
    patients.append(patient)
    return save_patients(patients)


def get_statistics() -> Dict:
    patients = load_patients()
    total = len(patients)
    strokes = sum(1 for p in patients if p.get("prediction") == "Stroke")
    normal = total - strokes
    ages = [p.get("age", 0) for p in patients if isinstance(p.get("age"), (int, float))]
    avg_age = round(sum(ages) / len(ages), 1) if ages else 0.0
    gender_stroke = {"Male": 0, "Female": 0}
    gender_normal = {"Male": 0, "Female": 0}
    for p in patients:
        g = p.get("gender", "Unknown")
        if g in gender_stroke:
            if p.get("prediction") == "Stroke":
                gender_stroke[g] += 1
            else:
                gender_normal[g] += 1
    return {
        "total": total,
        "strokes": strokes,
        "normal": normal,
        "stroke_rate": round(strokes / total * 100, 1) if total else 0,
        "avg_age": avg_age,
        "gender_stroke": gender_stroke,
        "gender_normal": gender_normal,
        "patients": patients,
    }


def generate_patient_id() -> str:
    existing = [p.get("id", "") for p in load_patients()]
    today = datetime.now().strftime("%Y%m%d")
    for i in range(1, 999):
        new_id = f"P{today}-{i:03d}"
        if new_id not in existing:
            return new_id
    return f"P{today}-999"

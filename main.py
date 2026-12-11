#!/usr/bin/env python3
"""
ML Antivirus - single-file desktop application (Python + Tkinter + Scikit-learn + SQLite)

Install:   pip install numpy scikit-learn joblib
Run:       python main.py

Static analysis only - scanned files are NEVER executed.

How the models train themselves (no CSV files):
  * Every scan stores the file's features in SQLite (data/antivirus.db).
  * Labels come from: known-threat hash matches, YOUR decisions ("Mark as malicious /
    safe") and folders you explicitly teach it ("Learn folder as CLEAN / MALWARE").
  * When enough labeled samples exist, all four algorithms (Random Forest, Logistic
    Regression, Decision Tree, SVM) compete automatically. The winner is picked by
    cross-validation on the training split and evaluated ONCE on a held-out test split
    that is never used for fitting or selection.
  * Until you have labeled data, a clearly marked DEMO model trained on SYNTHETIC data
    is used. It demonstrates the pipeline only and gives NO real protection.

Honesty notes: "Benign" means "no detection", never "proven safe". ML output is
probabilistic. Wrong labels make the model worse. models/model.pkl is a joblib (pickle)
file: only load model files you created yourself.

CHANGELOG (this revision)
  - SVM is trained with probability=False and scored via decision_function (sigmoid),
    fixing a crash when a class is small.
  - predict_malicious captures the pipeline once (thread-safe against reload).
  - Demo training will not overwrite an existing self-trained model on disk.
  - Stale UI callbacks from an old scan are ignored (scan generation counter).
  - Folder scans include files without an extension (renamed PE droppers).
  - Clean shutdown: stop scan, guard Tk after-callbacks after destroy().
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import sqlite3
import stat
import struct
import threading
import time
import tkinter as tk
import uuid
import warnings
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# ============================================================================
# Configuration
# ============================================================================
APP_NAME = "ML Antivirus"
APP_VERSION = "2.0.1"
FOUNDERS = "Nodira K. Nazirbaeva"

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
DATA_DIR = APP_DIR / "data"
QUARANTINE_DIR = APP_DIR / "quarantine"
LOGS_DIR = APP_DIR / "logs"  # only read for one-time import of v1 data
LANG_DIR = APP_DIR / "lang"
MODEL_PATH = MODELS_DIR / "model.pkl"
DB_PATH = DATA_DIR / "antivirus.db"

HASH_CHUNK = 1024 * 1024
SAMPLE_BYTES = 8 * 1024 * 1024
MAX_FILE_SIZE = 256 * 1024 * 1024

EXEC_EXT = {".exe", ".dll", ".sys", ".scr", ".msi", ".com"}
SCRIPT_EXT = {
    ".bat",
    ".cmd",
    ".ps1",
    ".vbs",
    ".js",
    ".jse",
    ".wsf",
    ".hta",
    ".py",
    ".sh",
}
ARCHIVE_EXT = {".zip", ".rar", ".7z", ".iso", ".jar", ".apk"}
DOC_EXT = {".pdf", ".doc", ".docx", ".xls", ".xlsx", ".docm", ".xlsm", ".pptm", ".lnk"}
SUPPORTED_EXT = EXEC_EXT | SCRIPT_EXT | ARCHIVE_EXT | DOC_EXT

SUSPICIOUS_THRESHOLD = 0.70  # P(malicious) >= this -> Suspicious
BENIGN_THRESHOLD = 0.30  # P(malicious) <= this -> Benign, otherwise Unknown
RANDOM_STATE = 42
TEST_SIZE = 0.25
MIN_PER_CLASS = 10  # labeled samples needed per class to self-train on collected data
AUTO_RETRAIN_DELTA = 10  # retrain automatically after this many new labeled samples

ALGO_ORDER = ("random_forest", "logistic_regression", "decision_tree", "svm")
ALGO_LABELS = {
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "svm": "Support Vector Machine",
}

# label priorities: a stronger source can overwrite a weaker one, never the reverse
PRIO_FOLDER, PRIO_HASH, PRIO_USER = 1, 2, 3

FEATURE_NAMES = [
    "size_log",
    "entropy",
    "printable_ratio",
    "is_pe",
    "n_sections",
    "max_section_entropy",
    "mean_section_entropy",
    "n_imported_dlls",
    "n_imported_funcs",
    "entry_in_last_section",
    "is_exec_ext",
    "is_script_ext",
    "is_archive_ext",
]

T = {  # theme
    "bg": "#0a0e16",
    "panel": "#111826",
    "elev": "#1a2335",
    "border": "#243049",
    "text": "#e8ecf5",
    "muted": "#8793ab",
    "accent": "#5b8cff",
    "accent_hi": "#7ca3ff",
    "violet": "#a78bfa",
    "ok": "#2dd4a0",
    "warn": "#ffb454",
    "danger": "#ff5d6c",
    "danger_bg": "#7a1f2b",
    "ok_bg": "#10302a",
    "warn_bg": "#352a14",
    "bad_bg": "#3a1820",
}
FONT = "Segoe UI"
MONO = "Consolas"
ICONS = {
    "Dashboard": "◉",
    "Scan": "⌕",
    "Results": "☷",
    "Quarantine": "⚠",
    "History": "⟲",
    "Model": "◎",
    "Settings": "⚙",
    "About": "ⓘ",
}


def ensure_dirs() -> None:
    for d in (MODELS_DIR, DATA_DIR, QUARANTINE_DIR, LANG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    write_default_languages()


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def human_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


# ============================================================================
# Internationalisation (JSON language files in ./lang/)
# ============================================================================
DEFAULT_LANGS: dict[str, dict[str, str]] = {
    "en": {
        "_name": "English",
        "nav.Dashboard": "Dashboard",
        "nav.Scan": "Scan",
        "nav.Results": "Results",
        "nav.Quarantine": "Quarantine",
        "nav.History": "History",
        "nav.Model": "Model",
        "nav.Settings": "Settings",
        "nav.About": "About",
        "sub.Dashboard": "Protection status and recent activity",
        "sub.Scan": "Analyse files or whole folders statically",
        "sub.Results": "Review detections, label them or quarantine",
        "sub.Quarantine": "Isolated files, restorable at any time",
        "sub.History": "Every scan stored in the local database",
        "sub.Model": "Models train themselves on the data you collect",
        "sub.Settings": "Language and local database",
        "sub.About": "About this project",
        "verdict.Benign": "Benign",
        "verdict.Suspicious": "Suspicious",
        "verdict.Unknown": "Unknown",
        "verdict.Failed": "Failed",
        "dash.scanned": "Files scanned",
        "dash.suspicious": "Suspicious",
        "dash.clean": "Clean (no detection)",
        "dash.labeled": "Labeled samples",
        "dash.breakdown": "Scan breakdown",
        "dash.latest": "Latest activity",
        "dash.total": "total",
        "dash.none": "No scans yet",
        "model.none": "No model",
        "model.training": "Training…",
        "model.demo": "DEMO model - synthetic data, no real protection",
        "model.starter": "Starter model",
        "model.collected": "Self-trained: {algo} (F1 {f1})",
        "col.time": "Time",
        "col.verdict": "Verdict",
        "col.file": "File",
        "col.source": "Source",
        "col.confidence": "Confidence",
        "col.size": "Size",
        "col.quarantined": "Quarantined",
        "col.original": "Original path",
        "col.sha": "SHA-256",
        "col.hash_match": "Hash match",
        "col.algorithm": "Algorithm",
        "col.cvf1": "CV F1",
        "col.selected": "Selected",
        "col.rows": "Samples",
        "col.mode": "Mode",
        "col.f1": "Test F1",
        "src.hash": "HASH MATCH",
        "src.ml": "ML",
        "src.quar": "QUARANTINED",
        "src.user": "USER",
        "scan.hero": "Scan for threats",
        "scan.files_btn": "Scan files…",
        "scan.folder_btn": "Scan folder…",
        "scan.stop": "Stop",
        "scan.idle": "Idle",
        "scan.stopping": "Stopping…",
        "scan.collecting": "Collecting files…",
        "scan.progress": "Scanning {i}/{total}: {path}",
        "scan.done": "Finished. {n} files processed.",
        "scan.stopped": "Stopped. {n} files processed.",
        "scan.pick_files": "Select files to scan",
        "scan.pick_folder": "Select folder to scan",
        "scan.note": "Files are analysed statically and are never executed, modified or deleted. “Clean” means no detection - not guaranteed safe.",
        "stat.scanned": "Scanned",
        "stat.clean": "Clean",
        "stat.suspicious": "Suspicious",
        "stat.unknown": "Unknown",
        "stat.failed": "Failed",
        "results.quarantine_btn": "Quarantine",
        "results.mark_bad": "Mark malicious",
        "results.mark_safe": "Mark safe",
        "results.select_first": "Select one or more results first.",
        "results.confirm_q": "Move {n} file(s) to quarantine?\nThey can be restored later from the Quarantine page.",
        "results.q_failed": "Some files could not be quarantined:",
        "results.confirm_bad": "Mark {n} file(s) as MALICIOUS?\nTheir hashes join the threat database and become training labels.",
        "results.confirm_safe": "Mark {n} file(s) as SAFE?\nThis becomes a training label for the models.",
        "results.labeled": "Saved. {n} file(s) labeled.",
        "results.no_data": "{n} file(s) skipped: no features were extracted.",
        "d.verdict": "Verdict",
        "d.confidence": "confidence",
        "d.conf_na": "n/a",
        "d.hash": "Hash match",
        "d.hash_yes": "YES - {name}",
        "d.hash_no": "no (does not imply safe)",
        "d.path": "Path",
        "d.size": "Size",
        "d.ext": "Ext",
        "d.type": "Type",
        "d.entropy": "Entropy",
        "d.sha": "SHA-256",
        "d.scanned": "Scanned",
        "d.notes": "Notes",
        "q.restore_btn": "Restore selected",
        "q.note": "Files are never deleted automatically.",
        "q.confirm_restore": "Restore {n} file(s) to their original location?",
        "q.restore_fail": "Restore failed: {err}",
        "h.clear_btn": "Clear history…",
        "h.confirm": "Permanently clear all scan history?\nCollected training samples are kept.",
        "yes": "yes",
        "no": "no",
        "mdl.data": "Training data",
        "mdl.clean": "Labeled clean",
        "mdl.malicious": "Labeled malicious",
        "mdl.unlabeled": "Unlabeled",
        "mdl.need": "Needs at least {n} samples of each class to self-train on your data.",
        "mdl.ready": "Ready - models self-train on your collected data.",
        "mdl.active": "Active model",
        "mdl.mode_demo": "DEMO (synthetic)",
        "mdl.mode_collected": "Self-trained",
        "mdl.candidates": "Algorithm competition (3-fold CV)",
        "mdl.runs": "Training history",
        "mdl.retrain": "Retrain now",
        "mdl.learn_clean": "Learn folder as CLEAN…",
        "mdl.learn_bad": "Learn folder as MALWARE…",
        "mdl.auto": "Models retrain automatically after every {n} new labeled samples. All four algorithms compete; the best by cross-validation is kept and evaluated once on a held-out test split.",
        "mdl.training": "Training models…",
        "mdl.trained": "Training finished: {algo}, test F1 {f1}",
        "mdl.learn_confirm_clean": "Treat every file in the next folder as CLEAN?\nChoose only a folder you fully trust. Wrong labels make the model worse.",
        "mdl.learn_confirm_bad": "Treat every file in the next folder as MALWARE?\nUse only real samples, handled in an isolated environment. Files are read, never executed.",
        "mdl.learning": "Learning from {path}: {n} files",
        "mdl.learned": "Learned {n} files as {label}.",
        "mdl.busy": "A training or learning task is already running.",
        "mdl.label_clean": "CLEAN",
        "mdl.label_bad": "MALWARE",
        "dlg.learn_clean": "Folder to learn as CLEAN",
        "dlg.learn_bad": "Folder to learn as MALWARE",
        "err.not_enough": "Not enough labeled data to train.",
        "set.language": "Language",
        "set.threats": "Known threats in database: {n}",
        "set.import_btn": "Import hash list (JSON)…",
        "set.imported": "Imported {n} hashes into the threat database.",
        "set.db": "Database: {path}",
        "set.threat_card": "Threat database",
        "set.data_card": "Collected data",
        "set.reset_btn": "Reset training data…",
        "set.reset_confirm": "Delete all collected samples and their labels?\nScan history and quarantine are kept.",
        "set.reset_done": "Training data cleared.",
        "set.busy_scan": "Stop the scan before changing the language.",
        "dlg.json_title": "Hash list (JSON)",
        "msg.error": "Error: {err}",
        "metrics.demo": "DEMO model trained on SYNTHETIC data - these numbers say nothing about real-world detection.",
        "metrics.collected": "Model self-trained on your collected samples. Metrics are on a held-out test split only; real-world results may differ.",
        "metrics.body": "Algorithm: {algo}   Trained: {trained}\nSamples: {rows}   Train/Test: {train}/{test}\nAccuracy {acc}  Precision {prec}  Recall {rec}  F1 {f1}\n\nConfusion matrix (rows = actual, cols = predicted)\n              Benign  Malicious\n  Benign      {tn:>6}  {fp:>9}\n  Malicious   {fn:>6}  {tp:>9}",
        "about.version": "Version",
        "about.desc": "Lightweight static file analysis with self-training ML malware classification, backed by a local SQLite database.",
        "about.founder": "Founder",
        "about.founded_by": "Founded by {names}",
        "about.disclaimer": "Predictions are probabilistic and are not proof that a file is malicious or safe.",
        "note.pe": "PE: {sections} sections, {dlls} DLLs, {funcs} imports, max section entropy {ent}",
        "note.too_large": "Skipped: file too large. Not classified as clean.",
        "note.hash_match": "Exact match in known-threat hash database.",
        "note.user_safe": "Marked safe by you.",
        "note.empty": "Empty file. Not classified as clean.",
        "note.unsupported": "Unsupported file type - not classified as clean.",
        "note.no_model": "No ML model available yet; hash not in database (this does not mean the file is safe).",
        "note.ml": "P(malicious)={p}. Probabilistic result, not proof.",
        "note.demo": "DEMO model - not reliable.",
        "note.fail": "Could not scan: {err}",
    },
    "uz": {
        "_name": "O'zbekcha",
        "nav.Dashboard": "Bosh sahifa",
        "nav.Scan": "Tekshirish",
        "nav.Results": "Natijalar",
        "nav.Quarantine": "Karantin",
        "nav.History": "Tarix",
        "nav.Model": "Model",
        "nav.Settings": "Sozlamalar",
        "nav.About": "Dastur haqida",
        "sub.Dashboard": "Himoya holati va so'nggi faoliyat",
        "sub.Scan": "Fayl yoki papkalarni statik tahlil qiling",
        "sub.Results": "Aniqlanganlarni ko'ring, belgilang yoki karantinga oling",
        "sub.Quarantine": "Izolyatsiya qilingan fayllar, istalgan vaqtda tiklanadi",
        "sub.History": "Har bir tekshiruv mahalliy bazada saqlanadi",
        "sub.Model": "Modellar yig'ilgan ma'lumotlarda o'zi o'rganadi",
        "sub.Settings": "Til va mahalliy ma'lumotlar bazasi",
        "sub.About": "Loyiha haqida",
        "verdict.Benign": "Zararsiz",
        "verdict.Suspicious": "Shubhali",
        "verdict.Unknown": "Noma'lum",
        "verdict.Failed": "Xatolik",
        "dash.scanned": "Tekshirilgan fayllar",
        "dash.suspicious": "Shubhali",
        "dash.clean": "Toza (aniqlanmadi)",
        "dash.labeled": "Belgilangan namunalar",
        "dash.breakdown": "Tekshiruvlar taqsimoti",
        "dash.latest": "So'nggi faoliyat",
        "dash.total": "jami",
        "dash.none": "Hali tekshiruv yo'q",
        "model.none": "Model yo'q",
        "model.training": "O'qitilmoqda…",
        "model.demo": "DEMO model - sintetik ma'lumotlar, haqiqiy himoya yo'q",
        "model.starter": "Boshlang'ich model",
        "model.collected": "O'zi o'rgangan: {algo} (F1 {f1})",
        "col.time": "Vaqt",
        "col.verdict": "Xulosa",
        "col.file": "Fayl",
        "col.source": "Manba",
        "col.confidence": "Ishonch",
        "col.size": "Hajm",
        "col.quarantined": "Karantinga olingan",
        "col.original": "Asl joylashuv",
        "col.sha": "SHA-256",
        "col.hash_match": "Hash mosligi",
        "col.algorithm": "Algoritm",
        "col.cvf1": "CV F1",
        "col.selected": "Tanlangan",
        "col.rows": "Namunalar",
        "col.mode": "Rejim",
        "col.f1": "Test F1",
        "src.hash": "HASH MOSLIGI",
        "src.ml": "ML",
        "src.quar": "KARANTINDA",
        "src.user": "FOYDALANUVCHI",
        "scan.hero": "Tahdidlarni tekshirish",
        "scan.files_btn": "Fayllarni tekshirish…",
        "scan.folder_btn": "Papkani tekshirish…",
        "scan.stop": "To'xtatish",
        "scan.idle": "Kutilmoqda",
        "scan.stopping": "To'xtatilmoqda…",
        "scan.collecting": "Fayllar yig'ilmoqda…",
        "scan.progress": "Tekshirilmoqda {i}/{total}: {path}",
        "scan.done": "Yakunlandi. {n} ta fayl qayta ishlandi.",
        "scan.stopped": "To'xtatildi. {n} ta fayl qayta ishlandi.",
        "scan.pick_files": "Tekshiriladigan fayllarni tanlang",
        "scan.pick_folder": "Tekshiriladigan papkani tanlang",
        "scan.note": "Fayllar statik tahlil qilinadi va hech qachon ishga tushirilmaydi, o'zgartirilmaydi yoki o'chirilmaydi. “Toza” - aniqlanmadi degani, xavfsizlik kafolati emas.",
        "stat.scanned": "Tekshirildi",
        "stat.clean": "Toza",
        "stat.suspicious": "Shubhali",
        "stat.unknown": "Noma'lum",
        "stat.failed": "Xatolik",
        "results.quarantine_btn": "Karantinga olish",
        "results.mark_bad": "Zararli deb belgilash",
        "results.mark_safe": "Xavfsiz deb belgilash",
        "results.select_first": "Avval bir yoki bir nechta natijani tanlang.",
        "results.confirm_q": "{n} ta faylni karantinga ko'chirasizmi?\nKeyinroq Karantin sahifasidan tiklash mumkin.",
        "results.q_failed": "Ba'zi fayllarni karantinga olib bo'lmadi:",
        "results.confirm_bad": "{n} ta faylni ZARARLI deb belgilaysizmi?\nHashlari tahdidlar bazasiga qo'shiladi va o'qitish belgilariga aylanadi.",
        "results.confirm_safe": "{n} ta faylni XAVFSIZ deb belgilaysizmi?\nBu modellar uchun o'qitish belgisiga aylanadi.",
        "results.labeled": "Saqlandi. {n} ta fayl belgilandi.",
        "results.no_data": "{n} ta fayl o'tkazib yuborildi: xususiyatlar ajratilmagan.",
        "d.verdict": "Xulosa",
        "d.confidence": "ishonch",
        "d.conf_na": "mavjud emas",
        "d.hash": "Hash mosligi",
        "d.hash_yes": "HA - {name}",
        "d.hash_no": "yo'q (xavfsiz degani emas)",
        "d.path": "Yo'l",
        "d.size": "Hajm",
        "d.ext": "Kengaytma",
        "d.type": "Turi",
        "d.entropy": "Entropiya",
        "d.sha": "SHA-256",
        "d.scanned": "Tekshirilgan",
        "d.notes": "Izohlar",
        "q.restore_btn": "Tanlanganlarni tiklash",
        "q.note": "Fayllar hech qachon avtomatik o'chirilmaydi.",
        "q.confirm_restore": "{n} ta faylni asl joyiga tiklaysizmi?",
        "q.restore_fail": "Tiklash amalga oshmadi: {err}",
        "h.clear_btn": "Tarixni tozalash…",
        "h.confirm": "Barcha tekshiruvlar tarixi butunlay o'chirilsinmi?\nYig'ilgan o'qitish namunalari saqlanadi.",
        "yes": "ha",
        "no": "yo'q",
        "mdl.data": "O'qitish ma'lumotlari",
        "mdl.clean": "Toza deb belgilangan",
        "mdl.malicious": "Zararli deb belgilangan",
        "mdl.unlabeled": "Belgilanmagan",
        "mdl.need": "O'z ma'lumotlaringizda o'rganish uchun har bir sinfdan kamida {n} ta namuna kerak.",
        "mdl.ready": "Tayyor - modellar yig'ilgan ma'lumotlarda o'zi o'rganadi.",
        "mdl.active": "Faol model",
        "mdl.mode_demo": "DEMO (sintetik)",
        "mdl.mode_collected": "O'zi o'rgangan",
        "mdl.candidates": "Algoritmlar musobaqasi (3 qatlamli CV)",
        "mdl.runs": "O'qitish tarixi",
        "mdl.retrain": "Hozir qayta o'rgatish",
        "mdl.learn_clean": "Papkani TOZA deb o'rganish…",
        "mdl.learn_bad": "Papkani ZARARLI deb o'rganish…",
        "mdl.auto": "Har {n} ta yangi belgilangan namunadan keyin modellar o'zi qayta o'rganadi. To'rtta algoritm raqobatlashadi; CV bo'yicha eng yaxshisi saqlanadi va ajratilgan test qismida bir marta baholanadi.",
        "mdl.training": "Modellar o'rgatilmoqda…",
        "mdl.trained": "O'qitish yakunlandi: {algo}, test F1 {f1}",
        "mdl.learn_confirm_clean": "Keyingi papkadagi har bir faylni TOZA deb hisoblaysizmi?\nFaqat to'liq ishonchli papkani tanlang. Noto'g'ri belgilar modelni yomonlashtiradi.",
        "mdl.learn_confirm_bad": "Keyingi papkadagi har bir faylni ZARARLI deb hisoblaysizmi?\nFaqat haqiqiy namunalardan foydalaning va ularni ajratilgan muhitda ushlang. Fayllar faqat o'qiladi, ishga tushirilmaydi.",
        "mdl.learning": "{path} papkasidan o'rganilmoqda: {n} ta fayl",
        "mdl.learned": "{n} ta fayl {label} deb o'rganildi.",
        "mdl.busy": "O'qitish yoki o'rganish vazifasi allaqachon bajarilmoqda.",
        "mdl.label_clean": "TOZA",
        "mdl.label_bad": "ZARARLI",
        "dlg.learn_clean": "TOZA deb o'rganiladigan papka",
        "dlg.learn_bad": "ZARARLI deb o'rganiladigan papka",
        "err.not_enough": "O'qitish uchun belgilangan ma'lumot yetarli emas.",
        "set.language": "Til",
        "set.threats": "Bazadagi ma'lum tahdidlar: {n}",
        "set.import_btn": "Hash ro'yxatini import qilish (JSON)…",
        "set.imported": "{n} ta hash tahdidlar bazasiga import qilindi.",
        "set.db": "Ma'lumotlar bazasi: {path}",
        "set.threat_card": "Tahdidlar bazasi",
        "set.data_card": "Yig'ilgan ma'lumotlar",
        "set.reset_btn": "O'qitish ma'lumotlarini tozalash…",
        "set.reset_confirm": "Barcha yig'ilgan namunalar va ularning belgilari o'chirilsinmi?\nTekshiruvlar tarixi va karantin saqlanadi.",
        "set.reset_done": "O'qitish ma'lumotlari tozalandi.",
        "set.busy_scan": "Tilni o'zgartirishdan oldin tekshiruvni to'xtating.",
        "dlg.json_title": "Hash ro'yxati (JSON)",
        "msg.error": "Xato: {err}",
        "metrics.demo": "DEMO model SINTETIK ma'lumotlarda o'rgatilgan - bu raqamlar haqiqiy aniqlash sifati haqida hech narsa demaydi.",
        "metrics.collected": "Model sizning yig'ilgan namunalaringizda o'zi o'rgangan. Ko'rsatkichlar faqat ajratilgan test qismida hisoblangan; amalda natija farq qilishi mumkin.",
        "metrics.body": "Algoritm: {algo}   O'rgatilgan: {trained}\nNamunalar: {rows}   O'qitish/Test: {train}/{test}\nAniqlik {acc}  Precision {prec}  Recall {rec}  F1 {f1}\n\nXatolar matritsasi (qatorlar - haqiqiy, ustunlar - bashorat)\n              Zararsiz  Zararli\n  Zararsiz    {tn:>8}  {fp:>7}\n  Zararli     {fn:>8}  {tp:>7}",
        "about.version": "Versiya",
        "about.desc": "Statik fayl tahlili va o'zi o'rganadigan ML asosidagi yengil zararli dasturlarni aniqlash vositasi, mahalliy SQLite bazasi bilan.",
        "about.founder": "Asoschi",
        "about.founded_by": "{names} tomonidan asos solingan",
        "about.disclaimer": "Bashoratlar ehtimoliy bo'lib, faylning zararli yoki xavfsizligini isbotlamaydi.",
        "note.pe": "PE: {sections} ta bo'lim, {dlls} ta DLL, {funcs} ta import, eng yuqori bo'lim entropiyasi {ent}",
        "note.too_large": "O'tkazib yuborildi: fayl juda katta. Toza deb belgilanmadi.",
        "note.hash_match": "Ma'lum tahdidlar hash bazasida aniq moslik topildi.",
        "note.user_safe": "Siz tomoningizdan xavfsiz deb belgilangan.",
        "note.empty": "Bo'sh fayl. Toza deb belgilanmadi.",
        "note.unsupported": "Qo'llab-quvvatlanmaydigan fayl turi - toza deb belgilanmadi.",
        "note.no_model": "ML model hali tayyor emas; hash bazada yo'q (bu fayl xavfsiz degani emas).",
        "note.ml": "P(zararli)={p}. Ehtimoliy natija, isbot emas.",
        "note.demo": "DEMO model - ishonchsiz.",
        "note.fail": "Tekshirib bo'lmadi: {err}",
    },
}

LANGS: dict[str, dict[str, str]] = {}
CURRENT_LANG = "en"


def write_default_languages() -> None:
    LANG_DIR.mkdir(parents=True, exist_ok=True)
    for code, strings in DEFAULT_LANGS.items():
        path = LANG_DIR / f"{code}.json"
        if not path.exists():
            path.write_text(
                json.dumps(strings, indent=2, ensure_ascii=False), encoding="utf-8"
            )


def load_languages() -> None:
    LANGS.clear()
    for path in sorted(LANG_DIR.glob("*.json")):
        data = read_json(path, None)
        if isinstance(data, dict):
            LANGS[path.stem] = {str(k): str(v) for k, v in data.items()}
    if "en" not in LANGS:
        LANGS["en"] = dict(DEFAULT_LANGS["en"])


def lang_name(code: str) -> str:
    return LANGS.get(code, {}).get("_name", code)


def set_language(code: str) -> None:
    global CURRENT_LANG
    CURRENT_LANG = code if code in LANGS else "en"


def tr(key: str, **kw: Any) -> str:
    text = (
        LANGS.get(CURRENT_LANG, {}).get(key)
        or DEFAULT_LANGS.get(CURRENT_LANG, {}).get(key)
        or DEFAULT_LANGS["en"].get(key)
        or key
    )
    try:
        return text.format(**kw) if kw else text
    except (KeyError, IndexError, ValueError):
        return text


# ============================================================================
# SQLite data store
# ============================================================================
class Database:
    SCHEMA = """
    CREATE TABLE IF NOT EXISTS samples(
        sha256 TEXT PRIMARY KEY, path TEXT, size INTEGER, ext TEXT, file_type TEXT, entropy REAL,
        features TEXT NOT NULL, label INTEGER, label_source TEXT, label_prio INTEGER NOT NULL DEFAULT 0,
        first_seen TEXT, last_seen TEXT, times_seen INTEGER NOT NULL DEFAULT 1);
    CREATE INDEX IF NOT EXISTS idx_samples_label ON samples(label);
    CREATE TABLE IF NOT EXISTS scans(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, sha256 TEXT, path TEXT, size INTEGER,
        verdict TEXT, confidence REAL, hash_match INTEGER, threat_name TEXT, model_mode TEXT,
        scan_ms INTEGER, note TEXT);
    CREATE TABLE IF NOT EXISTS known_threats(
        sha256 TEXT PRIMARY KEY, name TEXT, source TEXT, added_at TEXT);
    CREATE TABLE IF NOT EXISTS quarantine(
        id TEXT PRIMARY KEY, original_path TEXT, sha256 TEXT, size INTEGER, quarantined_at TEXT);
    CREATE TABLE IF NOT EXISTS model_runs(
        id INTEGER PRIMARY KEY AUTOINCREMENT, trained_at TEXT, mode TEXT, algorithm TEXT,
        rows INTEGER, f1 REAL, metrics TEXT);
    CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
    """

    def __init__(self, path: Path = DB_PATH) -> None:
        self.path = path
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.pending = 0
        with self.lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.executescript(self.SCHEMA)
            self.conn.commit()
        self.migrate_legacy()

    def _x(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        return self.conn.execute(sql, args)

    def commit(self) -> None:
        with self.lock:
            self.conn.commit()
            self.pending = 0

    def _tick(self) -> None:
        self.pending += 1
        if self.pending >= 50:
            self.conn.commit()
            self.pending = 0

    def close(self) -> None:
        with self.lock:
            try:
                self.conn.commit()
                self.conn.close()
            except sqlite3.Error:
                pass

    def get_setting(self, key: str, default: str = "") -> str:
        with self.lock:
            row = self._x("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self.lock:
            self._x(
                "INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )
            self.conn.commit()

    def _upsert_sample(
        self, r: dict, label: Optional[int], source: Optional[str], prio: int
    ) -> None:
        if (
            r.get("hash_match") and source != "user"
        ):  # a known threat is always malicious
            label, source, prio = 1, "hash_db", PRIO_HASH
        ts = now_iso()
        row = self._x(
            "SELECT label_prio FROM samples WHERE sha256=?", (r["sha256"],)
        ).fetchone()
        if row is None:
            self._x(
                """INSERT INTO samples(sha256,path,size,ext,file_type,entropy,features,label,label_source,
                       label_prio,first_seen,last_seen) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    r["sha256"],
                    r["path"],
                    r["size"],
                    r["ext"],
                    r["file_type"],
                    r["entropy"],
                    json.dumps(r["vector"]),
                    label,
                    source,
                    prio if label is not None else 0,
                    ts,
                    ts,
                ),
            )
        else:
            self._x(
                "UPDATE samples SET path=?, last_seen=?, times_seen=times_seen+1 WHERE sha256=?",
                (r["path"], ts, r["sha256"]),
            )
            if label is not None and prio >= row["label_prio"]:
                self._x(
                    "UPDATE samples SET label=?, label_source=?, label_prio=? WHERE sha256=?",
                    (label, source, prio, r["sha256"]),
                )

    def record_sample(
        self, r: dict, label: Optional[int], source: str, prio: int
    ) -> bool:
        if not r.get("vector") or not r.get("sha256"):
            return False
        with self.lock:
            self._upsert_sample(r, label, source, prio)
            self._tick()
        return True

    def record_scan(self, r: dict) -> None:
        with self.lock:
            if r.get("vector") and r.get("trainable") and r.get("sha256"):
                self._upsert_sample(r, None, None, 0)
            self._x(
                """INSERT INTO scans(ts,sha256,path,size,verdict,confidence,hash_match,threat_name,
                       model_mode,scan_ms,note) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    r["timestamp"],
                    r["sha256"],
                    r["path"],
                    r["size"],
                    r["verdict"],
                    r["confidence"],
                    int(r["hash_match"]),
                    r["threat_name"],
                    r["model_mode"],
                    r["scan_ms"],
                    r["note"],
                ),
            )
            self._tick()

    def sample_label(self, sha: str) -> Optional[tuple[int, str]]:
        with self.lock:
            row = self._x(
                "SELECT label,label_source FROM samples WHERE sha256=? AND label IS NOT NULL",
                (sha,),
            ).fetchone()
        return (row["label"], row["label_source"]) if row else None

    def label_counts(self) -> tuple[int, int, int]:
        with self.lock:
            rows = self._x(
                "SELECT label, COUNT(*) c FROM samples GROUP BY label"
            ).fetchall()
        d = {r["label"]: r["c"] for r in rows}
        return d.get(0, 0), d.get(1, 0), d.get(None, 0)

    def training_data(self) -> tuple[np.ndarray, np.ndarray]:
        with self.lock:
            rows = self._x(
                "SELECT features,label FROM samples WHERE label IS NOT NULL"
            ).fetchall()
        X, y = [], []
        for r in rows:
            try:
                v = json.loads(r["features"])
            except ValueError:
                continue
            if isinstance(v, list) and len(v) == len(FEATURE_NAMES):
                X.append(v)
                y.append(int(r["label"]))
        return np.array(X, dtype=float).reshape(-1, len(FEATURE_NAMES)), np.array(
            y, dtype=int
        )

    def clear_samples(self) -> None:
        with self.lock:
            self._x("DELETE FROM samples")
            self.conn.commit()

    def verdict_counts(self) -> dict[str, int]:
        with self.lock:
            rows = self._x(
                "SELECT verdict, COUNT(*) c FROM scans GROUP BY verdict"
            ).fetchall()
        return {r["verdict"]: r["c"] for r in rows}

    def recent_scans(self, limit: int = 500) -> list[sqlite3.Row]:
        with self.lock:
            return self._x(
                "SELECT * FROM scans ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()

    def clear_history(self) -> None:
        with self.lock:
            self._x("DELETE FROM scans")
            self.conn.commit()

    def known_map(self) -> dict[str, str]:
        with self.lock:
            rows = self._x("SELECT sha256,name FROM known_threats").fetchall()
        return {r["sha256"]: r["name"] or "" for r in rows}

    def add_known(self, sha: str, name: str, source: str) -> None:
        with self.lock:
            self._x(
                "INSERT OR IGNORE INTO known_threats(sha256,name,source,added_at) VALUES(?,?,?,?)",
                (sha.lower(), name, source, now_iso()),
            )
            self.conn.commit()

    def remove_user_known(self, sha: str) -> None:
        with self.lock:
            self._x(
                "DELETE FROM known_threats WHERE sha256=? AND source='user'",
                (sha.lower(),),
            )
            self.conn.commit()

    def import_known_json(self, path: str) -> int:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        items = data.get("hashes", data) if isinstance(data, dict) else data
        pairs: list[tuple[str, str]] = []
        if isinstance(items, dict):
            for k, v in items.items():
                if not k.startswith("_"):
                    pairs.append(
                        (k, v.get("name", "") if isinstance(v, dict) else str(v))
                    )
        elif isinstance(items, list):
            pairs = [(str(h), "") for h in items]
        n = 0
        with self.lock:
            for sha, name in pairs:
                sha = sha.strip().lower()
                if len(sha) == 64 and all(c in "0123456789abcdef" for c in sha):
                    n += self._x(
                        "INSERT OR IGNORE INTO known_threats(sha256,name,source,added_at) VALUES(?,?,?,?)",
                        (sha, name, "import", now_iso()),
                    ).rowcount
            self.conn.commit()
        return n

    def known_count(self) -> int:
        with self.lock:
            return self._x("SELECT COUNT(*) c FROM known_threats").fetchone()["c"]

    def quarantine_items(self) -> list[sqlite3.Row]:
        with self.lock:
            return self._x(
                "SELECT * FROM quarantine ORDER BY quarantined_at DESC"
            ).fetchall()

    def quarantine_add(self, qid: str, path: str, sha: str, size: int) -> None:
        with self.lock:
            self._x(
                "INSERT INTO quarantine(id,original_path,sha256,size,quarantined_at) VALUES(?,?,?,?,?)",
                (qid, path, sha, size, now_iso()),
            )
            self.conn.commit()

    def quarantine_get(self, qid: str) -> Optional[sqlite3.Row]:
        with self.lock:
            return self._x("SELECT * FROM quarantine WHERE id=?", (qid,)).fetchone()

    def quarantine_remove(self, qid: str) -> None:
        with self.lock:
            self._x("DELETE FROM quarantine WHERE id=?", (qid,))
            self.conn.commit()

    def add_run(self, meta: dict) -> None:
        with self.lock:
            self._x(
                "INSERT INTO model_runs(trained_at,mode,algorithm,rows,f1,metrics) VALUES(?,?,?,?,?,?)",
                (
                    meta["trained_at"],
                    meta["mode"],
                    meta["algorithm"],
                    meta["rows"],
                    meta["metrics"]["f1"],
                    json.dumps(meta),
                ),
            )
            self.conn.commit()

    def last_run(self, mode: str) -> Optional[sqlite3.Row]:
        with self.lock:
            return self._x(
                "SELECT * FROM model_runs WHERE mode=? ORDER BY id DESC LIMIT 1",
                (mode,),
            ).fetchone()

    def runs(self, limit: int = 8) -> list[sqlite3.Row]:
        with self.lock:
            return self._x(
                "SELECT * FROM model_runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()

    def migrate_legacy(self) -> None:
        if self.get_setting("legacy_migrated"):
            return
        try:
            old = read_json(DATA_DIR / "known_hashes.json", {})
            hashes = old.get("hashes", {}) if isinstance(old, dict) else {}
            for sha, v in (hashes.items() if isinstance(hashes, dict) else []):
                self.add_known(
                    sha, v.get("name", "") if isinstance(v, dict) else str(v), "import"
                )
            for it in read_json(QUARANTINE_DIR / "metadata.json", []):
                if (
                    QUARANTINE_DIR / f"{it['id']}.quar"
                ).exists() and not self.quarantine_get(it["id"]):
                    self.quarantine_add(
                        it["id"], it["original_path"], it["sha256"], it.get("size", 0)
                    )
            with self.lock:
                for x in read_json(LOGS_DIR / "scan_history.json", []):
                    self._x(
                        """INSERT INTO scans(ts,sha256,path,size,verdict,confidence,hash_match,threat_name,
                               model_mode,scan_ms,note) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            x.get("timestamp"),
                            x.get("sha256"),
                            x.get("path"),
                            x.get("size"),
                            x.get("verdict"),
                            x.get("confidence"),
                            int(bool(x.get("hash_match"))),
                            x.get("threat_name", ""),
                            x.get("model_mode", ""),
                            0,
                            "",
                        ),
                    )
                self.conn.commit()
            lang = read_json(DATA_DIR / "settings.json", {}).get("language")
            if lang:
                self.set_setting("language", str(lang))
        except (KeyError, TypeError, sqlite3.Error):
            pass
        self.set_setting("legacy_migrated", "1")


# ============================================================================
# Static feature extraction (never executes the file)
# ============================================================================
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(HASH_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    p = counts[counts > 0] / len(data)
    return float(-(p * np.log2(p)).sum())


def printable_ratio(data: bytes) -> float:
    if not data:
        return 0.0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    good = counts[32:127].sum() + counts[9] + counts[10] + counts[13]
    return float(good / len(data))


def identify_type(head: bytes) -> str:
    magics = [
        (b"MZ", "Windows PE/DOS executable"),
        (b"\x7fELF", "ELF executable"),
        (b"PK\x03\x04", "ZIP-based archive/document"),
        (b"%PDF", "PDF document"),
        (b"Rar!", "RAR archive"),
        (b"7z\xbc\xaf", "7-Zip archive"),
        (b"\xd0\xcf\x11\xe0", "OLE2 document"),
        (b"#!", "Script (shebang)"),
        (b"\xcf\xfa\xed\xfe", "Mach-O executable"),
        (b"\xca\xfe\xba\xbe", "Java class / Mach-O fat"),
    ]
    for magic, name in magics:
        if head.startswith(magic):
            return name
    return "Unknown / text / data"


def parse_pe(data: bytes) -> Optional[dict]:
    """Minimal, safe PE header parser using only struct. Returns None if not a valid PE."""
    try:
        if len(data) < 0x40 or data[:2] != b"MZ":
            return None
        pe = struct.unpack_from("<I", data, 0x3C)[0]
        if pe + 24 > len(data) or data[pe : pe + 4] != b"PE\0\0":
            return None
        _machine, nsec, _ts, _sym, _nsym, optsize, _chars = struct.unpack_from(
            "<HHIIIHH", data, pe + 4
        )
        opt = pe + 24
        if opt + 2 > len(data):
            return None
        magic = struct.unpack_from("<H", data, opt)[0]
        if magic not in (0x10B, 0x20B):
            return None
        is64 = magic == 0x20B
        if opt + 20 > len(data):
            return None
        entry_rva = struct.unpack_from("<I", data, opt + 16)[0]
        dd = opt + (112 if is64 else 96)
        imp_rva = (
            struct.unpack_from("<I", data, dd + 8)[0] if dd + 12 <= len(data) else 0
        )

        sections: list[dict] = []
        sec_table = opt + optsize
        for i in range(min(nsec, 96)):
            o = sec_table + 40 * i
            if o + 40 > len(data):
                break
            name, vsize, vaddr, rsize, rptr = struct.unpack_from("<8sIIII", data, o)
            raw = data[rptr : rptr + rsize] if rsize and rptr < len(data) else b""
            sections.append(
                {
                    "name": name.rstrip(b"\0").decode("ascii", "replace"),
                    "vaddr": vaddr,
                    "vsize": vsize,
                    "rptr": rptr,
                    "rsize": rsize,
                    "entropy": shannon_entropy(raw),
                }
            )

        def rva_to_off(rva: int) -> Optional[int]:
            for s in sections:
                if s["vaddr"] <= rva < s["vaddr"] + max(s["vsize"], s["rsize"]):
                    return s["rptr"] + rva - s["vaddr"]
            return None

        ndll = nfunc = 0
        off = rva_to_off(imp_rva) if imp_rva else None
        if off is not None and off < len(data):
            step = 8 if is64 else 4
            fmt = "<Q" if is64 else "<I"
            for i in range(512):
                d = off + 20 * i
                if d + 20 > len(data):
                    break
                oft, _t, _f, nm, ft = struct.unpack_from("<IIIII", data, d)
                if not (oft or nm or ft):
                    break
                ndll += 1
                t = rva_to_off(oft or ft)
                if t is None or t >= len(data):
                    continue
                for j in range(4096):
                    p = t + step * j
                    if p + step > len(data) or struct.unpack_from(fmt, data, p)[0] == 0:
                        break
                    nfunc += 1

        ep_idx = -1
        for i, s in enumerate(sections):
            if s["vaddr"] <= entry_rva < s["vaddr"] + max(s["vsize"], s["rsize"]):
                ep_idx = i
        ents = [s["entropy"] for s in sections] or [0.0]
        return {
            "n_sections": len(sections),
            "max_sec_entropy": max(ents),
            "mean_sec_entropy": float(np.mean(ents)),
            "n_dlls": ndll,
            "n_funcs": nfunc,
            "entry_in_last": int(ep_idx >= 0 and ep_idx == len(sections) - 1),
        }
    except (struct.error, IndexError, ValueError):
        return None


def build_vector(
    size: int, ext: str, entropy: float, printable: float, pe: Optional[dict]
) -> list[float]:
    return [
        float(np.log10(size + 1)),
        entropy,
        printable,
        1.0 if pe else 0.0,
        pe["n_sections"] if pe else 0,
        pe["max_sec_entropy"] if pe else 0.0,
        pe["mean_sec_entropy"] if pe else 0.0,
        pe["n_dlls"] if pe else 0,
        pe["n_funcs"] if pe else 0,
        pe["entry_in_last"] if pe else 0,
        1.0 if ext in EXEC_EXT else 0.0,
        1.0 if ext in SCRIPT_EXT else 0.0,
        1.0 if ext in ARCHIVE_EXT else 0.0,
    ]


def extract_features(path: str, size: int) -> dict:
    ext = Path(path).suffix.lower()
    with open(path, "rb") as f:
        data = f.read(SAMPLE_BYTES)
    pe = parse_pe(data)
    ent, pr = shannon_entropy(data), printable_ratio(data)
    return {
        "ext": ext,
        "entropy": ent,
        "file_type": identify_type(data[:16]),
        "pe": pe,
        "empty": len(data) == 0,
        "vector": build_vector(size, ext, ent, pr, pe),
    }


# ============================================================================
# Machine learning: self-training with model competition
# ============================================================================
def make_classifier(algo: str, final: bool = False):
    # `final` is kept for API compatibility; SVM is always fit with probability=False
    # (Platt scaling needs >=5 samples per class and crashes on tiny classes).
    # predict_malicious falls back to decision_function + sigmoid for SVC.
    if algo == "random_forest":
        return RandomForestClassifier(
            n_estimators=120,
            max_depth=14,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    if algo == "logistic_regression":
        return LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        )
    if algo == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=10, class_weight="balanced", random_state=RANDOM_STATE
        )
    if algo == "svm":
        return SVC(
            probability=False, class_weight="balanced", random_state=RANDOM_STATE
        )
    raise ValueError(f"Unknown algorithm: {algo}")


def make_demo_dataset(
    n: int = 2000, seed: int = RANDOM_STATE
) -> tuple[np.ndarray, np.ndarray]:
    """SYNTHETIC data for the demonstration model only. Not real malware statistics."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n):
        mal = rng.random() < 0.4
        is_pe = rng.random() < (0.85 if mal else 0.45)
        script = (not is_pe) and rng.random() < (0.5 if mal else 0.15)
        archive = (not is_pe and not script) and rng.random() < 0.2
        size_log = float(np.clip(rng.normal(5.2 if mal else 5.8, 0.9), 2, 9))
        ent = float(np.clip(rng.normal(7.0 if mal else 5.3, 0.8 if mal else 1.3), 0, 8))
        pr = float(
            np.clip(
                rng.normal(0.25 if (mal and is_pe) else (0.35 if is_pe else 0.85), 0.2),
                0,
                1,
            )
        )
        if is_pe:
            nsec = int(np.clip(rng.normal(3 if mal else 5, 1.2), 1, 12))
            maxe = float(np.clip(rng.normal(7.2 if mal else 6.3, 0.6), 0, 8))
            meane = float(np.clip(maxe - rng.uniform(0.3, 1.8), 0, 8))
            dlls = int(np.clip(rng.normal(3 if mal else 12, 4), 0, 60))
            funcs = int(np.clip(rng.normal(25 if mal else 180, 80), 0, 1500))
            ep_last = int(rng.random() < (0.4 if mal else 0.05))
        else:
            nsec = dlls = funcs = ep_last = 0
            maxe = meane = 0.0
        X.append(
            [
                size_log,
                ent,
                pr,
                int(is_pe),
                nsec,
                maxe,
                meane,
                dlls,
                funcs,
                ep_last,
                int(is_pe and rng.random() < 0.8),
                int(script),
                int(archive),
            ]
        )
        y.append(int(mal) if rng.random() > 0.06 else int(not mal))  # ~6% label noise
    return np.array(X, dtype=float), np.array(y, dtype=int)


def train_best(X: np.ndarray, y: np.ndarray, mode: str) -> dict:
    """All algorithms compete via cross-validation on the TRAIN split; the winner is refit on the
    train split and evaluated once on the untouched TEST split. Saves the winner with joblib.
    """
    y = np.asarray(y, dtype=int)
    counts = np.bincount(y, minlength=2)
    if len(counts) != 2 or counts.min() < MIN_PER_CLASS:
        raise ValueError(tr("err.not_enough"))
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(
        n_splits=max(2, min(3, int(np.bincount(ytr).min()))),
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    candidates = []
    for algo in ALGO_ORDER:
        pipe = Pipeline(
            [("scaler", StandardScaler()), ("clf", make_classifier(algo, final=False))]
        )
        score = float(np.mean(cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="f1")))
        candidates.append({"algorithm": algo, "cv_f1": score})
    best = max(candidates, key=lambda c: c["cv_f1"])
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", make_classifier(best["algorithm"], final=True)),
        ]
    )
    pipe.fit(Xtr, ytr)  # the test split is never used for fitting
    pred = pipe.predict(Xte)
    metrics = {
        "accuracy": float(accuracy_score(yte, pred)),
        "precision": float(precision_score(yte, pred, zero_division=0)),
        "recall": float(recall_score(yte, pred, zero_division=0)),
        "f1": float(f1_score(yte, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(yte, pred, labels=[0, 1]).tolist(),
        "train_rows": int(len(ytr)),
        "test_rows": int(len(yte)),
    }
    meta = {
        "mode": mode,
        "algorithm": best["algorithm"],
        "trained_at": now_iso(),
        "rows": int(len(y)),
        "metrics": metrics,
        "candidates": candidates,
        "features": FEATURE_NAMES,
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    # Do not clobber an existing collected model with a synthetic demo model.
    if mode == "demo":
        try:
            if MODEL_PATH.exists():
                existing = joblib.load(MODEL_PATH)
                if existing.get("meta", {}).get("mode") == "collected":
                    return meta  # keep the real model on disk; caller will notice
        except Exception:
            pass
    joblib.dump({"pipeline": pipe, "meta": meta}, MODEL_PATH)
    return meta


def run_training(db: Database, mode: str) -> dict:
    X, y = make_demo_dataset() if mode == "demo" else db.training_data()
    meta = train_best(X, y, mode)
    db.add_run(meta)
    return meta


def format_metrics(meta: dict) -> str:
    m = meta["metrics"]
    cm = m["confusion_matrix"]
    head = tr("metrics.demo") if meta["mode"] == "demo" else tr("metrics.collected")
    body = tr(
        "metrics.body",
        algo=ALGO_LABELS.get(meta["algorithm"], meta["algorithm"]),
        trained=meta["trained_at"].replace("T", " "),
        rows=meta.get("rows", "?"),
        train=m["train_rows"],
        test=m["test_rows"],
        acc=f"{m['accuracy']:.3f}",
        prec=f"{m['precision']:.3f}",
        rec=f"{m['recall']:.3f}",
        f1=f"{m['f1']:.3f}",
        tn=cm[0][0],
        fp=cm[0][1],
        fn=cm[1][0],
        tp=cm[1][1],
    )
    return head + "\n\n" + body


# ============================================================================
# Detection engine
# ============================================================================
class DetectionEngine:
    def __init__(self, db: Database) -> None:
        self.db = db
        self.pipeline = None
        self.meta: Optional[dict] = None
        self.known: dict[str, str] = {}
        self.load_model()
        self.reload_known()

    def load_model(self) -> bool:
        self.pipeline, self.meta = None, None
        if not MODEL_PATH.exists():
            return False
        try:
            blob = joblib.load(MODEL_PATH)
            if blob["meta"].get("features") != FEATURE_NAMES:
                return False
            self.pipeline, self.meta = blob["pipeline"], blob["meta"]
            return True
        except Exception:
            return False

    def reload_known(self) -> None:
        self.known = self.db.known_map()

    @staticmethod
    def _predict_with(pipeline, vector: list[float]) -> float:
        """Return P(malicious) for one feature vector. Handles estimators without
        predict_proba (SVC with probability=False) via decision_function + sigmoid."""
        X = np.array([vector], dtype=float)
        clf = pipeline.named_steps["clf"]
        if hasattr(clf, "predict_proba"):
            proba = pipeline.predict_proba(X)[0]
            return float(proba[list(clf.classes_).index(1)])
        # binary SVC: decision_function -> sigmoid (not calibrated, but monotone)
        d = float(pipeline.decision_function(X)[0])
        return float(1.0 / (1.0 + np.exp(-d)))

    def predict_malicious(self, vector: list[float]) -> float:
        pipeline = self.pipeline
        if pipeline is None:
            return 0.5
        return self._predict_with(pipeline, vector)

    def analyze(self, path: str, predict: bool = True) -> dict:
        t0 = time.perf_counter()
        r: dict = {
            "path": path,
            "size": 0,
            "ext": Path(path).suffix.lower(),
            "sha256": "",
            "file_type": "",
            "entropy": 0.0,
            "verdict": "Unknown",
            "confidence": None,
            "hash_match": False,
            "threat_name": "",
            "note": "",
            "model_mode": (self.meta or {}).get("mode", "none"),
            "timestamp": now_iso(),
            "scan_ms": 0,
            "quarantined": False,
            "vector": None,
            "trainable": False,
        }
        try:
            st = os.stat(path)
            if not stat.S_ISREG(st.st_mode):
                raise OSError("Not a regular file")
            r["size"] = st.st_size
            if st.st_size > MAX_FILE_SIZE:
                r["note"] = tr("note.too_large")
                return r
            r["sha256"] = sha256_file(path)
            feats = extract_features(path, st.st_size)
            r["file_type"], r["entropy"] = feats["file_type"], round(
                feats["entropy"], 3
            )
            r["vector"] = feats["vector"]
            if feats["pe"]:
                p = feats["pe"]
                r["note"] = tr(
                    "note.pe",
                    sections=p["n_sections"],
                    dlls=p["n_dlls"],
                    funcs=p["n_funcs"],
                    ent=f"{p['max_sec_entropy']:.2f}",
                )
            recognised = (
                r["ext"] in SUPPORTED_EXT
                or feats["pe"] is not None
                or r["file_type"] != "Unknown / text / data"
            )
            r["trainable"] = bool(recognised and not feats["empty"])

            if r["sha256"] in self.known:
                r.update(
                    verdict="Suspicious",
                    hash_match=True,
                    confidence=1.0,
                    threat_name=self.known[r["sha256"]],
                )
                r["note"] = tr("note.hash_match") + " " + r["note"]
                return r
            label = self.db.sample_label(r["sha256"])
            if label and label[0] == 0 and label[1] == "user":
                r.update(verdict="Benign", confidence=None, note=tr("note.user_safe"))
                return r
            if not predict:
                return r
            if feats["empty"]:
                r["note"] = tr("note.empty")
            elif not recognised:
                r["note"] = tr("note.unsupported") + " " + r["note"]
            else:
                pipeline = self.pipeline  # capture once: survives a concurrent reload
                if pipeline is None:
                    r["note"] = tr("note.no_model") + " " + r["note"]
                else:
                    p_mal = self._predict_with(pipeline, feats["vector"])
                    if p_mal >= SUSPICIOUS_THRESHOLD:
                        r.update(verdict="Suspicious", confidence=p_mal)
                    elif p_mal <= BENIGN_THRESHOLD:
                        r.update(verdict="Benign", confidence=1 - p_mal)
                    else:
                        r.update(verdict="Unknown", confidence=max(p_mal, 1 - p_mal))
                    r["note"] = tr("note.ml", p=f"{p_mal:.2f}") + " " + r["note"]
            return r
        except (PermissionError, OSError) as e:
            r.update(verdict="Failed", note=tr("note.fail", err=e))
            return r
        finally:
            r["scan_ms"] = int((time.perf_counter() - t0) * 1000)


# ============================================================================
# Quarantine
# ============================================================================
class Quarantine:
    def __init__(self, db: Database) -> None:
        self.db = db

    def items(self) -> list[sqlite3.Row]:
        return self.db.quarantine_items()

    def add(self, path: str, sha256: str) -> tuple[bool, str]:
        try:
            QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
            qid = uuid.uuid4().hex
            dest = QUARANTINE_DIR / f"{qid}.quar"
            shutil.move(path, dest)
            self.db.quarantine_add(qid, path, sha256, dest.stat().st_size)
            return True, "Quarantined"
        except (OSError, shutil.Error, sqlite3.Error) as e:
            return False, str(e)

    def restore(self, qid: str) -> tuple[bool, str]:
        item = self.db.quarantine_get(qid)
        if not item:
            return False, "Record not found"
        src, dest = QUARANTINE_DIR / f"{qid}.quar", Path(item["original_path"])
        try:
            if dest.exists():
                return False, f"A file already exists at {dest}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(src, dest)
            self.db.quarantine_remove(qid)
            return True, str(dest)
        except (OSError, shutil.Error) as e:
            return False, str(e)


# ============================================================================
# Modern UI widgets
# ============================================================================
def card(parent: tk.Widget, **kw: Any) -> tk.Frame:
    return tk.Frame(
        parent,
        bg=T["panel"],
        highlightbackground=T["border"],
        highlightthickness=1,
        **kw,
    )


def label(
    parent: tk.Widget,
    text: str = "",
    size: int = 10,
    bold: bool = False,
    fg: Optional[str] = None,
    bg: Optional[str] = None,
    **kw: Any,
) -> tk.Label:
    return tk.Label(
        parent,
        text=text,
        bg=bg or T["panel"],
        fg=fg or T["text"],
        font=(FONT, size, "bold" if bold else "normal"),
        **kw,
    )


class Btn(tk.Label):
    """Flat button with hover state. kind: primary | ghost | danger."""

    KINDS = {
        "primary": (T["accent"], T["accent_hi"], "#ffffff"),
        "ghost": (T["elev"], T["border"], T["text"]),
        "danger": (T["danger_bg"], T["danger"], "#ffffff"),
    }

    def __init__(
        self,
        parent: tk.Widget,
        text: str,
        command: Optional[Callable[[], None]] = None,
        kind: str = "ghost",
        **kw: Any,
    ) -> None:
        bg, hover, fg = self.KINDS[kind]
        super().__init__(
            parent,
            text=text,
            bg=bg,
            fg=fg,
            font=(FONT, 10, "bold"),
            padx=16,
            pady=9,
            cursor="hand2",
            **kw,
        )
        self._colors = (bg, hover, fg)
        self._cmd = command
        self._enabled = True
        self.bind("<Enter>", self._enter)
        self.bind("<Leave>", self._leave)
        self.bind("<Button-1>", self._click)

    def _enter(self, _e: Any) -> None:
        if self._enabled:
            tk.Label.configure(self, bg=self._colors[1])

    def _leave(self, _e: Any) -> None:
        if self._enabled:
            tk.Label.configure(self, bg=self._colors[0])

    def _click(self, _e: Any) -> None:
        if self._enabled and self._cmd:
            self._cmd()

    def configure(self, cnf: Any = None, **kw: Any) -> Any:  # type: ignore[override]
        if "state" in kw:
            self._enabled = kw.pop("state") != "disabled"
            if self._enabled:
                tk.Label.configure(
                    self, bg=self._colors[0], fg=self._colors[2], cursor="hand2"
                )
            else:
                tk.Label.configure(self, bg=T["panel"], fg=T["muted"], cursor="arrow")
        if "command" in kw:
            self._cmd = kw.pop("command")
        if kw or cnf:
            tk.Label.configure(self, cnf, **kw)

    config = configure


class NavItem(tk.Frame):
    def __init__(
        self, parent: tk.Widget, icon: str, text: str, command: Callable[[], None]
    ) -> None:
        super().__init__(parent, bg=T["panel"], cursor="hand2")
        self.active = False
        self.bar = tk.Frame(self, width=3, bg=T["panel"])
        self.bar.pack(side="left", fill="y")
        self.ic = tk.Label(
            self, text=icon, bg=T["panel"], fg=T["muted"], font=(FONT, 13), width=2
        )
        self.ic.pack(side="left", padx=(16, 6), pady=11)
        self.tx = tk.Label(
            self, text=text, bg=T["panel"], fg=T["muted"], font=(FONT, 11), anchor="w"
        )
        self.tx.pack(side="left", fill="x", expand=True)
        for w in (self, self.ic, self.tx):
            w.bind("<Button-1>", lambda _e: command())
            w.bind("<Enter>", lambda _e: self._paint(True))
            w.bind("<Leave>", lambda _e: self._paint(False))

    def _paint(self, hover: bool = False) -> None:
        bg = T["elev"] if (self.active or hover) else T["panel"]
        for w in (self, self.ic, self.tx):
            w.configure(bg=bg)
        self.bar.configure(bg=T["accent"] if self.active else bg)
        self.ic.configure(fg=T["accent"] if self.active else T["muted"])
        self.tx.configure(
            fg=T["text"] if self.active else T["muted"],
            font=(FONT, 11, "bold" if self.active else "normal"),
        )

    def set_active(self, on: bool) -> None:
        self.active = on
        self._paint(False)


class Donut(tk.Canvas):
    def __init__(self, parent: tk.Widget, size: int = 170) -> None:
        super().__init__(
            parent, width=size, height=size, bg=T["panel"], highlightthickness=0
        )
        self.size = size

    def draw(self, parts: list[tuple[int, str]], center: str, sub: str) -> None:
        self.delete("all")
        s, pad, w = self.size, 14, 16
        box = (pad, pad, s - pad, s - pad)
        total = sum(v for v, _ in parts)
        if total <= 0:
            self.create_arc(
                *box, start=0, extent=359.9, style="arc", outline=T["border"], width=w
            )
        else:
            start = 90.0
            for v, color in parts:
                if v <= 0:
                    continue
                ext = max(-359.9, -360.0 * v / total)
                self.create_arc(
                    *box, start=start, extent=ext, style="arc", outline=color, width=w
                )
                start += ext
        self.create_text(
            s / 2, s / 2 - 8, text=center, fill=T["text"], font=(FONT, 24, "bold")
        )
        self.create_text(s / 2, s / 2 + 18, text=sub, fill=T["muted"], font=(FONT, 9))


def stat_tile(parent: tk.Widget, caption: str, color: str) -> tuple[tk.Frame, tk.Label]:
    f = card(parent)
    tk.Frame(f, bg=color, height=3).pack(fill="x")
    inner = tk.Frame(f, bg=T["panel"], padx=18, pady=12)
    inner.pack(fill="both", expand=True)
    v = label(inner, "0", 26, True)
    v.pack(anchor="w")
    label(inner, caption, 10, fg=T["muted"]).pack(anchor="w")
    return f, v


# ============================================================================
# Application
# ============================================================================
class App(tk.Tk):
    PAGES = (
        "Dashboard",
        "Scan",
        "Results",
        "Quarantine",
        "History",
        "Model",
        "Settings",
        "About",
    )
    PILL_BG = {
        T["ok"]: T["ok_bg"],
        T["warn"]: T["warn_bg"],
        T["danger"]: T["bad_bg"],
        T["accent"]: "#16264a",
    }

    def __init__(self) -> None:
        super().__init__()
        ensure_dirs()
        load_languages()
        self.db = Database()
        set_language(self.db.get_setting("language", "en"))
        self.title(f"{APP_NAME} {APP_VERSION}")
        self.geometry("1180x760")
        self.minsize(980, 660)
        self.configure(bg=T["bg"])
        self.protocol("WM_DELETE_WINDOW", self._close)

        self.ui_q: "queue.Queue[Callable[[], None]]" = queue.Queue()
        self.stop_event = threading.Event()
        self.scanning = False
        self.task_running = False
        self.results: list[dict] = []
        self.counts = {
            "total": 0,
            "Benign": 0,
            "Suspicious": 0,
            "Unknown": 0,
            "Failed": 0,
        }
        self.quarantine = Quarantine(self.db)
        self.engine = DetectionEngine(self.db)
        self.current_page = "Dashboard"
        self.task_text = ""
        self._closing = False
        self._scan_gen = 0
        self._demo_attempted = False

        self._style()
        self._build_ui()
        self.after(100, self._pump)
        self.after(400, self.maybe_autotrain)

    def _close(self) -> None:
        self._closing = True
        self.stop_event.set()
        try:
            self.db.close()
        except Exception:
            pass
        try:
            self.destroy()
        except tk.TclError:
            pass

    # ---- infrastructure ----------------------------------------------------
    def ui(self, fn: Callable[[], None]) -> None:
        self.ui_q.put(fn)

    def _pump(self) -> None:
        if self._closing:
            return
        try:
            while True:
                self.ui_q.get_nowait()()
        except queue.Empty:
            pass
        except tk.TclError:
            return
        try:
            self.after(100, self._pump)
        except tk.TclError:
            pass

    def _style(self) -> None:
        self.option_add("*TCombobox*Listbox.background", T["elev"])
        self.option_add("*TCombobox*Listbox.foreground", T["text"])
        self.option_add("*TCombobox*Listbox.selectBackground", T["accent"])
        self.option_add("*TCombobox*Listbox.font", (FONT, 10))
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(
            ".",
            background=T["bg"],
            foreground=T["text"],
            fieldbackground=T["panel"],
            font=(FONT, 10),
        )
        s.layout("Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
        s.configure(
            "Treeview",
            background=T["panel"],
            fieldbackground=T["panel"],
            foreground=T["text"],
            rowheight=32,
            borderwidth=0,
            relief="flat",
        )
        s.configure(
            "Treeview.Heading",
            background=T["panel"],
            foreground=T["muted"],
            relief="flat",
            borderwidth=0,
            font=(FONT, 9, "bold"),
            padding=(8, 8),
        )
        s.map(
            "Treeview",
            background=[("selected", "#243a66")],
            foreground=[("selected", T["text"])],
        )
        s.map("Treeview.Heading", background=[("active", T["panel"])])
        s.configure(
            "Vertical.TScrollbar",
            background=T["elev"],
            troughcolor=T["panel"],
            bordercolor=T["panel"],
            arrowcolor=T["muted"],
            lightcolor=T["elev"],
            darkcolor=T["elev"],
            gripcount=0,
        )
        s.configure(
            "Modern.Horizontal.TProgressbar",
            troughcolor=T["elev"],
            background=T["accent"],
            thickness=6,
            borderwidth=0,
            bordercolor=T["elev"],
            lightcolor=T["accent"],
            darkcolor=T["accent"],
        )
        s.configure(
            "Ok.Horizontal.TProgressbar",
            troughcolor=T["elev"],
            background=T["ok"],
            thickness=6,
            borderwidth=0,
            bordercolor=T["elev"],
            lightcolor=T["ok"],
            darkcolor=T["ok"],
        )
        s.configure(
            "Bad.Horizontal.TProgressbar",
            troughcolor=T["elev"],
            background=T["danger"],
            thickness=6,
            borderwidth=0,
            bordercolor=T["elev"],
            lightcolor=T["danger"],
            darkcolor=T["danger"],
        )
        s.configure(
            "TCombobox",
            fieldbackground=T["elev"],
            background=T["elev"],
            foreground=T["text"],
            arrowcolor=T["muted"],
            bordercolor=T["border"],
            lightcolor=T["elev"],
            darkcolor=T["elev"],
            padding=6,
        )
        s.map(
            "TCombobox",
            fieldbackground=[("readonly", T["elev"])],
            foreground=[("readonly", T["text"])],
            selectbackground=[("readonly", T["elev"])],
            selectforeground=[("readonly", T["text"])],
        )

    def _build_ui(self) -> None:
        if self._closing:
            return
        for w in self.winfo_children():
            w.destroy()
        self._layout()
        for i in range(len(self.results)):
            self._insert_row(i)
        self._update_counts()
        self._set_scanning(self.scanning)
        self.show_page(self.current_page)

    def _layout(self) -> None:
        side = tk.Frame(
            self,
            bg=T["panel"],
            width=236,
            highlightbackground=T["border"],
            highlightthickness=1,
        )
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        brand = tk.Frame(side, bg=T["panel"])
        brand.pack(fill="x", padx=18, pady=(24, 22))
        tk.Label(brand, text="◆", bg=T["panel"], fg=T["accent"], font=(FONT, 20)).pack(
            side="left"
        )
        col = tk.Frame(brand, bg=T["panel"])
        col.pack(side="left", padx=10)
        label(col, APP_NAME, 14, True).pack(anchor="w")
        label(col, f"v{APP_VERSION}", 9, fg=T["muted"]).pack(anchor="w")
        self.nav: dict[str, NavItem] = {}
        for name in self.PAGES:
            n = NavItem(
                side, ICONS[name], tr(f"nav.{name}"), lambda nm=name: self.show_page(nm)
            )
            n.pack(fill="x")
            self.nav[name] = n

        main = tk.Frame(self, bg=T["bg"])
        main.pack(side="left", fill="both", expand=True)
        head = tk.Frame(main, bg=T["bg"], padx=30, pady=22)
        head.pack(fill="x")
        left = tk.Frame(head, bg=T["bg"])
        left.pack(side="left")
        self.page_title = label(left, "", 22, True, bg=T["bg"])
        self.page_title.pack(anchor="w")
        self.page_sub = label(left, "", 10, fg=T["muted"], bg=T["bg"])
        self.page_sub.pack(anchor="w")
        self.pill = tk.Label(head, text="", font=(FONT, 9, "bold"), padx=14, pady=6)
        self.pill.pack(side="right")

        self.content = tk.Frame(main, bg=T["bg"])
        self.content.pack(fill="both", expand=True, padx=30, pady=(0, 24))
        self.content.grid_rowconfigure(0, weight=1)
        self.content.grid_columnconfigure(0, weight=1)
        self.pages: dict[str, tk.Frame] = {}
        builders = {
            "Dashboard": self._build_dashboard,
            "Scan": self._build_scan,
            "Results": self._build_results,
            "Quarantine": self._build_quarantine,
            "History": self._build_history,
            "Model": self._build_model,
            "Settings": self._build_settings,
            "About": self._build_about,
        }
        for name in self.PAGES:
            f = tk.Frame(self.content, bg=T["bg"])
            f.grid(row=0, column=0, sticky="nsew")
            self.pages[name] = f
            builders[name](f)

    def show_page(self, name: str) -> None:
        self.current_page = name
        for n, item in self.nav.items():
            item.set_active(n == name)
        self.page_title.configure(text=tr(f"nav.{name}"))
        self.page_sub.configure(text=tr(f"sub.{name}"))
        self.pages[name].tkraise()
        self.refresh_pill()
        {
            "Dashboard": self.refresh_dashboard,
            "Quarantine": self.refresh_quarantine,
            "History": self.refresh_history,
            "Model": self.refresh_model,
            "Settings": self.refresh_settings,
        }.get(name, lambda: None)()

    def refresh_pill(self) -> None:
        txt, col = self.model_status()
        self.pill.configure(
            text="●  " + txt, fg=col, bg=self.PILL_BG.get(col, T["elev"])
        )

    def model_status(self) -> tuple[str, str]:
        if self.task_running:
            return tr("model.training"), T["warn"]
        meta = self.engine.meta
        if not meta:
            return tr("model.none"), T["danger"]
        if meta["mode"] == "demo":
            return tr("model.starter"), T["accent"]
        return (
            tr(
                "model.collected",
                algo=ALGO_LABELS.get(meta["algorithm"], meta["algorithm"]),
                f1=f"{meta['metrics']['f1']:.2f}",
            ),
            T["ok"],
        )

    def _tree(
        self, parent: tk.Widget, cols: list[tuple[str, int]], height: int = 12
    ) -> ttk.Treeview:
        wrap = tk.Frame(parent, bg=T["panel"])
        wrap.pack(fill="both", expand=True)
        ids = [str(i) for i in range(len(cols))]
        tree = ttk.Treeview(wrap, columns=ids, show="headings", height=height)
        for cid, (title, w) in zip(ids, cols):
            tree.heading(cid, text=title.upper(), anchor="w")
            tree.column(cid, width=w, anchor="w", stretch=True)
        ys = ttk.Scrollbar(wrap, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=ys.set)
        tree.pack(side="left", fill="both", expand=True)
        ys.pack(side="right", fill="y")
        for tag, col in (
            ("Suspicious", T["danger"]),
            ("Benign", T["ok"]),
            ("Unknown", T["warn"]),
            ("Failed", T["muted"]),
            ("sel", T["ok"]),
        ):
            tree.tag_configure(tag, foreground=col)
        return tree

    # ---- dashboard ---------------------------------------------------------
    def _build_dashboard(self, p: tk.Frame) -> None:
        row = tk.Frame(p, bg=T["bg"])
        row.pack(fill="x")
        self.cards: dict[str, tk.Label] = {}
        for i, (key, cap, color) in enumerate(
            (
                ("total", tr("dash.scanned"), T["accent"]),
                ("sus", tr("dash.suspicious"), T["danger"]),
                ("clean", tr("dash.clean"), T["ok"]),
                ("labeled", tr("dash.labeled"), T["violet"]),
            )
        ):
            f, v = stat_tile(row, cap, color)
            f.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 14, 0))
            row.grid_columnconfigure(i, weight=1, uniform="tiles")
            self.cards[key] = v
        mid = tk.Frame(p, bg=T["bg"])
        mid.pack(fill="both", expand=True, pady=(16, 0))
        mid.grid_columnconfigure(1, weight=1)
        mid.grid_rowconfigure(0, weight=1)
        left = card(mid)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 14))
        label(left, tr("dash.breakdown"), 11, True).pack(
            anchor="w", padx=20, pady=(16, 0)
        )
        self.donut = Donut(left, 180)
        self.donut.pack(padx=20, pady=12)
        self.legend = tk.Frame(left, bg=T["panel"])
        self.legend.pack(fill="x", padx=20, pady=(0, 18))
        right = card(mid)
        right.grid(row=0, column=1, sticky="nsew")
        label(right, tr("dash.latest"), 11, True).pack(
            anchor="w", padx=20, pady=(16, 6)
        )
        holder = tk.Frame(right, bg=T["panel"])
        holder.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.dash_tree = self._tree(
            holder,
            [(tr("col.time"), 175), (tr("col.verdict"), 100), (tr("col.file"), 420)],
            8,
        )

    def refresh_dashboard(self) -> None:
        c = self.db.verdict_counts()
        total = sum(c.values())
        n0, n1, _ = self.db.label_counts()
        self.cards["total"].configure(text=str(total))
        self.cards["sus"].configure(text=str(c.get("Suspicious", 0)))
        self.cards["clean"].configure(text=str(c.get("Benign", 0)))
        self.cards["labeled"].configure(text=str(n0 + n1))
        parts = [
            (c.get("Benign", 0), T["ok"], "verdict.Benign"),
            (c.get("Suspicious", 0), T["danger"], "verdict.Suspicious"),
            (c.get("Unknown", 0), T["warn"], "verdict.Unknown"),
            (c.get("Failed", 0), T["muted"], "verdict.Failed"),
        ]
        self.donut.draw([(v, col) for v, col, _ in parts], str(total), tr("dash.total"))
        for w in self.legend.winfo_children():
            w.destroy()
        for v, col, key in parts:
            r = tk.Frame(self.legend, bg=T["panel"])
            r.pack(fill="x", pady=2)
            tk.Label(r, text="●", fg=col, bg=T["panel"], font=(FONT, 10)).pack(
                side="left"
            )
            label(r, tr(key), 10, fg=T["muted"]).pack(side="left", padx=6)
            label(r, str(v), 10, True).pack(side="right")
        self.dash_tree.delete(*self.dash_tree.get_children())
        for x in self.db.recent_scans(14):
            self.dash_tree.insert(
                "",
                "end",
                tags=(x["verdict"],),
                values=(
                    (x["ts"] or "").replace("T", " "),
                    tr("verdict." + x["verdict"]),
                    x["path"],
                ),
            )

    # ---- scan --------------------------------------------------------------
    def _build_scan(self, p: tk.Frame) -> None:
        hero = card(p)
        hero.pack(fill="x")
        inner = tk.Frame(hero, bg=T["panel"], padx=26, pady=22)
        inner.pack(fill="x")
        label(inner, tr("scan.hero"), 16, True).pack(anchor="w")
        label(
            inner, tr("scan.note"), 10, fg=T["muted"], wraplength=820, justify="left"
        ).pack(anchor="w", pady=(6, 16))
        bar = tk.Frame(inner, bg=T["panel"])
        bar.pack(fill="x")
        self.btn_files = Btn(bar, tr("scan.files_btn"), self.scan_files, "primary")
        self.btn_folder = Btn(bar, tr("scan.folder_btn"), self.scan_folder, "primary")
        self.btn_stop = Btn(bar, tr("scan.stop"), self.stop_scan, "ghost")
        for b in (self.btn_files, self.btn_folder, self.btn_stop):
            b.pack(side="left", padx=(0, 10))
        self.progress = ttk.Progressbar(
            inner, mode="determinate", style="Modern.Horizontal.TProgressbar"
        )
        self.progress.pack(fill="x", pady=(20, 8))
        self.scan_status = label(inner, tr("scan.idle"), 10, fg=T["muted"], anchor="w")
        self.scan_status.pack(fill="x")
        stats = tk.Frame(p, bg=T["bg"])
        stats.pack(fill="x", pady=16)
        self.stat_lbls: dict[str, tk.Label] = {}
        for i, (k, cap, col) in enumerate(
            (
                ("total", tr("stat.scanned"), T["accent"]),
                ("Benign", tr("stat.clean"), T["ok"]),
                ("Suspicious", tr("stat.suspicious"), T["danger"]),
                ("Unknown", tr("stat.unknown"), T["warn"]),
                ("Failed", tr("stat.failed"), T["muted"]),
            )
        ):
            f, v = stat_tile(stats, cap, col)
            f.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 12, 0))
            stats.grid_columnconfigure(i, weight=1, uniform="st")
            self.stat_lbls[k] = v

    def _set_scanning(self, on: bool) -> None:
        self.scanning = on
        st = "disabled" if on else "normal"
        self.btn_files.configure(state=st)
        self.btn_folder.configure(state=st)
        self.btn_stop.configure(state="normal" if on else "disabled")

    def scan_files(self) -> None:
        paths = filedialog.askopenfilenames(title=tr("scan.pick_files"))
        if paths:
            self._start_scan(list(paths), None)

    def scan_folder(self) -> None:
        folder = filedialog.askdirectory(title=tr("scan.pick_folder"))
        if folder:
            self._start_scan([], folder)

    def stop_scan(self) -> None:
        self.stop_event.set()
        self.scan_status.configure(text=tr("scan.stopping"))

    def _start_scan(self, paths: list[str], folder: Optional[str]) -> None:
        if self.scanning or self._closing:
            return
        self._scan_gen += 1
        gen = self._scan_gen
        self.stop_event.clear()
        self.results.clear()
        self.res_tree.delete(*self.res_tree.get_children())
        self.counts = {k: 0 for k in self.counts}
        self._update_counts()
        self.progress.configure(mode="indeterminate", value=0)
        self.progress.start(12)
        self.scan_status.configure(text=tr("scan.collecting"))
        self._set_scanning(True)
        threading.Thread(
            target=self._worker, args=(paths, folder, gen), daemon=True
        ).start()

    def _worker(self, paths: list[str], folder: Optional[str], gen: int) -> None:
        if folder:
            for root, _d, files in os.walk(folder):  # does not follow symlinked dirs
                if self.stop_event.is_set() or gen != self._scan_gen:
                    break
                for name in files:
                    # include supported extensions AND extensionless files (renamed PE)
                    suffix = Path(name).suffix.lower()
                    if suffix in SUPPORTED_EXT or suffix == "":
                        paths.append(os.path.join(root, name))
        total = len(paths)
        self.ui(
            lambda: (
                self.progress.stop(),
                self.progress.configure(
                    mode="determinate", maximum=max(total, 1), value=0
                ),
            )
        )
        for i, path in enumerate(paths, 1):
            if self.stop_event.is_set() or gen != self._scan_gen:
                break
            r = self.engine.analyze(path)
            try:
                self.db.record_scan(r)  # history + feature collection for self-training
            except sqlite3.Error:
                pass
            self.ui(lambda r=r, i=i: self._on_result(gen, r, i, total))
        self.ui(lambda: self._on_done(gen))

    def _on_result(self, gen: int, r: dict, i: int, total: int) -> None:
        if gen != self._scan_gen or self._closing:
            return
        self.results.append(r)
        self.counts["total"] += 1
        self.counts[r["verdict"]] = self.counts.get(r["verdict"], 0) + 1
        self.progress.configure(value=i)
        self.scan_status.configure(
            text=tr("scan.progress", i=i, total=total, path=r["path"])
        )
        self._update_counts()
        self._insert_row(len(self.results) - 1)

    def _insert_row(self, i: int) -> None:
        r = self.results[i]
        conf = f"{r['confidence'] * 100:.0f}%" if r["confidence"] is not None else "-"
        src = (
            tr("src.quar")
            if r["quarantined"]
            else tr("src.hash") if r["hash_match"] else tr("src.ml")
        )
        self.res_tree.insert(
            "",
            "end",
            iid=str(i),
            tags=(r["verdict"],),
            values=(
                tr("verdict." + r["verdict"]),
                src,
                conf,
                r["path"],
                human_size(r["size"]),
                f"{r['scan_ms']} ms",
            ),
        )

    def _update_counts(self) -> None:
        for k, lbl in self.stat_lbls.items():
            lbl.configure(text=str(self.counts.get(k, 0)))

    def _on_done(self, gen: int) -> None:
        if gen != self._scan_gen or self._closing:
            return
        self.db.commit()
        self._set_scanning(False)
        stopped = self.stop_event.is_set()
        self.scan_status.configure(
            text=tr("scan.stopped" if stopped else "scan.done", n=self.counts["total"])
        )
        self.maybe_autotrain()
        if self.counts["Suspicious"] and not stopped:
            self.show_page("Results")

    # ---- results -----------------------------------------------------------
    def _build_results(self, p: tk.Frame) -> None:
        bar = tk.Frame(p, bg=T["bg"])
        bar.pack(fill="x", pady=(0, 12))
        Btn(bar, tr("results.quarantine_btn"), self.quarantine_selected, "danger").pack(
            side="left", padx=(0, 10)
        )
        Btn(bar, tr("results.mark_bad"), lambda: self.mark_selected(1), "ghost").pack(
            side="left", padx=(0, 10)
        )
        Btn(bar, tr("results.mark_safe"), lambda: self.mark_selected(0), "ghost").pack(
            side="left"
        )
        top = card(p)
        top.pack(fill="both", expand=True)
        holder = tk.Frame(top, bg=T["panel"])
        holder.pack(fill="both", expand=True, padx=10, pady=10)
        self.res_tree = self._tree(
            holder,
            [
                (tr("col.verdict"), 90),
                (tr("col.source"), 110),
                (tr("col.confidence"), 115),
                (tr("col.file"), 420),
                (tr("col.size"), 80),
                (tr("col.time"), 70),
            ],
            8,
        )
        self.res_tree.bind("<<TreeviewSelect>>", self._on_select)
        det = card(p)
        det.pack(fill="x", pady=(14, 0))
        self.detail = tk.Text(
            det,
            height=8,
            bg=T["panel"],
            fg=T["text"],
            relief="flat",
            wrap="word",
            font=(MONO, 10),
            padx=16,
            pady=12,
            state="disabled",
            highlightthickness=0,
            insertbackground=T["text"],
        )
        self.detail.pack(fill="x")

    def _selected(self) -> list[tuple[str, dict]]:
        return [(iid, self.results[int(iid)]) for iid in self.res_tree.selection()]

    def _on_select(self, _e: Any = None) -> None:
        sel = self._selected()
        if not sel:
            return
        r = sel[0][1]
        conf = (
            f"{r['confidence'] * 100:.1f}%"
            if r["confidence"] is not None
            else tr("d.conf_na")
        )

        def lbl(key: str) -> str:
            return (tr(key) + ":").ljust(16)

        hash_txt = (
            tr("d.hash_yes", name=r["threat_name"])
            if r["hash_match"]
            else tr("d.hash_no")
        )
        lines = [
            lbl("d.verdict")
            + f"{tr('verdict.' + r['verdict'])}  ({tr('d.confidence')} {conf})",
            lbl("d.hash") + hash_txt,
            lbl("d.path") + r["path"],
            lbl("d.size")
            + f"{human_size(r['size'])}   {tr('d.ext')}: {r['ext'] or '-'}",
            lbl("d.type") + f"{r['file_type']}   {tr('d.entropy')}: {r['entropy']}",
            lbl("d.sha") + r["sha256"],
            lbl("d.scanned") + f"{r['timestamp']} ({r['scan_ms']} ms)",
            lbl("d.notes") + r["note"],
        ]
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("end", "\n".join(lines))
        self.detail.configure(state="disabled")

    def quarantine_selected(self) -> None:
        sel = self._selected()
        if not sel:
            messagebox.showinfo(APP_NAME, tr("results.select_first"))
            return
        if not messagebox.askyesno(APP_NAME, tr("results.confirm_q", n=len(sel))):
            return
        failed = []
        for iid, r in sel:
            if r["quarantined"]:
                continue
            ok, msg = self.quarantine.add(r["path"], r["sha256"])
            if ok:
                r["quarantined"] = True
                vals = list(self.res_tree.item(iid, "values"))
                vals[1] = tr("src.quar")
                self.res_tree.item(iid, values=vals)
            else:
                failed.append(f"{r['path']}: {msg}")
        if failed:
            messagebox.showerror(
                APP_NAME, tr("results.q_failed") + "\n\n" + "\n".join(failed)
            )

    def mark_selected(self, label_value: int) -> None:
        """User decision -> training label (strongest source). Malicious also joins the threat database."""
        sel = self._selected()
        if not sel:
            messagebox.showinfo(APP_NAME, tr("results.select_first"))
            return
        if not messagebox.askyesno(
            APP_NAME,
            tr(
                "results.confirm_bad" if label_value else "results.confirm_safe",
                n=len(sel),
            ),
        ):
            return
        done = skipped = 0
        for iid, r in sel:
            if not self.db.record_sample(r, label_value, "user", PRIO_USER):
                skipped += 1
                continue
            done += 1
            if label_value == 1:
                self.db.add_known(r["sha256"], "User-flagged", "user")
            else:
                self.db.remove_user_known(r["sha256"])
        self.db.commit()
        self.engine.reload_known()
        msg = tr("results.labeled", n=done)
        if skipped:
            msg += "\n" + tr("results.no_data", n=skipped)
        messagebox.showinfo(APP_NAME, msg)
        self.maybe_autotrain()

    # ---- quarantine --------------------------------------------------------
    def _build_quarantine(self, p: tk.Frame) -> None:
        bar = tk.Frame(p, bg=T["bg"])
        bar.pack(fill="x", pady=(0, 12))
        Btn(bar, tr("q.restore_btn"), self.restore_selected, "ghost").pack(side="left")
        label(bar, tr("q.note"), 10, fg=T["muted"], bg=T["bg"]).pack(
            side="left", padx=14
        )
        c = card(p)
        c.pack(fill="both", expand=True)
        holder = tk.Frame(c, bg=T["panel"])
        holder.pack(fill="both", expand=True, padx=10, pady=10)
        self.q_tree = self._tree(
            holder,
            [
                (tr("col.quarantined"), 175),
                (tr("col.original"), 400),
                (tr("col.sha"), 260),
                (tr("col.size"), 80),
            ],
            14,
        )

    def refresh_quarantine(self) -> None:
        self.q_tree.delete(*self.q_tree.get_children())
        for it in self.quarantine.items():
            self.q_tree.insert(
                "",
                "end",
                iid=it["id"],
                values=(
                    it["quarantined_at"].replace("T", " "),
                    it["original_path"],
                    it["sha256"],
                    human_size(it["size"] or 0),
                ),
            )

    def restore_selected(self) -> None:
        sel = self.q_tree.selection()
        if not sel:
            return
        if not messagebox.askyesno(APP_NAME, tr("q.confirm_restore", n=len(sel))):
            return
        for qid in sel:
            ok, msg = self.quarantine.restore(qid)
            if not ok:
                messagebox.showerror(APP_NAME, tr("q.restore_fail", err=msg))
        self.refresh_quarantine()

    # ---- history -----------------------------------------------------------
    def _build_history(self, p: tk.Frame) -> None:
        bar = tk.Frame(p, bg=T["bg"])
        bar.pack(fill="x", pady=(0, 12))
        Btn(bar, tr("h.clear_btn"), self.clear_history, "danger").pack(side="left")
        c = card(p)
        c.pack(fill="both", expand=True)
        holder = tk.Frame(c, bg=T["panel"])
        holder.pack(fill="both", expand=True, padx=10, pady=10)
        self.h_tree = self._tree(
            holder,
            [
                (tr("col.time"), 175),
                (tr("col.verdict"), 100),
                (tr("col.hash_match"), 115),
                (tr("col.confidence"), 115),
                (tr("col.file"), 430),
            ],
            15,
        )

    def refresh_history(self) -> None:
        self.h_tree.delete(*self.h_tree.get_children())
        for x in self.db.recent_scans(1000):
            conf = (
                f"{x['confidence'] * 100:.0f}%" if x["confidence"] is not None else "-"
            )
            self.h_tree.insert(
                "",
                "end",
                tags=(x["verdict"],),
                values=(
                    (x["ts"] or "").replace("T", " "),
                    tr("verdict." + x["verdict"]),
                    tr("yes") if x["hash_match"] else tr("no"),
                    conf,
                    x["path"],
                ),
            )

    def clear_history(self) -> None:
        if messagebox.askyesno(APP_NAME, tr("h.confirm")):
            self.db.clear_history()
            self.refresh_history()

    # ---- model & self-training --------------------------------------------
    def _build_model(self, p: tk.Frame) -> None:
        top = tk.Frame(p, bg=T["bg"])
        top.pack(fill="x")
        top.grid_columnconfigure(0, weight=1, uniform="m")
        top.grid_columnconfigure(1, weight=1, uniform="m")
        dc = card(top)
        dc.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        di = tk.Frame(dc, bg=T["panel"], padx=20, pady=16)
        di.pack(fill="both", expand=True)
        label(di, tr("mdl.data"), 11, True).pack(anchor="w")
        self.bars: dict[str, tuple[tk.Label, ttk.Progressbar]] = {}
        for key, cap, style in (
            ("clean", tr("mdl.clean"), "Ok.Horizontal.TProgressbar"),
            ("bad", tr("mdl.malicious"), "Bad.Horizontal.TProgressbar"),
        ):
            row = tk.Frame(di, bg=T["panel"])
            row.pack(fill="x", pady=(10, 0))
            label(row, cap, 10, fg=T["muted"]).pack(side="left")
            cnt = label(row, "0", 10, True)
            cnt.pack(side="right")
            pb = ttk.Progressbar(di, style=style, maximum=100)
            pb.pack(fill="x", pady=(4, 0))
            self.bars[key] = (cnt, pb)
        self.unl_lbl = label(di, "", 10, fg=T["muted"])
        self.unl_lbl.pack(anchor="w", pady=(10, 0))
        self.ready_lbl = label(di, "", 10, fg=T["warn"], wraplength=400, justify="left")
        self.ready_lbl.pack(anchor="w", pady=(4, 0))
        ac = card(top)
        ac.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        ai = tk.Frame(ac, bg=T["panel"], padx=20, pady=16)
        ai.pack(fill="both", expand=True)
        label(ai, tr("mdl.active"), 11, True).pack(anchor="w")
        self.act_name = label(ai, "-", 18, True)
        self.act_name.pack(anchor="w", pady=(10, 0))
        self.act_mode = label(ai, "", 10, fg=T["muted"])
        self.act_mode.pack(anchor="w")
        self.act_f1 = label(ai, "", 10, fg=T["muted"])
        self.act_f1.pack(anchor="w", pady=(6, 0))
        act = tk.Frame(p, bg=T["bg"])
        act.pack(fill="x", pady=(14, 6))
        self.task_btns = [
            Btn(act, tr("mdl.retrain"), self.retrain_now, "primary"),
            Btn(act, tr("mdl.learn_clean"), lambda: self.learn_folder(0), "ghost"),
            Btn(act, tr("mdl.learn_bad"), lambda: self.learn_folder(1), "ghost"),
        ]
        for b in self.task_btns:
            b.pack(side="left", padx=(0, 10))
        self.mdl_status = label(p, self.task_text, 10, fg=T["muted"], bg=T["bg"])
        self.mdl_status.pack(anchor="w", pady=(0, 8))
        self._set_task_buttons(not self.task_running)
        low = tk.Frame(p, bg=T["bg"])
        low.pack(fill="both", expand=True)
        low.grid_columnconfigure(0, weight=1, uniform="l")
        low.grid_columnconfigure(1, weight=1, uniform="l")
        low.grid_rowconfigure(0, weight=1)
        lc = card(low)
        lc.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        label(lc, tr("mdl.candidates"), 10, True).pack(
            anchor="w", padx=16, pady=(12, 2)
        )
        h1 = tk.Frame(lc, bg=T["panel"])
        h1.pack(fill="x", padx=6)
        self.cand_tree = self._tree(
            h1,
            [
                (tr("col.algorithm"), 170),
                (tr("col.cvf1"), 70),
                (tr("col.selected"), 70),
            ],
            4,
        )
        label(lc, tr("mdl.runs"), 10, True).pack(anchor="w", padx=16, pady=(8, 2))
        h2 = tk.Frame(lc, bg=T["panel"])
        h2.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        self.runs_tree = self._tree(
            h2,
            [
                (tr("col.time"), 100),
                (tr("col.mode"), 125),
                (tr("col.algorithm"), 125),
                (tr("col.f1"), 80),
            ],
            4,
        )
        rc = card(low)
        rc.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        self.metrics_box = tk.Text(
            rc,
            bg=T["panel"],
            fg=T["text"],
            relief="flat",
            font=(MONO, 10),
            padx=16,
            pady=12,
            wrap="word",
            state="disabled",
            highlightthickness=0,
        )
        self.metrics_box.pack(fill="both", expand=True)
        label(
            p,
            tr("mdl.auto", n=AUTO_RETRAIN_DELTA),
            9,
            fg=T["muted"],
            bg=T["bg"],
            wraplength=1000,
            justify="left",
        ).pack(anchor="w", pady=(10, 0))

    def refresh_model(self) -> None:
        n0, n1, unl = self.db.label_counts()
        for key, n in (("clean", n0), ("bad", n1)):
            cnt, pb = self.bars[key]
            cnt.configure(text=f"{n} / {MIN_PER_CLASS}+")
            pb.configure(value=min(n, MIN_PER_CLASS) / MIN_PER_CLASS * 100)
        self.unl_lbl.configure(text=f"{tr('mdl.unlabeled')}: {unl}")
        ready = min(n0, n1) >= MIN_PER_CLASS
        self.ready_lbl.configure(
            text=tr("mdl.ready") if ready else tr("mdl.need", n=MIN_PER_CLASS),
            fg=T["ok"] if ready else T["warn"],
        )
        meta = self.engine.meta
        self.cand_tree.delete(*self.cand_tree.get_children())
        if meta:
            self.act_name.configure(
                text=ALGO_LABELS.get(meta["algorithm"], meta["algorithm"])
            )
            self.act_mode.configure(
                text=tr(
                    "mdl.mode_demo" if meta["mode"] == "demo" else "mdl.mode_collected"
                )
            )
            self.act_f1.configure(
                text=f"{tr('col.f1')}: {meta['metrics']['f1']:.3f}   ·   {tr('col.rows')}: {meta.get('rows', '?')}"
            )
            for c in meta.get("candidates", []):
                chosen = c["algorithm"] == meta["algorithm"]
                self.cand_tree.insert(
                    "",
                    "end",
                    tags=("sel",) if chosen else (),
                    values=(
                        ALGO_LABELS.get(c["algorithm"], c["algorithm"]),
                        f"{c['cv_f1']:.3f}",
                        "✓" if chosen else "",
                    ),
                )
            self._set_metrics(format_metrics(meta))
        else:
            self.act_name.configure(text="-")
            self.act_mode.configure(text=tr("model.none"))
            self.act_f1.configure(text="")
            self._set_metrics("")
        self.runs_tree.delete(*self.runs_tree.get_children())
        for r in self.db.runs(8):
            self.runs_tree.insert(
                "",
                "end",
                values=(
                    r["trained_at"].replace("T", " ")[5:16],
                    tr(
                        "mdl.mode_demo" if r["mode"] == "demo" else "mdl.mode_collected"
                    ),
                    ALGO_LABELS.get(r["algorithm"], r["algorithm"]),
                    f"{r['f1']:.3f}",
                ),
            )

    def _set_metrics(self, text: str) -> None:
        self.metrics_box.configure(state="normal")
        self.metrics_box.delete("1.0", "end")
        self.metrics_box.insert("end", text)
        self.metrics_box.configure(state="disabled")

    def _set_task_status(self, text: str) -> None:
        self.task_text = text
        if (
            getattr(self, "mdl_status", None) is not None
            and self.mdl_status.winfo_exists()
        ):
            self.mdl_status.configure(text=text)

    def _set_task_buttons(self, enabled: bool) -> None:
        for b in getattr(self, "task_btns", []):
            if b.winfo_exists():
                b.configure(state="normal" if enabled else "disabled")

    def maybe_autotrain(self) -> None:
        """Self-training: retrain when enough new labeled samples exist; bootstrap a demo model if none."""
        if self.task_running or self._closing:
            return
        n0, n1, _ = self.db.label_counts()
        last = self.db.last_run("collected")
        if min(n0, n1) >= MIN_PER_CLASS and (
            last is None or (n0 + n1) - last["rows"] >= AUTO_RETRAIN_DELTA
        ):
            self.start_training("collected")
        elif self.engine.pipeline is None and not self._demo_attempted:
            self._demo_attempted = True
            self.start_training("demo")

    def retrain_now(self) -> None:
        n0, n1, _ = self.db.label_counts()
        if min(n0, n1) < MIN_PER_CLASS:
            messagebox.showinfo(APP_NAME, tr("mdl.need", n=MIN_PER_CLASS))
            return
        self.start_training("collected", manual=True)

    def start_training(self, mode: str, manual: bool = False) -> None:
        if self.task_running or self._closing:
            if manual:
                messagebox.showinfo(APP_NAME, tr("mdl.busy"))
            return
        self.task_running = True
        self._set_task_status(tr("mdl.training"))
        self._set_task_buttons(False)
        self.refresh_pill()

        def job() -> None:
            try:
                meta, err = run_training(self.db, mode), None
            except Exception as e:  # surface any training error in the GUI
                meta, err = None, str(e)
            self.ui(lambda: self._after_training(meta, err, manual))

        threading.Thread(target=job, daemon=True).start()

    def _after_training(
        self, meta: Optional[dict], err: Optional[str], manual: bool
    ) -> None:
        if self._closing:
            return
        self.task_running = False
        self._set_task_buttons(True)
        if err:
            self._set_task_status(tr("msg.error", err=err))
            if manual:
                messagebox.showerror(APP_NAME, tr("msg.error", err=err))
        else:
            self.engine.load_model()
            self._set_task_status(
                tr(
                    "mdl.trained",
                    algo=ALGO_LABELS.get(meta["algorithm"], meta["algorithm"]),
                    f1=f"{meta['metrics']['f1']:.2f}",
                )
            )
        self.refresh_pill()
        if self.current_page == "Model":
            self.refresh_model()
        if self.current_page == "Dashboard":
            self.refresh_dashboard()

    def learn_folder(self, label_value: int) -> None:
        """Teach the models from a folder you explicitly declare as clean or malware (statically read only)."""
        if self.task_running or self._closing:
            messagebox.showinfo(APP_NAME, tr("mdl.busy"))
            return
        if not messagebox.askokcancel(
            APP_NAME,
            tr("mdl.learn_confirm_bad" if label_value else "mdl.learn_confirm_clean"),
        ):
            return
        folder = filedialog.askdirectory(
            title=tr("dlg.learn_bad" if label_value else "dlg.learn_clean")
        )
        if not folder:
            return
        self.task_running = True
        self._set_task_buttons(False)
        self.refresh_pill()
        source = "folder_malware" if label_value else "folder_clean"

        def job() -> None:
            n = 0
            try:
                for root, _d, files in os.walk(folder):
                    for name in files:
                        suffix = Path(name).suffix.lower()
                        if suffix not in SUPPORTED_EXT and suffix != "":
                            continue
                        r = self.engine.analyze(os.path.join(root, name), predict=False)
                        if (
                            r["vector"]
                            and r["trainable"]
                            and self.db.record_sample(
                                r, label_value, source, PRIO_FOLDER
                            )
                        ):
                            n += 1
                            if n % 10 == 0:
                                self.ui(
                                    lambda n=n: self._set_task_status(
                                        tr("mdl.learning", path=folder, n=n)
                                    )
                                )
                self.db.commit()
            except Exception as e:
                self.ui(lambda e=e: self._set_task_status(tr("msg.error", err=e)))
            self.ui(lambda: self._after_learning(n, label_value))

        threading.Thread(target=job, daemon=True).start()

    def _after_learning(self, n: int, label_value: int) -> None:
        if self._closing:
            return
        self.task_running = False
        self._set_task_buttons(True)
        self._set_task_status(
            tr(
                "mdl.learned",
                n=n,
                label=tr("mdl.label_bad" if label_value else "mdl.label_clean"),
            )
        )
        self.refresh_pill()
        if self.current_page == "Model":
            self.refresh_model()
        self.maybe_autotrain()

    # ---- settings ----------------------------------------------------------
    def _build_settings(self, p: tk.Frame) -> None:
        lc = card(p)
        lc.pack(fill="x")
        li = tk.Frame(lc, bg=T["panel"], padx=22, pady=18)
        li.pack(fill="x")
        label(li, tr("set.language"), 12, True).pack(anchor="w")
        self.lang_map = {lang_name(c): c for c in LANGS}
        self.lang_var = tk.StringVar(value=lang_name(CURRENT_LANG))
        cb = ttk.Combobox(
            li,
            textvariable=self.lang_var,
            values=list(self.lang_map),
            state="readonly",
            width=28,
        )
        cb.pack(anchor="w", pady=(10, 0))
        cb.bind("<<ComboboxSelected>>", self.on_language)

        tc = card(p)
        tc.pack(fill="x", pady=14)
        ti = tk.Frame(tc, bg=T["panel"], padx=22, pady=18)
        ti.pack(fill="x")
        label(ti, tr("set.threat_card"), 12, True).pack(anchor="w")
        self.threat_lbl = label(ti, "", 10, fg=T["muted"])
        self.threat_lbl.pack(anchor="w", pady=(6, 10))
        Btn(ti, tr("set.import_btn"), self.import_hashes, "ghost").pack(anchor="w")

        dc = card(p)
        dc.pack(fill="x")
        di = tk.Frame(dc, bg=T["panel"], padx=22, pady=18)
        di.pack(fill="x")
        label(di, tr("set.data_card"), 12, True).pack(anchor="w")
        label(di, tr("set.db", path=DB_PATH), 10, fg=T["muted"]).pack(
            anchor="w", pady=(6, 10)
        )
        Btn(di, tr("set.reset_btn"), self.reset_samples, "danger").pack(anchor="w")

    def refresh_settings(self) -> None:
        self.threat_lbl.configure(text=tr("set.threats", n=self.db.known_count()))

    def on_language(self, _e: Any = None) -> None:
        if self.scanning:
            messagebox.showinfo(APP_NAME, tr("set.busy_scan"))
            self.lang_var.set(lang_name(CURRENT_LANG))
            return
        code = self.lang_map.get(self.lang_var.get(), "en")
        set_language(code)
        self.db.set_setting("language", code)
        self.current_page = "Settings"
        self.after(20, self._build_ui)

    def import_hashes(self) -> None:
        path = filedialog.askopenfilename(
            title=tr("dlg.json_title"), filetypes=[("JSON", "*.json")]
        )
        if not path:
            return
        try:
            n = self.db.import_known_json(path)
        except (OSError, ValueError) as e:
            messagebox.showerror(APP_NAME, tr("msg.error", err=e))
            return
        self.engine.reload_known()
        self.refresh_settings()
        messagebox.showinfo(APP_NAME, tr("set.imported", n=n))

    def reset_samples(self) -> None:
        if messagebox.askyesno(APP_NAME, tr("set.reset_confirm")):
            self.db.clear_samples()
            messagebox.showinfo(APP_NAME, tr("set.reset_done"))

    # ---- about -------------------------------------------------------------
    def _build_about(self, p: tk.Frame) -> None:
        c = card(p)
        c.pack(fill="x")
        inner = tk.Frame(c, bg=T["panel"], padx=32, pady=28)
        inner.pack(fill="x")
        row = tk.Frame(inner, bg=T["panel"])
        row.pack(anchor="w")
        tk.Label(row, text="◆", bg=T["panel"], fg=T["accent"], font=(FONT, 30)).pack(
            side="left"
        )
        col = tk.Frame(row, bg=T["panel"])
        col.pack(side="left", padx=14)
        label(col, APP_NAME, 22, True).pack(anchor="w")
        label(col, f"{tr('about.version')} {APP_VERSION}", 10, fg=T["muted"]).pack(
            anchor="w"
        )
        label(
            inner, tr("about.desc"), 11, fg=T["text"], wraplength=760, justify="left"
        ).pack(anchor="w", pady=(20, 0))
        tk.Frame(inner, bg=T["border"], height=1).pack(fill="x", pady=24)
        label(inner, tr("about.founder"), 15, True, fg=T["accent"]).pack(anchor="w")
        label(inner, tr("about.founded_by", names=FOUNDERS), 13).pack(
            anchor="w", pady=(6, 0)
        )
        label(
            p,
            tr("about.disclaimer"),
            10,
            fg=T["muted"],
            bg=T["bg"],
            wraplength=760,
            justify="left",
        ).pack(anchor="w", pady=16)


def main() -> None:
    App().mainloop()


if __name__ == "__main__":
    main()

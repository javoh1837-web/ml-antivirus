# ML Antivirus

A desktop antivirus prototype written in Python. It combines **static file analysis**, a **known-threat hash database** and **machine learning** (scikit-learn) that trains itself on the data you collect. The interface is built with Tkinter and everything is stored locally in SQLite.

> **Scanned files are never executed.** The app only reads bytes and extracts features.
> **Educational project.** "Benign" means "no detection", never "proven safe". Do not use it as your only protection.

## Features

- **Static analysis**: file size, entropy, printable-byte ratio, file type by magic bytes, and a built-in PE header parser (sections, section entropy, imports, entry point).
- **Hash matching**: SHA-256 lookup against a local threat database. You can import your own hash lists from JSON.
- **ML detection**: four algorithms compete automatically (Random Forest, Logistic Regression, Decision Tree, SVM). The winner is chosen by cross-validation and evaluated once on a held-out test split.
- **Self-training**: no CSV files needed. Labels come from known-threat matches, your own decisions ("Mark as malicious / safe") and folders you explicitly teach it ("Learn folder as CLEAN / MALWARE"). The model retrains automatically as new labeled samples arrive.
- **Quarantine**: move suspicious files into an isolated folder and restore them at any time.
- **Scan history**: every scan is stored in the local database.
- **Multilingual UI**: English and Uzbek; add a language by dropping a JSON file into `lang/`.

## Verdicts

| Verdict | Meaning |
| --- | --- |
| Suspicious | Known-threat hash match, or P(malicious) ≥ 0.70 |
| Benign | P(malicious) ≤ 0.30, or you marked the file safe |
| Unknown | Model is unsure (between the two thresholds), file type unsupported, or no model yet |
| Failed | The file could not be read |

Until you have enough labeled data, the app uses a clearly marked **demo model trained on synthetic data**. It demonstrates the pipeline only and gives **no real protection**.

## Installation

Requires Python 3.10 or newer with Tkinter (included with the standard Windows and macOS installers; on Debian/Ubuntu install `python3-tk`).

```bash
git clone https://github.com/javoh1837-web/ml-antivirus.git
cd ml-antivirus
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The runtime only needs `numpy`, `scikit-learn` and `joblib`; the other packages in `requirements.txt` are pinned dependencies and build tools (PyInstaller).

## Usage

1. **Scan**: choose files or a whole folder. Results appear live in the **Results** page.
2. **Review**: for each detection you can quarantine the file or mark it as malicious / safe. Your decisions are the strongest training labels.
3. **Model**: teach the app by pointing it at a folder you know is clean or malware, then train, or let it retrain automatically (once at least 10 samples per class exist, and again after every 10 new labeled samples).
4. **Settings**: switch language, import a JSON hash list, or reset collected samples.

### Hash list format

```json
{
  "hashes": {
    "<sha256>": { "name": "Threat.Name" }
  }
}
```

A plain JSON list of SHA-256 strings also works.

## Project structure

```text
ml-antivirus/
├── main.py             # the whole application
├── requirements.txt
├── assets/img/         # logo.png, logo.ico
├── lang/               # en.json, uz.json (UI translations)
├── data/               # antivirus.db (SQLite, created on first run)
├── models/             # model.pkl (trained model, created automatically)
└── quarantine/         # isolated files (*.quar)
```

## Supported files

Executables (`.exe .dll .sys .scr .msi .com`), scripts (`.bat .cmd .ps1 .vbs .js .jse .wsf .hta .py .sh`), archives (`.zip .rar .7z .iso .jar .apk`) and documents (`.pdf .doc .docx .xls .xlsx .docm .xlsm .pptm .lnk`). Folder scans also include files without an extension, since droppers are often renamed. Files over 256 MB are skipped, and only the first 8 MB of each file is analysed.

## Limitations and security notes

- The model is only as good as your labels. Wrong labels make it worse.
- Features are lightweight static properties, so packed or obfuscated malware may evade detection and some clean files may be flagged. ML output is probabilistic.
- `models/model.pkl` is a joblib (pickle) file. **Only load model files you created yourself**; a malicious pickle can run code when loaded.
- The app has no real-time protection; it scans only what you point it at.

## License

Released under the [MIT License](LICENSE).

## Author

Created by **javoh1837-web**.

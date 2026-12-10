Local machine learning applications

This project contains English text summarization, English speech recognition, image classification, video object detection and a local language model. All inference runs on the CPU. PyTorch and TensorFlow are both used. Existing model weights are reused without training or fine-tuning.

The tested environment is Windows x64 with Python 3.12. No provider API key is required.

Installation

Run the following command with Python 3.12 from the project directory.

python setup.py

Setup creates .venv, installs the packages and downloads sample media, pretrained weights and the local language-model runtime. The Qwen model download is about 2.1 GB. Internet is required for preparation.

Demo

run.cmd demo.py --offline

The demo saves results/evaluation.json and an annotated video at results/generated/detected_video.mp4. Offline mode blocks Python network connections. The prepared models must be available before using offline mode.

Individual applications

run.cmd main.py --offline summarize --file data/article.txt
run.cmd main.py --offline transcribe --file data/downloads/speech1.wav
run.cmd main.py --offline classify --file data/downloads/dog.jpg
run.cmd main.py --offline detect --file data/downloads/vtest.avi --video-output results/generated/video.mp4 --max-frames 90
run.cmd main.py --offline llm --prompt "Explain machine learning in two sentences."

Use main.py --help or the selected command followed by --help to see the available options. Every application can save its JSON result with --output.

Summarization API (Task 3 pipeline)

Use Python 3.12. Install only the API and test dependencies for this pipeline.

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
.\.venv\Scripts\python.exe -m uvicorn ml_tasks.api:app

The server loads the original Task 1 T5 Small checkpoint on the CPU. The first run downloads the pinned checkpoint. Open http://127.0.0.1:8000/docs to try POST /summarize.

PowerShell example

Invoke-RestMethod -Uri http://127.0.0.1:8000/summarize -Method Post -ContentType 'application/json' -Body '{"text":"The city opened a new library on Monday. It will lend laptops to residents and run free reading classes."}'

Run the API tests with .\.venv\Scripts\python.exe -m pytest -q. GitHub Actions runs the same tests on each push.

Task 3 research report
https://github.com/Rasarow/melody-discovery-recsys/blob/main/outputs/Melody_Discovery_Project_Report.pdf

Files

main.py provides the command interface. ml_tasks contains the model functions. prepare.py downloads the models and samples. demo.py runs the small evaluation set. REPORT.txt explains the methods, data, metrics and limitations. SOURCES.txt records model and example sources.

Model weights, downloaded samples, the Python environment and generated video are excluded from version control. Setup recreates them. The repository contains a measured evaluation result; it is a small demonstration rather than a benchmark.

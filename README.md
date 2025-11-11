# Mock Interview Simulator (Google ADK + Ollama)

This repository contains a local-first mock interview simulator that pairs the Google Agent Developer Kit (ADK) with an Ollama-hosted Llama 3.2 3B model. The project reads a resume and job description, orchestrates a multi-agent interview, scores each answer, and produces a final feedback report.

## Features
- Google ADK runtime for multi-agent orchestration (`resume_parser`, `jd_analyzer`, `interviewer`, `evaluator`, `summarizer`).
- Ollama-backed local LLM inference for fully offline execution.
- FastAPI service that exposes interview endpoints consumed by the static web UI.
- Configurable prompts and scoring rubric stored in `prompts/`.
- Data folder ready for session transcripts, JSON logs, and reports.
- One-click setup script that installs Ollama, configures Python, and launches the stack.

## Quick start
```bash
git clone https://github.com/yourname/mockinterview-adk.git
cd mockinterview-adk
./setup.sh
```

The script installs dependencies, pulls the `llama3.2:3b-instruct` model, and launches the ADK/FastAPI application. Visit [http://localhost:8080](http://localhost:8080) to open the interview UI.

Refer to `adk.yaml` and `agents.yaml` to tailor connectors and agent roles, and update the prompt files to fit your interview style.

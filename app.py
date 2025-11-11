import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

BASE_DIR = Path(__file__).parent
PROMPT_DIR = BASE_DIR / "prompts"
DATA_DIR = BASE_DIR / "data"
AGENT_CONFIG_PATH = BASE_DIR / "agents.yaml"
ADK_CONFIG_PATH = BASE_DIR / "adk.yaml"


class AgentCallError(RuntimeError):
    """Raised when an agent invocation fails."""


def read_text_file(upload: UploadFile) -> str:
    content = upload.file.read()
    if not content:
        return ""
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        # Fallback to latin-1 to avoid crashes on unknown encodings.
        return content.decode("latin-1", errors="ignore")


@dataclass
class DialogueTurn:
    question: str
    answer: str
    score: Dict[str, Any]


@dataclass
class InterviewState:
    session_id: str
    resume: str
    job_description: str
    profile_summary: str
    job_summary: str
    dialogue: List[DialogueTurn] = field(default_factory=list)


class OllamaConnector:
    def __init__(self, url: str, model: str, timeout: float = 120.0) -> None:
        self.url = url
        self.model = model
        self.timeout = timeout

    async def generate(self, prompt: str, options: Optional[Dict[str, Any]] = None) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }
        if options:
            payload["options"] = options

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(self.url, json=payload)
            if response.status_code != httpx.codes.OK:
                raise AgentCallError(
                    f"Ollama request failed ({response.status_code}): {response.text}"
                )
            data = response.json()
            return data.get("response", "").strip()


class AgentOrchestrator:
    def __init__(self, agent_config: Path, adk_config: Path) -> None:
        self.agent_config = yaml.safe_load(agent_config.read_text())
        adk_yaml = yaml.safe_load(adk_config.read_text())
        connectors = adk_yaml.get("connectors", {})
        ollama = connectors.get("ollama_local", {})
        self.connector = OllamaConnector(
            url=ollama.get("url", "http://localhost:11434/api/generate"),
            model=ollama.get("model", "llama3.2:3b-instruct"),
        )
        self.agent_prompts: Dict[str, str] = {}
        self._load_prompts()

    def _load_prompts(self) -> None:
        for agent_name in self.agent_config.get("agents", {}):
            prompt_path_txt = PROMPT_DIR / f"{agent_name}.txt"
            prompt_path_md = PROMPT_DIR / f"{agent_name}.md"
            if prompt_path_txt.exists():
                self.agent_prompts[agent_name] = prompt_path_txt.read_text()
            elif prompt_path_md.exists():
                self.agent_prompts[agent_name] = prompt_path_md.read_text()

    def _build_prompt(self, agent_name: str, payload: Dict[str, Any]) -> str:
        system_prompt = self.agent_prompts.get(agent_name, "You are a helpful assistant.")
        context = yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
        return (
            f"{system_prompt}\n\n"
            "Respond using the instructions above."
            "\n\n<task>\n"
            f"{context}\n"
            "</task>"
        )

    async def invoke(self, agent_name: str, payload: Dict[str, Any]) -> str:
        prompt = self._build_prompt(agent_name, payload)
        return await self.connector.generate(prompt)


class InterviewStore:
    def __init__(self) -> None:
        self._sessions: Dict[str, InterviewState] = {}

    def create(self, state: InterviewState) -> None:
        self._sessions[state.session_id] = state

    def get(self, session_id: str) -> InterviewState:
        try:
            return self._sessions[session_id]
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Session not found") from exc

    def append_turn(self, session_id: str, turn: DialogueTurn) -> None:
        session = self.get(session_id)
        session.dialogue.append(turn)


class ScoreResponse(BaseModel):
    relevance: Optional[int] = None
    depth: Optional[int] = None
    clarity: Optional[int] = None
    alignment: Optional[int] = None
    communication: Optional[int] = None
    notes: Optional[str] = None
    evidence: Optional[List[str]] = None


app = FastAPI(title="Mock Interview Simulator")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR.mkdir(exist_ok=True)

orchestrator = AgentOrchestrator(AGENT_CONFIG_PATH, ADK_CONFIG_PATH)
sessions = InterviewStore()


def format_answer_payload(session: InterviewState, answer: str) -> Dict[str, Any]:
    last_turn = session.dialogue[-1] if session.dialogue else None
    return {
        "resume_profile": session.profile_summary,
        "job_summary": session.job_summary,
        "history": [
            {
                "question": turn.question,
                "answer": turn.answer,
                "score": turn.score,
            }
            for turn in session.dialogue
        ],
        "current_question": last_turn.question if last_turn else None,
        "candidate_answer": answer,
        "rubric": (PROMPT_DIR / "rubric.md").read_text(),
    }


async def call_agent(agent: str, payload: Dict[str, Any]) -> str:
    return await orchestrator.invoke(agent, payload)


async def derive_profile(resume_text: str) -> str:
    payload = {
        "resume": resume_text,
        "instructions": "Summarize the candidate resume into a short profile with key skills, projects, and achievements.",
    }
    return await call_agent("resume_parser", payload)


async def derive_job_summary(job_text: str) -> str:
    payload = {
        "job_description": job_text,
        "instructions": "Extract the top requirements, responsibilities, and preferred skills.",
    }
    return await call_agent("jd_analyzer", payload)


async def ask_question(state: InterviewState) -> str:
    payload = {
        "resume_profile": state.profile_summary,
        "job_summary": state.job_summary,
        "dialogue": [
            {"question": turn.question, "answer": turn.answer, "score": turn.score}
            for turn in state.dialogue
        ],
    }
    return await call_agent("interviewer", payload)


async def score_answer(state: InterviewState, answer: str) -> ScoreResponse:
    payload = format_answer_payload(state, answer)
    raw = await call_agent("evaluator", payload)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AgentCallError(f"Evaluator returned invalid JSON: {raw}") from exc
    return ScoreResponse(**data)


async def summarize_session(state: InterviewState) -> str:
    payload = {
        "resume_profile": state.profile_summary,
        "job_summary": state.job_summary,
        "dialogue": [
            {"question": turn.question, "answer": turn.answer, "score": turn.score}
            for turn in state.dialogue
        ],
    }
    return await call_agent("summarizer", payload)


@app.post("/api/start")
async def start_interview(
    job: str = Form(...),
    resume: Optional[UploadFile] = File(None),
):
    resume_text = ""
    if resume is not None:
        resume_text = read_text_file(resume)
    profile_summary = await derive_profile(resume_text)
    job_summary = await derive_job_summary(job)

    session_id = os.urandom(12).hex()
    state = InterviewState(
        session_id=session_id,
        resume=resume_text,
        job_description=job,
        profile_summary=profile_summary,
        job_summary=job_summary,
    )
    question = await ask_question(state)
    state.dialogue.append(DialogueTurn(question=question, answer="", score={}))
    sessions.create(state)
    return {
        "session_id": session_id,
        "question": question,
        "profile_summary": profile_summary,
        "job_summary": job_summary,
    }


@app.post("/api/answer")
async def answer_question(
    session_id: str = Form(...),
    answer: str = Form(...),
):
    state = sessions.get(session_id)
    if not state.dialogue:
        raise HTTPException(status_code=400, detail="No question asked yet.")

    # Replace placeholder answer for the latest turn.
    state.dialogue[-1].answer = answer
    score = await score_answer(state, answer)
    state.dialogue[-1].score = score.model_dump(exclude_none=True)

    next_question = await ask_question(state)
    if next_question:
        state.dialogue.append(DialogueTurn(question=next_question, answer="", score={}))

    return {
        "session_id": session_id,
        "score": score.model_dump(exclude_none=True),
        "next_question": next_question,
    }


@app.post("/api/summary")
async def complete_interview(session_id: str = Form(...)):
    state = sessions.get(session_id)
    report = await summarize_session(state)
    json_path = DATA_DIR / f"{session_id}.json"
    md_path = DATA_DIR / f"{session_id}.md"

    json_payload = {
        "resume_profile": state.profile_summary,
        "job_summary": state.job_summary,
        "dialogue": [
            {
                "question": turn.question,
                "answer": turn.answer,
                "score": turn.score,
            }
            for turn in state.dialogue
        ],
        "summary": report,
    }

    json_path.write_text(json.dumps(json_payload, indent=2))
    md_path.write_text(report)

    return {
        "session_id": session_id,
        "summary": report,
        "json_path": str(json_path),
        "markdown_path": str(md_path),
    }


@app.get("/health")
async def healthcheck():
    return {"status": "ok"}

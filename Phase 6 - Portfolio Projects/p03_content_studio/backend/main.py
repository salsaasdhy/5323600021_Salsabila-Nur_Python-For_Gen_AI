# backend/main.py
import asyncio, json, time
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from typing import Optional

from backend.crew import ContentBrief
from backend.jobs import JobManager, JobStatus


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.jobs = JobManager()
    yield


app = FastAPI(title="Content Studio API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class ContentRequest(BaseModel):
    topic:           str = Field(..., min_length=3, max_length=200)
    audience:        str = Field(default="software developers")
    tone:            str = Field(default="professional")
    target_words:    int = Field(default=800, ge=300, le=3000)
    primary_keyword: str = Field(..., min_length=2, max_length=100)
    model:           str = Field(default="openai/gpt-4o-mini")


@app.post("/jobs", status_code=202)
async def create_job(req: ContentRequest, background_tasks: BackgroundTasks) -> dict:
    """Start a content generation job. Returns job_id immediately."""
    brief = ContentBrief(
        topic=req.topic, audience=req.audience, tone=req.tone,
        target_words=req.target_words, primary_keyword=req.primary_keyword,
    )
    job_id = app.state.jobs.create_job(brief, model=req.model)
    background_tasks.add_task(app.state.jobs.run_job, job_id)
    return {"job_id": job_id, "status": "pending", "message": "Job started."}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str) -> dict:
    """Poll job status and result."""
    job = app.state.jobs.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id":    job.id,
        "status":    job.status,
        "progress":  job.progress,
        "result":    job.result,
        "error":     job.error,
        "elapsed_s": round((job.ended_at or time.time()) - job.created_at, 1),
    }


@app.get("/jobs/{job_id}/stream")
async def stream_job(job_id: str) -> StreamingResponse:
    """Stream job progress events until completion."""
    async def event_generator():
        job = app.state.jobs.get_job(job_id)
        if not job:
            yield f"data: {json.dumps({'type': 'error', 'message': 'Job not found'})}\n\n"
            return

        sent_lines = 0
        while True:
            progress = job.progress
            for line in progress[sent_lines:]:
                yield f"data: {json.dumps({'type': 'progress', 'message': line})}\n\n"
                sent_lines += 1

            if job.status == JobStatus.COMPLETED:
                yield f"data: {json.dumps({'type': 'done', 'result': job.result})}\n\n"
                break
            elif job.status == JobStatus.FAILED:
                yield f"data: {json.dumps({'type': 'error', 'message': job.error})}\n\n"
                break

            await asyncio.sleep(1)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}

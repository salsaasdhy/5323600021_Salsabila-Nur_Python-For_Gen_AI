# backend/jobs.py
import asyncio, uuid, time, json
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
from backend.crew import ContentBrief, build_crew


class JobStatus(str, Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    COMPLETED = "completed"
    FAILED    = "failed"


@dataclass
class Job:
    id:         str
    brief:      ContentBrief
    status:     JobStatus = JobStatus.PENDING
    progress:   list[str] = field(default_factory=list)
    result:     Optional[str] = None
    error:      Optional[str] = None
    created_at: float = field(default_factory=time.time)
    ended_at:   Optional[float] = None
    model:      str = "openai/gpt-4o-mini"   # tambahan: model dari request ikut dipakai


class JobManager:
    """In-memory async job manager. Replace with Redis/Celery for multi-server deployments."""

    def __init__(self):
        self._jobs: dict[str, Job] = {}

    def create_job(self, brief: ContentBrief, model: str = "openai/gpt-4o-mini") -> str:
        job_id = str(uuid.uuid4())[:8]
        self._jobs[job_id] = Job(id=job_id, brief=brief, model=model)
        return job_id

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    async def run_job(self, job_id: str) -> None:
        """Run a CrewAI crew in the background."""
        job = self._jobs.get(job_id)
        if not job:
            return

        job.status = JobStatus.RUNNING
        job.progress.append(f"[{self._ts()}] Starting content pipeline for: {job.brief.topic}")

        stages = [
            "🔍 Researcher gathering facts and statistics…",
            "✍️ Writer drafting the article…",
            "📝 Editor polishing content and improving flow…",
            "🔍 SEO Specialist optimising for search…",
        ]

        try:
            # Run in a thread pool to avoid blocking the event loop
            loop = asyncio.get_event_loop()

            # Simulate stage progress in background
            async def progress_updater():
                for stage in stages:
                    await asyncio.sleep(3)
                    job.progress.append(f"[{self._ts()}] {stage}")

            progress_task = asyncio.create_task(progress_updater())

            crew = build_crew(job.brief, model=job.model)
            result = await loop.run_in_executor(None, crew.kickoff)

            await progress_task

            job.status = JobStatus.COMPLETED
            job.result = str(result)
            job.ended_at = time.time()
            job.progress.append(f"[{self._ts()}] ✅ Content pipeline completed.")

        except Exception as e:
            job.status = JobStatus.FAILED
            job.error = str(e)
            job.ended_at = time.time()
            job.progress.append(f"[{self._ts()}] ❌ Failed: {e}")

    def _ts(self) -> str:
        return time.strftime("%H:%M:%S")

# ============================================================
# Module 17 - Memory & State
# 17.3 Summary Memory
# ============================================================


import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Inisialisasi OpenAI client menggunakan OpenRouter
openai_client = OpenAI(
    api_key=os.environ["OPENROUTER_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)


# ── Dari subbab sebelumnya (diperlukan agar file ini bisa jalan) ──

from dataclasses import dataclass, field
from typing import Optional
import time


@dataclass
class Message:
    role: str  # "user" | "assistant" | "system"
    content: str
    timestamp: float = field(default_factory=time.time)

# ── Akhir kode dari subbab sebelumnya ──


class SummaryMemory:
    """
    Maintains a sliding window of recent messages plus a compressed
    summary of older context. When the window overflows, the oldest
    turns are summarised and appended to the running summary.
    """

    def __init__(self, max_recent_turns: int = 6, summary_model: str = "openai/gpt-4o-mini"):
        self.max_recent = max_recent_turns
        self.summary_model = summary_model
        self._recent: list[Message] = []
        self._summary: str = ""

    def add(self, role: str, content: str) -> None:
        self._recent.append(Message(role=role, content=content))
        if len(self._recent) > self.max_recent * 2:
            # Compress the oldest half
            to_compress = self._recent[:self.max_recent]
            self._recent = self._recent[self.max_recent:]
            self._summary = self._compress(to_compress)

    def _compress(self, messages: list[Message]) -> str:
        """Summarise a list of messages into a single paragraph."""
        formatted = "\n".join(
            f"{m.role.upper()}: {m.content}" for m in messages
        )
        new_summary_prompt = f"""Summarise this conversation segment concisely (2-3 sentences).
Preserve key facts, decisions, and user preferences. Omit pleasantries.

{f"Previous summary: {self._summary}" if self._summary else ""}

Conversation segment:
{formatted}"""

        response = openai_client.chat.completions.create(
            model=self.summary_model,
            max_tokens=256,
            messages=[{"role": "user", "content": new_summary_prompt}],
        )
        return response.choices[0].message.content.strip()

    def get_messages(self, system_prompt: str = "") -> list[dict]:
        """Build API message list with summary prepended to system."""
        result = []
        effective_system = system_prompt
        if self._summary:
            effective_system += f"\n\nConversation summary so far:\n{self._summary}"
        if effective_system:
            result.append({"role": "system", "content": effective_system.strip()})
        result.extend(
            {"role": m.role, "content": m.content} for m in self._recent
        )
        return result

    def stats(self) -> dict:
        return {
            "recent_messages": len(self._recent),
            "summary_chars": len(self._summary),
            "has_summary": bool(self._summary),
        }


# ── Contoh penggunaan (tambahan, tidak ada di modul) ──

mem = SummaryMemory(max_recent_turns=2)
pairs = [
    ("user", "Hi, I'm Rina. I'm building a RAG chatbot for my university library."),
    ("assistant", "Nice to meet you, Rina! What documents will the chatbot search?"),
    ("user", "Mostly PDF theses and course syllabi, around 5,000 files."),
    ("assistant", "Recursive chunking with about 500 characters would work well."),
    ("user", "I prefer to keep everything local because of privacy rules."),
    ("assistant", "Then use ChromaDB locally and avoid hosted vector databases."),
]
for role, content in pairs:
    mem.add(role, content)

print("Stats:", mem.stats())
print("\nSummary:")
print(mem._summary)
print("\nMessages untuk API:")
for m in mem.get_messages(system_prompt="You are a helpful assistant."):
    print(f"  [{m['role']}] {m['content'][:80]}")

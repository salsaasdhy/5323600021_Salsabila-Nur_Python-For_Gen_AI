# 17.3 Summary Memory (butuh OPENROUTER_API_KEY)
#
# Window memory membuang konteks lama secara tiba-tiba. Summary memory
# meringkas giliran-giliran lama menjadi satu "running summary", sehingga
# inti percakapan tetap ada dengan biaya token lebih kecil.
import os
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Di buku memakai Anthropic (claude-haiku-4-5). Di sini lewat OpenRouter.
SUMMARY_MODEL = "openai/gpt-4o-mini"

client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)


@dataclass
class Message:
    role: str
    content: str
    timestamp: float = field(default_factory=time.time)


class SummaryMemory:
    """
    Maintains a sliding window of recent messages plus a compressed
    summary of older context. When the window overflows, the oldest
    turns are summarised and appended to the running summary.
    """

    def __init__(self, max_recent_turns: int = 6, summary_model: str = SUMMARY_MODEL):
        self.max_recent = max_recent_turns
        self.summary_model = summary_model
        self._recent: list[Message] = []
        self._summary: str = ""

    def add(self, role: str, content: str) -> None:
        self._recent.append(Message(role=role, content=content))
        if len(self._recent) > self.max_recent * 2:
            # Compress the oldest half
            to_compress = self._recent[: self.max_recent]
            self._recent = self._recent[self.max_recent:]
            self._summary = self._compress(to_compress)

    def _compress(self, messages: list[Message]) -> str:
        """Summarise a list of messages into a single paragraph."""
        formatted = "\n".join(f"{m.role.upper()}: {m.content}" for m in messages)
        previous = f"Previous summary: {self._summary}\n\n" if self._summary else ""

        new_summary_prompt = f"""Summarise this conversation segment concisely (2-3 sentences).
Preserve key facts, decisions, and user preferences. Omit pleasantries.

{previous}Conversation segment:
{formatted}"""

        response = client.chat.completions.create(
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
        result.extend({"role": m.role, "content": m.content} for m in self._recent)
        return result

    def stats(self) -> dict:
        return {
            "recent_messages": len(self._recent),
            "summary_chars": len(self._summary),
            "has_summary": bool(self._summary),
        }


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # max_recent_turns=2 -> ringkasan dibuat begitu ada lebih dari 4 pesan
    mem = SummaryMemory(max_recent_turns=2)

    conversation = [
        ("user", "Hi, I'm Budi. I'm building a RAG chatbot for my university library."),
        ("assistant", "Nice to meet you, Budi! What documents will the chatbot search?"),
        ("user", "Mostly thesis PDFs in Indonesian, about 5,000 files."),
        ("assistant", "Then a multilingual embedding model and recursive chunking would work well."),
        ("user", "I prefer open-source tools and my budget is very small."),
        ("assistant", "ChromaDB locally plus a small open model keeps costs near zero."),
        ("user", "How should I evaluate answer quality?"),
        ("assistant", "Use faithfulness and answer relevance scores with an LLM-as-judge."),
    ]

    for role, content in conversation:
        mem.add(role, content)
        print(f"+ {role:<9} | stats: {mem.stats()}")

    print("\nPesan yang akan dikirim ke LLM:")
    for m in mem.get_messages(system_prompt="You are a helpful RAG consultant."):
        print(f"[{m['role']}]\n{m['content']}\n")

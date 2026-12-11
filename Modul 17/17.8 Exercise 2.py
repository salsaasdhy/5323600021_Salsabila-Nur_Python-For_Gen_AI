# ============================================================
# Module 17 - Memory & State
# 17.8 Exercise 2
# ------------------------------------------------------------
# Implement automatic entity extraction in the conversation loop: after
# each assistant response, run EntityMemory.extract_and_update on the
# full exchange, then inject the updated entity context into the next
# system prompt.
# ============================================================


import os, sys, json, time
from openai import OpenAI
from dataclasses import dataclass, field
from typing import Optional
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

@dataclass
class Message:
    role: str  # "user" | "assistant" | "system"
    content: str
    timestamp: float = field(default_factory=time.time)


class WindowMemory:
    """
    Keeps the last `max_turns` user-assistant turn pairs.
    Oldest messages are silently dropped when the limit is exceeded.
    """

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self._messages: list[Message] = []

    def add(self, role: str, content: str) -> None:
        if role not in ("user", "assistant"):
            raise ValueError(f"role must be 'user' or 'assistant', got {role!r}")
        self._messages.append(Message(role=role, content=content))
        max_messages = self.max_turns * 2
        if len(self._messages) > max_messages:
            self._messages = self._messages[-max_messages:]

    def get_messages(self, system_prompt: Optional[str] = None) -> list[dict]:
        """Return messages ready for an LLM API call."""
        result = []
        if system_prompt:
            result.append({"role": "system", "content": system_prompt})
        result.extend({"role": m.role, "content": m.content} for m in self._messages)
        return result

    def clear(self) -> None:
        self._messages.clear()

    def token_estimate(self, chars_per_token: float = 4.0) -> int:
        total_chars = sum(len(m.content) for m in self._messages)
        return int(total_chars / chars_per_token)

    def __len__(self) -> int:
        return len(self._messages)

    def __repr__(self) -> str:
        return f"WindowMemory(turns={len(self._messages)//2}, max={self.max_turns})"


@dataclass
class Entity:
    name: str
    type: str  # PERSON, ORG, PRODUCT, CONCEPT, etc.
    attributes: dict = field(default_factory=dict)

    def update(self, new_attributes: dict) -> None:
        self.attributes.update(new_attributes)

    def to_context_string(self) -> str:
        if not self.attributes:
            return f"{self.name} ({self.type})"
        attrs = "; ".join(f"{k}: {v}" for k, v in self.attributes.items())
        return f"{self.name} ({self.type}) - {attrs}"


class EntityMemory:
    """
    Extracts entities from conversation turns and maintains
    a structured fact store. Injects relevant entity facts
    into context before each LLM call.
    """

    def __init__(self):
        self._entities: dict[str, Entity] = {}

    def extract_and_update(self, text: str, role: str) -> list[str]:
        """Extract entities from a message and update the store."""
        response = openai_client.chat.completions.create(
            model="openai/gpt-4o-mini",
            max_tokens=512,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": """Extract entities and their attributes from this text.
Return JSON:
{
  "entities": [
    {"name": "string", "type": "PERSON|ORG|PRODUCT|CONCEPT|PLACE", "attributes": {"key": "value"}}
  ]
}
Only include entities with at least one concrete attribute.""",
                },
                {"role": "user", "content": text},
            ],
        )

        try:
            data = json.loads(response.choices[0].message.content)
        except json.JSONDecodeError:
            return []

        updated = []
        for raw in data.get("entities", []):
            name = raw.get("name", "").strip()
            if not name:
                continue
            if name in self._entities:
                self._entities[name].update(raw.get("attributes", {}))
            else:
                self._entities[name] = Entity(
                    name=name,
                    type=raw.get("type", "UNKNOWN"),
                    attributes=raw.get("attributes", {}),
                )
            updated.append(name)

        return updated

    def get_relevant_context(self, text: str) -> str:
        """Return entity facts for entities mentioned in the text."""
        if not self._entities:
            return ""

        mentioned = [
            name for name in self._entities
            if name.lower() in text.lower()
        ]
        if not mentioned:
            return ""

        lines = ["Known context:"]
        for name in mentioned:
            lines.append(f"  • {self._entities[name].to_context_string()}")
        return "\n".join(lines)

    def get_all_entities(self) -> list[Entity]:
        return list(self._entities.values())

# ── Akhir kode dari subbab sebelumnya ──


# ── Latihan ──


# Exercise 2 - Ekstraksi entity otomatis di dalam loop percakapan
# Setelah setiap jawaban asisten: extract_and_update pada seluruh exchange,
# lalu konteks entity terbaru disuntikkan ke system prompt berikutnya.
# Jalankan dengan --interactive untuk mengetik sendiri.

BASE_SYSTEM = "You are a helpful assistant. Use the known facts about entities when relevant."


def all_entities_context(memory: EntityMemory) -> str:
    entities = memory.get_all_entities()
    if not entities:
        return ""
    return "Known entities:\n" + "\n".join(f"  • {e.to_context_string()}" for e in entities)


class EntityAwareChat:
    def __init__(self, window_turns: int = 3):
        self.entities = EntityMemory()
        self.window = WindowMemory(max_turns=window_turns)

    def system_prompt(self) -> str:
        ctx = all_entities_context(self.entities)
        return f"{BASE_SYSTEM}\n\n{ctx}" if ctx else BASE_SYSTEM

    def turn(self, user_text: str) -> str:
        messages = self.window.get_messages(system_prompt=self.system_prompt())
        messages.append({"role": "user", "content": user_text})
        response = openai_client.chat.completions.create(
            model="openai/gpt-4o-mini",
            max_tokens=300,
            messages=messages,
        )
        answer = response.choices[0].message.content

        self.window.add("user", user_text)
        self.window.add("assistant", answer)

        exchange = f"USER: {user_text}\nASSISTANT: {answer}"
        updated = self.entities.extract_and_update(exchange, role="exchange")
        print(f"   (entity diperbarui: {updated})")
        return answer


if __name__ == "__main__":
    chat = EntityAwareChat(window_turns=1)  # window kecil → memori entity yang menjaga fakta lama

    if "--interactive" in sys.argv:
        print("Ketik 'exit' untuk keluar.")
        while True:
            text = input("\nAnda: ").strip()
            if text.lower() in {"exit", "quit", "keluar"}:
                break
            print(f"Asisten: {chat.turn(text)}")
    else:
        script = [
            "Hi, I'm Rina, a lecturer at Universitas Airlangga.",
            "My colleague Bayu is building a RAG system with ChromaDB for our library.",
            "Bayu prefers gpt-4o-mini because it's cheap.",
            "What do you know about me and Bayu so far?",
        ]
        for text in script:
            print(f"\nAnda    : {text}")
            print(f"Asisten : {chat.turn(text)}")

    print("\n========== SYSTEM PROMPT TERAKHIR ==========")
    print(chat.system_prompt())

# 17.8 Exercise 2: Automatic Entity Extraction in the Conversation Loop
# Butuh OPENROUTER_API_KEY
import json
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

LLM_MODEL = "openai/gpt-4o-mini"

client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)


@dataclass
class Entity:
    name: str
    type: str
    attributes: dict = field(default_factory=dict)

    def update(self, new_attributes: dict) -> None:
        self.attributes.update(new_attributes)

    def to_context_string(self) -> str:
        if not self.attributes:
            return f"{self.name} ({self.type})"
        attrs = "; ".join(f"{k}: {v}" for k, v in self.attributes.items())
        return f"{self.name} ({self.type}) - {attrs}"


class EntityMemory:
    """Menyimpan fakta entitas dan memformatnya untuk diinjeksi ke system prompt."""

    def __init__(self):
        self._entities: dict[str, Entity] = {}

    def extract_and_update(self, exchange_text: str) -> list[str]:
        """Ekstrak entitas dari satu exchange penuh (user + assistant) dan perbarui store."""
        known = ", ".join(self._entities.keys()) or "(none)"
        response = client.chat.completions.create(
            model=LLM_MODEL,
            max_tokens=512,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": f"""Extract concrete entities and their attributes from this conversation exchange.
Return JSON:
{{
  "entities": [
    {{"name": "string", "type": "PERSON|ORG|PRODUCT|CONCEPT|PLACE", "attributes": {{"key": "value"}}}}
  ]
}}
Only include entities that have at least one factual attribute mentioned in the text.
If an entity matches one of these known names, reuse the exact name: {known}""",
                },
                {"role": "user", "content": exchange_text},
            ],
        )
        try:
            data = json.loads(response.choices[0].message.content)
        except json.JSONDecodeError:
            return []

        updated_names: list[str] = []
        for raw in data.get("entities", []):
            name = raw.get("name", "").strip()
            if not name:
                continue
            attrs = raw.get("attributes") or {}
            if name in self._entities:
                self._entities[name].update(attrs)
            else:
                self._entities[name] = Entity(
                    name=name,
                    type=raw.get("type", "UNKNOWN"),
                    attributes=attrs,
                )
            updated_names.append(name)
        return updated_names

    def get_system_entity_context(self) -> str:
        """Format seluruh fakta entitas terkini untuk disisipkan ke system prompt berikutnya."""
        if not self._entities:
            return ""
        lines = ["Known entity facts from earlier in this conversation:"]
        for ent in self._entities.values():
            lines.append(f"  - {ent.to_context_string()}")
        return "\n".join(lines)


class EntityAwareChatbot:
    """
    Conversation loop dengan ekstraksi entitas otomatis:
    1. Menyisipkan entity context terbaru ke system prompt sebelum memanggil LLM.
    2. Setelah assistant merespons, menjalankan EntityMemory.extract_and_update
       pada full exchange (USER + ASSISTANT).
    """

    def __init__(self, base_system_prompt: str = "You are a helpful AI project assistant."):
        self.base_system_prompt = base_system_prompt
        self.entity_memory = EntityMemory()
        self.history: list[dict] = []

    def _build_system_prompt(self) -> str:
        entity_ctx = self.entity_memory.get_system_entity_context()
        if not entity_ctx:
            return self.base_system_prompt
        return f"{self.base_system_prompt}\n\n{entity_ctx}"

    def step(self, user_message: str) -> str:
        system_prompt = self._build_system_prompt()
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(self.history)
        messages.append({"role": "user", "content": user_message})

        # 1. Generate assistant response
        response = client.chat.completions.create(
            model=LLM_MODEL,
            max_tokens=256,
            messages=messages,
        )
        assistant_reply = response.choices[0].message.content.strip()

        # Simpan ke riwayat percakapan
        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": assistant_reply})

        # 2. Jalankan extract_and_update pada full exchange (user + assistant)
        full_exchange = f"USER: {user_message}\nASSISTANT: {assistant_reply}"
        updated = self.entity_memory.extract_and_update(full_exchange)

        print(f"  [EntityMemory updated]: {updated}")
        return assistant_reply


if __name__ == "__main__":
    bot = EntityAwareChatbot()

    turns = [
        "Hi! My name is Rina and I lead the backend team at Nusantara Tech.",
        "We are migrating our inventory API to FastAPI and using Redis for caching.",
        "Can you summarize what you know about me, my company, and our tech stack?",
    ]

    for i, user_msg in enumerate(turns, start=1):
        print(f"\n--- Turn {i} ---")
        print(f"System Prompt Injected:\n{bot._build_system_prompt()}\n")
        print(f"USER: {user_msg}")
        reply = bot.step(user_msg)
        print(f"ASSISTANT: {reply}")

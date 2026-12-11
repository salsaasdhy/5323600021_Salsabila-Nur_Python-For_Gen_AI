# 17.4 Entity Memory (butuh OPENROUTER_API_KEY)
#
# Entity memory mencatat fakta terstruktur tentang orang, organisasi, produk,
# dan konsep yang disebut dalam percakapan, lalu menyisipkan fakta yang
# relevan ke konteks sebelum setiap panggilan LLM.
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
        known = ", ".join(self._entities) or "(none)"
        response = client.chat.completions.create(
            model=LLM_MODEL,
            max_tokens=512,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": f"""Extract entities and their attributes from this text.
Return JSON:
{{
  "entities": [
    {{"name": "string", "type": "PERSON|ORG|PRODUCT|CONCEPT|PLACE", "attributes": {{"key": "value"}}}}
  ]
}}
Only include entities with at least one concrete attribute.
If an entity matches one of these known names, reuse the exact name: {known}""",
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
            attributes = raw.get("attributes") or {}
            if name in self._entities:
                self._entities[name].update(attributes)
            else:
                self._entities[name] = Entity(
                    name=name,
                    type=raw.get("type", "UNKNOWN"),
                    attributes=attributes,
                )
            updated.append(name)
        return updated

    def get_relevant_context(self, text: str) -> str:
        """Return entity facts for entities mentioned in the text."""
        if not self._entities:
            return ""

        text_lower = text.lower()

        def is_mentioned(name: str) -> bool:
            # Cocok jika nama lengkap disebut, atau salah satu kata namanya
            # (mis. "Alice" untuk entitas "Alice Chen")
            if name.lower() in text_lower:
                return True
            return any(len(part) > 2 and part.lower() in text_lower.split() for part in name.split())

        mentioned = [name for name in self._entities if is_mentioned(name)]
        if not mentioned:
            return ""

        lines = ["Known context:"]
        for name in mentioned:
            lines.append(f"  • {self._entities[name].to_context_string()}")
        return "\n".join(lines)

    def get_all_entities(self) -> list[Entity]:
        return list(self._entities.values())


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    em = EntityMemory()

    messages = [
        "I'm working with Alice Chen, our ML engineer. She's been building a RAG system using LangChain and ChromaDB.",
        "Alice prefers to use Claude for generation and text-embedding-3-small for embeddings.",
        "Our company, DataFlow AI, is a 12-person startup focused on enterprise RAG solutions.",
    ]

    for msg in messages:
        updated = em.extract_and_update(msg, role="user")
        print(f"Updated entities: {updated}")

    print("\nSemua entitas yang tersimpan:")
    for e in em.get_all_entities():
        print(f"  - {e.to_context_string()}")

    query = "What does Alice use for embeddings at DataFlow AI?"
    context = em.get_relevant_context(query)
    print(f"\nEntity context for query:\n{context}")

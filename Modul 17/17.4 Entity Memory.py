# ============================================================
# Module 17 - Memory & State
# 17.4 Entity Memory
# ============================================================


import os, json, re
from openai import OpenAI
from dataclasses import dataclass, field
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


# Usage
em = EntityMemory()
messages = [
    "I'm working with Alice Chen, our ML engineer. She's been building a RAG system using LangChain and ChromaDB.",
    "Alice prefers to use Claude for generation and text-embedding-3-small for embeddings.",
    "Our company, DataFlow AI, is a 12-person startup focused on enterprise RAG solutions.",
]

for msg in messages:
    updated = em.extract_and_update(msg, role="user")
    print(f"Updated entities: {updated}")

query = "What does Alice use for embeddings at DataFlow AI?"
context = em.get_relevant_context(query)
print(f"\nEntity context for query:\n{context}")

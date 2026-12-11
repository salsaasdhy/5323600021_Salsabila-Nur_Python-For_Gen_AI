# 16.2 Self-Query Retrieval (butuh OPENROUTER_API_KEY)
#
# LLM mengubah query bahasa alami menjadi:
#   - semantic_query : inti topik yang dicari lewat embedding
#   - filters        : filter metadata (mis. language=python, year=2024)
import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

LLM_MODEL = "openai/gpt-4o"

client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)


class MetadataFilter(BaseModel):
    field: str = Field(description="Metadata field name to filter on")
    operator: str = Field(description="Comparison operator: eq, ne, gt, gte, lt, lte, in")
    value: Any = Field(description="Value to compare against")


class ParsedQuery(BaseModel):
    semantic_query: str = Field(description="The core semantic search query, stripped of filter conditions")
    filters: list[MetadataFilter] = Field(description="Metadata filters to apply before semantic search")
    explanation: str = Field(description="Brief explanation of what was extracted")


def self_query_parse(
    natural_language_query: str,
    available_metadata_fields: dict[str, str],
) -> ParsedQuery:
    """
    Parse a natural language query into a semantic query + metadata filters.

    Args:
        natural_language_query: The user's raw query
        available_metadata_fields: Dict of {field_name: description}
    """
    fields_desc = "\n".join(
        f"  - {name}: {desc}" for name, desc in available_metadata_fields.items()
    )

    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=512,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": f"""You parse natural language queries into structured search queries.
Extract the core semantic intent and any metadata filters.

Available metadata fields:
{fields_desc}

Return JSON matching this schema:
{{
  "semantic_query": "string - the core topic to search for",
  "filters": [
    {{"field": "field_name", "operator": "eq|ne|gt|gte|lt|lte|in", "value": <value>}}
  ],
  "explanation": "string - what you extracted"
}}""",
            },
            {"role": "user", "content": natural_language_query},
        ],
    )

    data = json.loads(response.choices[0].message.content)
    parsed = ParsedQuery(**data)

    # Buang filter yang field/operator-nya tidak dikenal (LLM kadang mengarang)
    parsed.filters = [
        f for f in parsed.filters
        if f.field in available_metadata_fields and f.operator in OP_MAP
    ]
    return parsed


OP_MAP = {
    "eq": "$eq", "ne": "$ne",
    "gt": "$gt", "gte": "$gte",
    "lt": "$lt", "lte": "$lte",
    "in": "$in",
}


def apply_filters_to_chroma(filters: list[MetadataFilter]) -> dict | None:
    """Convert ParsedQuery filters to ChromaDB where clause."""
    if not filters:
        return None

    def _clause(f: MetadataFilter) -> dict:
        value = f.value
        if f.operator == "in" and not isinstance(value, list):
            value = [value]  # ChromaDB $in wajib berupa list
        return {f.field: {OP_MAP[f.operator]: value}}

    if len(filters) == 1:
        return _clause(filters[0])

    return {"$and": [_clause(f) for f in filters]}


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    METADATA_FIELDS = {
        "category": "Document category: tutorial, reference, case_study, benchmark",
        "year": "Publication year as integer (e.g. 2024)",
        "language": "Programming language: python, javascript, rust, etc.",
        "difficulty": "Content difficulty: beginner, intermediate, advanced",
    }

    queries = [
        "Find Python tutorials about RAG from 2024",
        "Advanced benchmarks comparing LLM retrieval methods",
        "Beginner-friendly introduction to vector databases",
    ]

    for query in queries:
        parsed = self_query_parse(query, METADATA_FIELDS)
        chroma_filter = apply_filters_to_chroma(parsed.filters)
        print(f"Query:         {query}")
        print(f"Semantic:      {parsed.semantic_query}")
        print(f"Chroma filter: {chroma_filter}")
        print(f"Explanation:   {parsed.explanation}")
        print()

    # Hasil chroma_filter bisa langsung dipakai:
    # collection.query(query_embeddings=[...], where=chroma_filter, n_results=5)

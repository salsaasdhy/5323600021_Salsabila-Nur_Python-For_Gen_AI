# ============================================================
# Module 16 - Advanced RAG Patterns
# 16.7 Exercise 2
# ------------------------------------------------------------
# Build a complete self-query system: define a schema for 5 metadata
# fields, generate 15 test queries that mix semantic search with
# filters, parse all 15 with your LLM, and verify the extracted filters
# are correct.
# ============================================================


import os, json
from openai import OpenAI
from pydantic import BaseModel, Field
from typing import Any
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

    response = openai_client.chat.completions.create(
        model="openai/gpt-4o-mini",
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
    return ParsedQuery(**data)


def apply_filters_to_chroma(filters: list[MetadataFilter]) -> dict | None:
    """Convert ParsedQuery filters to ChromaDB where clause."""
    if not filters:
        return None

    op_map = {
        "eq": "$eq", "ne": "$ne",
        "gt": "$gt", "gte": "$gte",
        "lt": "$lt", "lte": "$lte",
        "in": "$in",
    }

    if len(filters) == 1:
        f = filters[0]
        return {f.field: {op_map[f.operator]: f.value}}

    return {
        "$and": [
            {f.field: {op_map[f.operator]: f.value}}
            for f in filters
        ]
    }

# ── Akhir kode dari subbab sebelumnya ──


# ── Latihan ──


# Exercise 2 - Sistem self-query lengkap
# 5 field metadata, 15 query uji, parse dengan LLM, verifikasi filter.

METADATA_FIELDS = {
    "category": "Document category: tutorial, reference, case_study, benchmark",
    "year": "Publication year as integer (e.g. 2024)",
    "language": "Programming language in lowercase: python, javascript, rust, go",
    "difficulty": "Content difficulty: beginner, intermediate, advanced",
    "author": "Author name in lowercase, e.g. 'andi', 'sari', 'budi'",
}

# Ekspektasi: himpunan (field, operator, value)
TEST_QUERIES = [
    ("Python tutorials about RAG from 2024",
     {("language", "eq", "python"), ("category", "eq", "tutorial"), ("year", "eq", 2024)}),
    ("Advanced benchmarks of vector databases",
     {("difficulty", "eq", "advanced"), ("category", "eq", "benchmark")}),
    ("Beginner guides to embeddings",
     {("difficulty", "eq", "beginner")}),
    ("Rust case studies on search engines",
     {("language", "eq", "rust"), ("category", "eq", "case_study")}),
    ("Articles written by sari about chunking",
     {("author", "eq", "sari")}),
    ("Reference docs published after 2022",
     {("category", "eq", "reference"), ("year", "gt", 2022)}),
    ("JavaScript material for intermediate developers on LLM apps",
     {("language", "eq", "javascript"), ("difficulty", "eq", "intermediate")}),
    ("Anything about reranking published before 2023",
     {("year", "lt", 2023)}),
    ("Go tutorials by budi",
     {("language", "eq", "go"), ("category", "eq", "tutorial"), ("author", "eq", "budi")}),
    ("How does hybrid search work?",
     set()),
    ("Benchmarks from 2023 comparing BM25 and dense retrieval",
     {("category", "eq", "benchmark"), ("year", "eq", 2023)}),
    ("Advanced python case studies about agents",
     {("difficulty", "eq", "advanced"), ("language", "eq", "python"), ("category", "eq", "case_study")}),
    ("Beginner tutorials written by andi in 2025",
     {("difficulty", "eq", "beginner"), ("category", "eq", "tutorial"), ("author", "eq", "andi"), ("year", "eq", 2025)}),
    ("Non-python content about evaluation",
     {("language", "ne", "python")}),
    ("Tutorials or references about prompt engineering",
     {("category", "in", ("reference", "tutorial"))}),
]


# MetadataFilter, ParsedQuery, self_query_parse: dari 16.2 (di atas)


def normalize(filters: list[MetadataFilter]) -> set:
    out = set()
    for f in filters:
        value = f.value
        if isinstance(value, list):
            value = tuple(sorted(str(v).lower() for v in value))
        elif isinstance(value, str):
            value = int(value) if value.isdigit() else value.lower()
        out.add((f.field.lower(), f.operator.lower(), value))
    return out


if __name__ == "__main__":
    print("========== VERIFIKASI SELF-QUERY ==========")
    exact, field_hits, field_total = 0, 0, 0
    for i, (query, expected) in enumerate(TEST_QUERIES, 1):
        parsed = self_query_parse(query, METADATA_FIELDS)
        got = normalize(parsed.filters)
        ok = got == expected
        exact += ok
        field_hits += len(got & expected)
        field_total += len(expected | got)
        status = "BENAR" if ok else "SALAH"
        print(f"\n{i:>2}. [{status}] {query}")
        print(f"    semantic : {parsed.semantic_query}")
        print(f"    diperoleh: {sorted(got, key=str)}")
        if not ok:
            print(f"    harapan  : {sorted(expected, key=str)}")

    print("\n========== RINGKASAN ==========")
    print(f"Exact match     : {exact}/{len(TEST_QUERIES)} ({exact/len(TEST_QUERIES):.0%})")
    print(f"Filter overlap  : {field_hits}/{field_total} ({(field_hits/field_total if field_total else 1):.0%})")

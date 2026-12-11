# 16.7 Exercise 2: Complete Self-Query System (5 Metadata Fields + 15 Test Queries Verification)
# Butuh OPENROUTER_API_KEY
import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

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

# 5 Metadata Fields Schema
METADATA_SCHEMA = {
    "category": "Document type: tutorial, reference, paper, guide",
    "year": "Publication year as integer (e.g. 2023, 2024, 2025)",
    "language": "Programming language: python, typescript, rust, go",
    "difficulty": "Skill level: beginner, intermediate, advanced",
    "framework": "AI/DB library: langchain, llamaindex, chromadb, pytorch",
}

OP_MAP = {
    "eq": "$eq", "ne": "$ne",
    "gt": "$gt", "gte": "$gte",
    "lt": "$lt", "lte": "$lte",
    "in": "$in",
}


class MetadataFilter(BaseModel):
    field: str
    operator: str
    value: Any


class ParsedQuery(BaseModel):
    semantic_query: str
    filters: list[MetadataFilter]


def self_query_parse(query: str) -> ParsedQuery:
    fields_desc = "\n".join(f"  - {k}: {v}" for k, v in METADATA_SCHEMA.items())
    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=300,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": f"""Parse the user query into a semantic_query and structured metadata filters.
Available metadata fields:
{fields_desc}

Allowed operators: eq, ne, gt, gte, lt, lte, in.
Only extract filters explicitly implied by the query. Normalize string values to lowercase.
Return JSON:
{{"semantic_query": "...", "filters": [{{"field": "...", "operator": "...", "value": ...}}]}}""",
            },
            {"role": "user", "content": query},
        ],
    )
    raw = json.loads(response.choices[0].message.content)
    parsed = ParsedQuery(**raw)
    parsed.filters = [
        f for f in parsed.filters if f.field in METADATA_SCHEMA and f.operator in OP_MAP
    ]
    # LLM kadang mengembalikan tahun sebagai string ("2024"); samakan jadi int
    for f in parsed.filters:
        if f.field == "year" and isinstance(f.value, str) and f.value.isdigit():
            f.value = int(f.value)
    return parsed


# 15 Test Queries mixing semantic intent and metadata filters
TEST_CASES = [
    {"query": "Beginner Python tutorials on vector embeddings", "expected": {("language", "eq", "python"), ("difficulty", "eq", "beginner"), ("category", "eq", "tutorial")}},
    {"query": "ChromaDB reference docs published in 2024", "expected": {("framework", "eq", "chromadb"), ("category", "eq", "reference"), ("year", "eq", 2024)}},
    {"query": "Advanced PyTorch papers after 2023", "expected": {("difficulty", "eq", "advanced"), ("framework", "eq", "pytorch"), ("category", "eq", "paper"), ("year", "gt", 2023)}},
    {"query": "LangChain guides written in TypeScript", "expected": {("framework", "eq", "langchain"), ("category", "eq", "guide"), ("language", "eq", "typescript")}},
    {"query": "Intermediate LlamaIndex tutorials from 2025", "expected": {("difficulty", "eq", "intermediate"), ("framework", "eq", "llamaindex"), ("category", "eq", "tutorial"), ("year", "eq", 2025)}},
    {"query": "Rust guides for building fast tokenizers", "expected": {("language", "eq", "rust"), ("category", "eq", "guide")}},
    {"query": "Research papers on hybrid search from 2024 or later", "expected": {("category", "eq", "paper"), ("year", "gte", 2024)}},
    {"query": "Go reference manuals for HTTP streaming", "expected": {("language", "eq", "go"), ("category", "eq", "reference")}},
    {"query": "Beginner ChromaDB guide on metadata filtering", "expected": {("difficulty", "eq", "beginner"), ("framework", "eq", "chromadb"), ("category", "eq", "guide")}},
    {"query": "Advanced Rust papers on HNSW indexing", "expected": {("difficulty", "eq", "advanced"), ("language", "eq", "rust"), ("category", "eq", "paper")}},
    {"query": "Python LangChain tutorials before 2025", "expected": {("language", "eq", "python"), ("framework", "eq", "langchain"), ("category", "eq", "tutorial"), ("year", "lt", 2025)}},
    {"query": "Intermediate PyTorch guides on LoRA fine-tuning", "expected": {("difficulty", "eq", "intermediate"), ("framework", "eq", "pytorch"), ("category", "eq", "guide")}},
    {"query": "LlamaIndex reference documentation in Python", "expected": {("framework", "eq", "llamaindex"), ("category", "eq", "reference"), ("language", "eq", "python")}},
    {"query": "TypeScript tutorials on RAG evaluation from 2024", "expected": {("language", "eq", "typescript"), ("category", "eq", "tutorial"), ("year", "eq", 2024)}},
    {"query": "Advanced ChromaDB guides for production scaling", "expected": {("difficulty", "eq", "advanced"), ("framework", "eq", "chromadb"), ("category", "eq", "guide")}},
]


if __name__ == "__main__":
    passed = 0
    print("=== Verifikasi 15 Self-Query Test Cases ===\n")

    for i, tc in enumerate(TEST_CASES, start=1):
        parsed = self_query_parse(tc["query"])
        extracted_set = {
            (f.field, f.operator, str(f.value).lower() if isinstance(f.value, str) else f.value)
            for f in parsed.filters
        }
        is_exact = extracted_set == tc["expected"]
        if is_exact:
            passed += 1

        status = "PASS" if is_exact else "DIFF"
        print(f"[{i:02d}] {status} | Query: {tc['query']}")
        print(f"     Semantic : {parsed.semantic_query}")
        print(f"     Extracted: {sorted(extracted_set)}")
        if not is_exact:
            print(f"     Expected : {sorted(tc['expected'])}")

    print(f"\nAkurasi Exact-Match Filter: {passed}/{len(TEST_CASES)} ({passed / len(TEST_CASES) * 100:.1f}%)")

# backend/agent.py
import json, os
from typing import TypedDict, Annotated, AsyncGenerator
import operator

from openai import OpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage

from backend.tools import TOOL_SCHEMAS, TOOL_FUNCTIONS
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """You are an autonomous AI agent with access to tools: calculator, python_repl, web_search, get_datetime, and save_note.

Use tools whenever they will improve accuracy:
- calculator: for any math
- python_repl: for complex data processing or code generation
- web_search: for current events or facts you are uncertain about
- get_datetime: when the current time is needed
- save_note: to record important findings mid-task

Think step by step. Always verify numerical results with the calculator. When done, give a clear, complete final answer."""

MAX_ITERATIONS = 15


class AgentState(TypedDict):
    messages:   Annotated[list, operator.add]
    iteration:  int
    session_id: str


def _to_openai_messages(messages: list[dict]) -> list[dict]:
    """Ubah pesan berformat blok (text/tool_use/tool_result) ke format chat OpenAI (tool_calls / role "tool")."""
    out = []
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            out.append({"role": m["role"], "content": content})
            continue
        if m["role"] == "assistant":
            text = "\n".join(b["text"] for b in content if b.get("type") == "text") or None
            tool_calls = [
                {"id": b["id"], "type": "function",
                 "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                for b in content if b.get("type") == "tool_use"
            ]
            msg = {"role": "assistant", "content": text}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            out.append(msg)
        else:
            for b in content:
                if b.get("type") == "tool_result":
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"]})
                elif b.get("type") == "text":
                    out.append({"role": "user", "content": b["text"]})
    return out


def make_agent(model: str = "openai/gpt-4o-mini") -> tuple:
    """Build and compile the LangGraph ReAct agent. Returns (app, checkpointer)."""
    # Inisialisasi OpenAI client menggunakan OpenRouter
    openai_client = OpenAI(
        api_key=os.environ["OPENROUTER_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "https://github.com/",
            "X-Title": "Python For GenAI",
        },
    )

    # ── Nodes ─────────────────────────────────────────────────────────────────
    def llm_node(state: AgentState) -> dict:
        """Call the LLM with tool definitions."""
        response = openai_client.chat.completions.create(
            model=model,
            max_tokens=4096,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + _to_openai_messages(state["messages"]),
            tools=TOOL_SCHEMAS,
        )
        message = response.choices[0].message

        # Convert to a unified message format
        content_blocks = []
        if message.content:
            content_blocks.append({"type": "text", "text": message.content})
        for tc in message.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            content_blocks.append({
                "type": "tool_use",
                "id": tc.id,
                "name": tc.function.name,
                "input": args,
            })
        if not content_blocks:
            content_blocks.append({"type": "text", "text": ""})

        return {
            "messages":  [{"role": "assistant", "content": content_blocks}],
            "iteration": state["iteration"] + 1,
        }

    def tool_node(state: AgentState) -> dict:
        """Execute all tool calls requested by the LLM."""
        last_msg = state["messages"][-1]
        content = last_msg["content"]
        tool_results = []

        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                fn_name = block["name"]
                fn_args = dict(block["input"])

                # Inject session_id for save_note
                if fn_name == "save_note":
                    fn_args["session_id"] = state.get("session_id", "default")

                fn = TOOL_FUNCTIONS.get(fn_name)
                try:
                    result = fn(**fn_args) if fn else f"Unknown tool: {fn_name}"
                except TypeError as e:
                    result = f"Error: wrong arguments for {fn_name}: {e}"
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": str(result),
                })

        return {"messages": [{"role": "user", "content": tool_results}]}

    # ── Routing ───────────────────────────────────────────────────────────────
    def route(state: AgentState) -> str:
        if state["iteration"] >= MAX_ITERATIONS:
            return END
        last = state["messages"][-1]
        content = last.get("content", [])
        if isinstance(content, list):
            has_tools = any(
                isinstance(b, dict) and b.get("type") == "tool_use"
                for b in content
            )
            return "tools" if has_tools else END
        return END

    # ── Graph ─────────────────────────────────────────────────────────────────
    graph = StateGraph(AgentState)
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "llm")

    checkpointer = MemorySaver()
    app = graph.compile(checkpointer=checkpointer)
    return app, checkpointer


def extract_final_answer(messages: list[dict]) -> str:
    """Extract the last text-only assistant message as the final answer."""
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content", [])
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = [b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"]
            if texts:
                return "\n".join(texts)
    return "No final answer produced."


def extract_tool_calls(messages: list[dict]) -> list[dict]:
    """Extract tool call records for display in the UI."""
    calls = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for block in (msg.get("content") or []):
            if isinstance(block, dict) and block.get("type") == "tool_use":
                calls.append({
                    "tool": block["name"],
                    "input": block["input"],
                })
    return calls

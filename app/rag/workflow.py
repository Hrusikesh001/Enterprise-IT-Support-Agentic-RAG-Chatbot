import re
import logging
from typing import Literal
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, START, END
from app.core.config import get_settings
from app.rag.state import AgentState, RouteDecision, EvidenceGrade
from app.rag.vectorstore import get_retriever

logger = logging.getLogger(__name__)
settings = get_settings()

_llm = None
_web_search = None

def llm():
    global _llm
    if _llm is None:
        _llm = ChatOllama(
            model="llama3.2:latest",
            temperature=0,
            base_url="http://localhost:11434",
        )
    return _llm

def web_search_tool():
    global _web_search
    if _web_search is None:
        if not settings.tavily_api_key:
            raise RuntimeError("TAVILY_API_KEY is missing")
        _web_search = TavilySearch(
            tavily_api_key=settings.tavily_api_key,
            max_results=5,
            topic="general",
            include_answer=True,
            include_raw_content=False,
        )
    return _web_search

def add_trace(state: AgentState, message: str):
    return [*state.get("trace", []), message]

def is_greeting_or_small_talk(question: str) -> bool:
    text = question.lower().strip()

    patterns = [
        r"^(hi|hii|hello|hey|heyy)[\s!,.]*$",
        r"^(hi|hii|hello|hey)\b",
        r"^(good morning|good afternoon|good evening)\b",
        r"^(how are you|how are u|what's up|whats up)\b",
        r"^(thank you|thanks|bye|goodbye)\b",
    ]

    return any(re.search(pattern, text) for pattern in patterns)


def route_question(state: AgentState):
    question = state["question"].strip()

        # 1. Handle greetings and casual conversation first
    if is_greeting_or_small_talk(question):
        return {
            "source_used": "direct",
            "web_first": False,
            "trace": add_trace(
                state,
                "Router → DIRECT (greeting/small talk)"
            )
        }

    # Questions requiring fresh/current information
    freshness_keywords = [
        "latest",
        "current",
        "currently",
        "today",
        "right now",
        "as of now",
        "recent",
        "recently",
        "this week",
        "this month",
        "live status",
        "outage status",
        "service status",
    ]

    if any(keyword in question for keyword in freshness_keywords):
        return {
            "source_used": "web_first",
            "web_first": True,
            "trace": add_trace(
                state,
                "Router → WEB FIRST (fresh information required)"
            ),
        }

    router = llm().with_structured_output(
        RouteDecision,
        method="json_mode"
    )

    decision = router.invoke(f"""
You route messages for an enterprise IT support assistant.

Use kb for questions about company IT policies, VPN, password reset,
MFA, laptop setup, software access, security, email, devices,
troubleshooting, or technology support.

Use direct only for greetings, thanks, or casual chat.

Use kb for normal company-specific questions.
Do not use direct for technical questions.

Question: {state['question']}

Return valid JSON like {{"route":"kb"}}.
""")

    return {
        "source_used": decision.route,
        "web_first": False,
        "trace": add_trace(
            state,
            f"Router → {decision.route.upper()}"
        ),
    }


def route_after_router(state: AgentState):
    if state["source_used"] == "web_first":
        return "search_web"

    return (
        "retrieve_kb"
        if state["source_used"] == "kb"
        else "direct_answer"
    )

def retrieve_kb(state: AgentState):
    docs = get_retriever().invoke(state["current_query"])
    return {"kb_docs": docs, "trace": add_trace(state, f"Private KB retrieval → {len(docs)} chunks")}


def grade_kb(state: AgentState):
    grader = llm().with_structured_output(
        EvidenceGrade,
        method="json_mode"
    )

    context = "\n\n".join(
        f"Source: {d.metadata.get('source', 'unknown')}\n{d.page_content}"
        for d in state["kb_docs"]
    )

    prompt = f"""
You are a strict private knowledge base evidence evaluator.

Question:
{state['question']}

Private Knowledge Base:
{context}

Return good ONLY if the private knowledge base directly
and sufficiently answers the question.

Return weak if the evidence is missing, incomplete,
or does not answer the question.

Do not answer the user's question.
Do not summarize the documents.
Do not provide troubleshooting steps.

Return ONLY:
{{"grade": "good"}}

or

{{"grade": "weak"}}
"""

    try:
        result = grader.invoke(prompt)
        grade = result.grade

    except Exception:
        logger.exception("KB evidence grading failed")
        grade = "weak"

    return {
        "kb_grade": grade,
        "trace": add_trace(
            state,
            f"KB evidence grade → {grade.upper()}"
        ),
    }


def after_kb(state: AgentState) -> Literal["generate_from_kb", "search_web"]:
    return "generate_from_kb" if state["kb_grade"] == "good" else "search_web"

def search_web(state: AgentState):
    result = web_search_tool().invoke({"query": state["current_query"]})
    lines, citations = [], []
    if isinstance(result, dict):
        if result.get("answer"):
            lines.append("Search answer: " + result["answer"])
        for item in result.get("results", []):
            title, url, content = item.get("title", ""), item.get("url", ""), item.get("content", "")
            lines.append(f"Title: {title}\nURL: {url}\nContent: {content}")
            citations.append({"title": title or url, "url": url, "type": "web"})
    else:
        lines.append(str(result))
    return {
        "web_results": "\n\n".join(lines),
        "citations": citations,
        "source_used": "web",
        "trace": add_trace(state, "Web fallback → Tavily search"),
    }


def grade_web(state: AgentState):
    grader = llm().with_structured_output(
        EvidenceGrade,
        method="json_mode"
    )

    prompt = f"""
You are a strict evidence grading system.

Your task is ONLY to evaluate the provided web evidence.

Question:
{state['question']}

Web Evidence:
{state['web_results']}

Evaluate the evidence:

- good: Evidence directly answers the question and is sufficiently
  relevant and reliable.
- weak: Evidence is incomplete, irrelevant, unreliable, or insufficient.

IMPORTANT:
Do not answer the question.
Do not provide recommendations.
Do not summarize the evidence.
Do not generate mitigation steps.

Return exactly this JSON structure:

{{"grade": "good"}}

or

{{"grade": "weak"}}
"""

    try:
        result = grader.invoke(prompt)
        grade = result.grade

    except Exception:
        logger.exception("Web evidence grading failed")
        grade = "weak"

    return {
        "web_grade": grade,
        "trace": add_trace(
            state,
            f"Web evidence grade → {grade.upper()}"
        ),
    }


def after_web(state: AgentState):
    if state["web_grade"] == "good":
        return "generate_from_web"

    # Do not fall back to potentially outdated private KB
    # for questions that explicitly require current information.
    if state.get("web_first", False):
        return "insufficient"

    if state["retry_count"] < settings.max_retries:
        return "rewrite_query"

    return "insufficient"

def rewrite_query(state: AgentState):
    rewritten = llm().invoke(f"""
Rewrite this IT support question for better private knowledge retrieval and vendor web search.
Preserve intent, add useful technical keywords, do not answer, return only the query.
Question: {state['question']}
""").content.strip()
    return {
        "current_query": rewritten,
        "retry_count": state["retry_count"] + 1,
        "trace": add_trace(state, f"Query rewrite → {rewritten}"),
    }

def generate_from_kb(state: AgentState):
    context = "\n\n".join(f"[Source: {d.metadata.get('source','unknown')}]\n{d.page_content}" for d in state["kb_docs"])
    answer = llm().invoke(f"""
You are an enterprise IT support copilot. Answer ONLY from the private company KB below.
Be concise, actionable, and safe. If steps are present, present them clearly.
Do not invent policy details. Mention that the answer is based on the company's private knowledge base.
Question: {state['question']}\n\nPrivate KB:\n{context}
""").content
    citations = []
    seen = set()
    for d in state["kb_docs"]:
        src = d.metadata.get("source", "Private KB")
        if src not in seen:
            seen.add(src)
            citations.append({"title": src.split("/")[-1], "url": "", "type": "private_kb"})
    return {"answer": answer, "source_used": "private_kb", "citations": citations, "trace": add_trace(state, "Answer generation → PRIVATE KB")}

def generate_from_web(state: AgentState):
    answer = llm().invoke(f"""
You are an enterprise IT support copilot. The private company KB was insufficient.
Answer ONLY from the web evidence below. Clearly say this is external web information and may need IT validation before changing company-managed systems.
Question: {state['question']}\n\nWeb evidence:\n{state['web_results']}
""").content
    return {"answer": answer, "source_used": "web_search", "trace": add_trace(state, "Answer generation → WEB SEARCH")}

def direct_answer(state: AgentState):
    answer = llm().invoke(f"Respond briefly and naturally to: {state['question']}").content
    return {"answer": answer, "source_used": "direct", "trace": add_trace(state, "Direct response → no retrieval")}

def insufficient(state: AgentState):
    return {
        "answer": "I couldn't find enough reliable evidence in the company knowledge base or external search to answer confidently. Please contact the IT help desk or provide more details.",
        "source_used": "insufficient_evidence",
        "trace": add_trace(state, "Stopped → insufficient reliable evidence"),
    }

def build_graph():
    graph = StateGraph(AgentState)
    for name, fn in {
        "route_question": route_question,
        "retrieve_kb": retrieve_kb,
        "grade_kb": grade_kb,
        "search_web": search_web,
        "grade_web": grade_web,
        "rewrite_query": rewrite_query,
        "generate_from_kb": generate_from_kb,
        "generate_from_web": generate_from_web,
        "direct_answer": direct_answer,
        "insufficient": insufficient,
    }.items():
        graph.add_node(name, fn)

    graph.add_edge(START, "route_question")
    graph.add_conditional_edges(
    "route_question",
    route_after_router,
    {
        "retrieve_kb": "retrieve_kb",
        "direct_answer": "direct_answer",
        "search_web": "search_web",
    }
)
    graph.add_edge("retrieve_kb", "grade_kb")
    graph.add_conditional_edges("grade_kb", after_kb, {
        "generate_from_kb": "generate_from_kb", "search_web": "search_web"
    })
    graph.add_edge("search_web", "grade_web")
    graph.add_conditional_edges("grade_web", after_web, {
        "generate_from_web": "generate_from_web", "rewrite_query": "rewrite_query", "insufficient": "insufficient"
    })
    graph.add_edge("rewrite_query", "retrieve_kb")
    graph.add_edge("generate_from_kb", END)
    graph.add_edge("generate_from_web", END)
    graph.add_edge("direct_answer", END)
    graph.add_edge("insufficient", END)
    return graph.compile()

agent_graph = build_graph()

def ask(question: str):
    initial: AgentState = {
        "question": question,
        "current_query": question,
        "kb_docs": [],
        "web_results": "",
        "kb_grade": "",
        "web_grade": "",
        "answer": "",
        "source_used": "",
        "retry_count": 0,
        "trace": [],
        "citations": [],
        "web_first": False,
    }
    return agent_graph.invoke(initial)
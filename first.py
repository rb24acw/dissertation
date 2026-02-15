import os, json, time, requests
from typing import TypedDict, List, Dict, Annotated
from operator import add

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END


# Configuration
OPENROUTER_API_KEY  = os.getenv("OPENROUTER_API_KEY", "-openrouter-api-key")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL           = "deepseek/deepseek-chat"
EMBEDDING_MODEL     = "openai/text-embedding-3-small"

MAX_CYCLES          = 3
FAITHFULNESS_THRESH = 0.75

SEARCH_TOPIC        = "hallucination mitigation in large language models"


# LLM and Embeddings (via OpenRouter)
llm = ChatOpenAI(
    model=LLM_MODEL,
    temperature=0.3,
    openai_api_key=OPENROUTER_API_KEY,
    openai_api_base=OPENROUTER_BASE_URL,
    default_headers={
        "HTTP-Referer": "http://localhost",
    },
)

embeddings = OpenAIEmbeddings(
    model=EMBEDDING_MODEL,
    openai_api_key=OPENROUTER_API_KEY,
    openai_api_base=OPENROUTER_BASE_URL,
)


# Step 1: Fetch Papers from Semantic Scholar
def fetch_papers(query: str, limit: int = 20) -> List[Dict]:
    """Fetch papers with abstracts from Semantic Scholar."""
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        "query": query,
        "limit": limit,
        "fields": "paperId,title,abstract,year,authors,citationCount",
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    papers = resp.json().get("data", [])
    return [p for p in papers if p.get("abstract")]


# Step 2: Build FAISS Index
def build_vectorstore(papers: List[Dict]) -> FAISS:
    """Chunk paper abstracts and embed into FAISS."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=64)
    docs = []
    for p in papers:
        meta = {
            "paper_id": p.get("paperId", ""),
            "title":    p.get("title", ""),
            "year":     p.get("year", ""),
            "authors":  ", ".join(a["name"] for a in p.get("authors", [])[:3]),
        }
        for chunk in splitter.split_text(p["abstract"]):
            docs.append(Document(page_content=chunk, metadata=meta))

    vs = FAISS.from_documents(docs, embeddings)
    print(f"  Indexed {len(docs)} chunks from {len(papers)} papers")
    return vs


# Step 3: LangGraph State and Agents
class State(TypedDict):
    query:              str
    draft:              str
    feedback:           str
    faithfulness_score: float
    cycle:              int
    history:            Annotated[List[Dict], add]
    vectorstore:        object


def drafter(state: State) -> dict:
    """Generate or revise a literature review segment."""
    cycle = state.get("cycle", 0)

    if cycle == 0:
        prompt = HumanMessage(content=(
            f"Write a short academic literature review paragraph on:\n"
            f"{state['query']}\n\n"
            f"Include specific author names and years. "
            f"Ground every claim in real research."
        ))
    else:
        prompt = HumanMessage(content=(
            f"Revise this draft based on the feedback below. "
            f"Remove or fix any unsupported claims.\n\n"
            f"DRAFT:\n{state['draft']}\n\n"
            f"FEEDBACK:\n{state['feedback']}"
        ))

    draft = llm.invoke([prompt]).content
    print(f"\n  [Drafter] Cycle {cycle + 1} — generated {len(draft)} chars")
    return {
        "draft": draft,
        "cycle": cycle + 1,
        "history": [{"cycle": cycle + 1, "role": "drafter"}],
    }


def critic(state: State) -> dict:
    """Decompose claims, check each against FAISS evidence."""
    vs = state["vectorstore"]

    # Decompose into claims
    raw = llm.invoke([HumanMessage(content=(
        "Extract a JSON array of short factual claims from this text. "
        "Return ONLY the JSON array.\n\n" + state["draft"]
    ))]).content

    try:
        claims = json.loads(raw)
    except json.JSONDecodeError:
        claims = [l.strip("- ") for l in raw.split("\n") if l.strip()]

    # Check each claim
    supported, total = 0, len(claims)
    bad_claims = []

    for i, claim in enumerate(claims[:8]):
        docs = vs.similarity_search_with_score(claim, k=2)
        best_score = min((s for _, s in docs), default=999)
        if best_score < 1.0:
            supported += 1
        else:
            bad_claims.append(f"  - Claim {i+1}: \"{claim[:80]}...\"")

    faith = supported / total if total else 0.0
    print(f"  [Critic]  {supported}/{total} claims supported — "
          f"faithfulness = {faith:.2f}")

    if bad_claims:
        feedback = (f"{len(bad_claims)} claims lack evidence:\n"
                    + "\n".join(bad_claims))
    else:
        feedback = "All claims are supported."

    return {
        "faithfulness_score": faith,
        "feedback": feedback,
        "history": [{"cycle": state["cycle"], "role": "critic",
                      "faithfulness": faith}],
    }


def route(state: State) -> str:
    if state["faithfulness_score"] >= FAITHFULNESS_THRESH:
        return "done"
    if state["cycle"] >= MAX_CYCLES:
        return "done"
    return "revise"


# Step 4: Build and Run the Graph
def build_graph():
    g = StateGraph(State)
    g.add_node("drafter", drafter)
    g.add_node("critic", critic)
    g.set_entry_point("drafter")
    g.add_edge("drafter", "critic")
    g.add_conditional_edges("critic", route,
                            {"revise": "drafter", "done": END})
    return g.compile()


# Main
if __name__ == "__main__":
    print("=" * 60)
    print("Self-Correcting Agentic Literature Review")
    print("=" * 60)

    # 1. Fetch
    print(f"\n[1] Fetching papers for: \"{SEARCH_TOPIC}\"")
    papers = fetch_papers(SEARCH_TOPIC)
    print(f"  Found {len(papers)} papers with abstracts")

    # 2. Index
    print("\n[2] Building FAISS vector store...")
    vs = build_vectorstore(papers)

    # 3. Run agentic loop
    print("\n[3] Running Drafter ↔ Critic loop...")
    app = build_graph()
    result = app.invoke({
        "query": SEARCH_TOPIC,
        "draft": "",
        "feedback": "",
        "faithfulness_score": 0.0,
        "cycle": 0,
        "history": [],
        "vectorstore": vs,
    })

    # 4. Output
    print("\n" + "=" * 60)
    print("FINAL OUTPUT")
    print("=" * 60)
    print(f"Cycles used : {result['cycle']}")
    print(f"Faithfulness: {result['faithfulness_score']:.2f}")
    print("-" * 60)
    print(result["draft"])
    print("-" * 60)
    print("\nCycle log:")
    for h in result["history"]:
        print(f"  {h}")

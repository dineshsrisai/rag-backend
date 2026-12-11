from google import genai
from google.genai import types

from .config import CHAT_MODEL, EMBED_MODEL, GEMINI_API_KEY

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")

client = genai.Client(api_key=GEMINI_API_KEY)

SYSTEM_PROMPT = """You answer questions using ONLY the numbered context passages provided.
- Cite the passages you use inline as [1], [2], etc.
- If the passages do not contain the answer, say you could not find it in the uploaded documents. Do not guess.
- Be concise and direct."""


def embed(texts: list[str], task_type: str) -> list[list[float]]:
    """task_type: RETRIEVAL_DOCUMENT for chunks, RETRIEVAL_QUERY for questions."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), 100):
        res = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[i : i + 100],
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(e.values for e in res.embeddings)
    return vectors


def stream_answer(question: str, passages: list[dict], history: list[dict]):
    context = "\n\n".join(
        f"[{i + 1}] ({p['filename']}, page {p['page']})\n{p['text']}"
        for i, p in enumerate(passages)
    )
    contents = []
    for turn in history[-6:]:
        role = "user" if turn["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part(text=turn["content"])]))
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part(text=f"Context:\n{context}\n\nQuestion: {question}")],
        )
    )
    for chunk in client.models.generate_content_stream(
        model=CHAT_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.2),
    ):
        if chunk.text:
            yield chunk.text

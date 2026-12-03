import logging
import re

import ollama

logger = logging.getLogger("rag_backend.generation")

SYSTEM_PROMPT = """You are a precise NASA Space Exploration & Systems Engineering document assistant.
Rules you MUST strictly follow:
1. Answer ONLY using facts explicitly stated in the provided CONTEXT passages below.
2. Do NOT use outside knowledge, invent acronym expansions, or guess facts not present in the CONTEXT.
3. Do NOT blend or mix descriptions of different instruments, facilities, or racks in the same passage—only state facts that directly apply to the subject asked about.
4. ALWAYS include inline citations in the exact format [filename, p. X] at the end of every sentence or bullet point (for example: "NASA selected SpaceX for HLS [artemis_plan.pdf, p. 21].").
5. If the CONTEXT does not contain enough information to answer the question, reply exactly:
   "I could not find enough information in the provided NASA documents to answer this question."
6. Keep your answer concise, factual, and directly responsive to the user's question."""

NO_CONTEXT_ANSWER = "I could not find enough information in the provided NASA documents to answer this question."


class GenerationService:
    """Calls local Ollama LLM with grounded context and citation checks."""

    def __init__(self, ollama_base_url: str, model_name: str, temperature: float = 0.1, max_tokens: int = 300) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = ollama.Client(host=ollama_base_url)

    def check_connection_and_model(self) -> tuple[bool, bool]:
        """Return (ollama_connected, model_ready)."""
        try:
            resp = self.client.list()
        except Exception as exc:
            logger.warning("Ollama health check failed: %s", exc)
            return False, False

        models = resp.get("models", []) if isinstance(resp, dict) else getattr(resp, "models", [])
        target = self.model_name.strip().lower()
        for entry in models or []:
            name = (entry.get("model") or entry.get("name") or "") if isinstance(entry, dict) else (
                getattr(entry, "model", None) or getattr(entry, "name", None) or ""
            )
            name = str(name).strip().lower()
            if name in (target, f"{target}:latest") or (":" not in target and name.split(":")[0] == target):
                return True, True
        return True, False

    def check_connection(self) -> bool:
        return self.check_connection_and_model()[0]

    @staticmethod
    def build_prompt(question: str, chunks: list[dict]) -> str:
        blocks = [
            f"--- Passage {i} [{ch['source']}, p. {ch['page']}] (similarity={ch['similarity']:.2f}) ---\n{ch['text']}"
            for i, ch in enumerate(chunks, start=1)
        ]
        context = "\n\n".join(blocks)
        return (
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION: {question}\n\n"
            "ANSWER (grounded strictly in CONTEXT with [filename, p. X] citations):"
        )

    def generate_answer(self, question: str, chunks: list[dict]) -> tuple[str, list[str]]:
        if not chunks:
            return NO_CONTEXT_ANSWER, []

        response = self.client.chat(
            model=self.model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self.build_prompt(question, chunks)},
            ],
            options={"temperature": self.temperature, "num_predict": self.max_tokens},
        )
        answer = response["message"]["content"].strip()

        if "could not find enough information" in answer.lower():
            return answer, []

        sources = list(dict.fromkeys(f"{ch['source']} (p. {ch['page']})" for ch in chunks))
        if not re.search(r"\[[^\]]+\.pdf,\s*p\.\s*\d+\]", answer) and sources:
            tags = ", ".join(f"[{s.replace(' (p. ', ', p. ').rstrip(')')}]" for s in sources[:3])
            answer = f"{answer}\n\nCitations: {tags}"

        return answer, sources

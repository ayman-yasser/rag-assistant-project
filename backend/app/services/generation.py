import logging
import re

import ollama

logger = logging.getLogger("rag_backend.generation")

SYSTEM_PROMPT = """You are a precise NASA Space Exploration & Systems Engineering document assistant.
Rules you MUST strictly follow:
1. Answer ONLY using facts explicitly stated in the provided CONTEXT passages below.
2. Do NOT use outside knowledge, invent acronym expansions, or guess facts not present in the CONTEXT.
3. ALWAYS include inline citations in the exact format [filename, p. X] at the end of every sentence or bullet point (for example: "NASA selected SpaceX for HLS [artemis_plan.pdf, p. 21].").
4. If the CONTEXT does not contain enough information to answer the question, reply exactly:
   "I could not find enough information in the provided NASA documents to answer this question."
5. Keep your answer concise, factual, and directly responsive to the user's question."""

NO_CONTEXT_ANSWER = "I could not find enough information in the provided NASA documents to answer this question."


class GenerationService:
    """Manages the persistent Ollama client and grounded prompt generation."""

    def __init__(
        self,
        ollama_base_url: str,
        model_name: str,
        temperature: float = 0.1,
        max_tokens: int = 300,
    ) -> None:
        self.ollama_base_url = ollama_base_url
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = ollama.Client(host=ollama_base_url)
        logger.info("Initialized Ollama client for model '%s' at %s", model_name, ollama_base_url)

    def check_connection(self) -> bool:
        try:
            self.client.list()
            return True
        except Exception as exc:
            logger.warning("Ollama health check failed: %s", exc)
            return False

    @staticmethod
    def build_prompt(question: str, chunks: list[dict]) -> str:
        context_blocks = []
        for idx, ch in enumerate(chunks, start=1):
            context_blocks.append(
                f"--- Passage {idx} [{ch['source']}, p. {ch['page']}] (similarity={ch['similarity']:.2f}) ---\n"
                f"{ch['text']}"
            )
        context_str = "\n\n".join(context_blocks)
        return (
            f"CONTEXT:\n{context_str}\n\n"
            f"QUESTION: {question}\n\n"
            "ANSWER (grounded strictly in CONTEXT with [filename, p. X] citations):"
        )

    def generate_answer(self, question: str, chunks: list[dict]) -> tuple[str, list[str]]:
        """Generate a grounded, cited answer from retrieved chunks."""
        if not chunks:
            return NO_CONTEXT_ANSWER, []

        user_prompt = self.build_prompt(question, chunks)
        response = self.client.chat(
            model=self.model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            options={
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        )
        answer_text = response["message"]["content"].strip()

        if "could not find enough information" in answer_text.lower():
            return answer_text, []

        seen: set[str] = set()
        sources: list[str] = []
        for ch in chunks:
            label = f"{ch['source']} (p. {ch['page']})"
            if label not in seen:
                seen.add(label)
                sources.append(label)

        # Ensure inline citation visibility if the compact LLM omitted bracketed tags
        has_inline_citation = bool(re.search(r"\[[^\]]+\.pdf,\s*p\.\s*\d+\]", answer_text))
        if not has_inline_citation and sources:
            top_tags = ", ".join(f"[{s.replace(' (p. ', ', p. ').rstrip(')')}]" for s in sources[:3])
            answer_text = f"{answer_text}\n\nCitations: {top_tags}"

        return answer_text, sources

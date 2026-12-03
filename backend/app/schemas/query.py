from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)

    @field_validator("question")
    @classmethod
    def clean_question(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("Question must be at least 3 characters.")
        return cleaned


class QueryResponse(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    vector_store_chunks: int
    embedding_model: str
    ollama_model: str
    ollama_connected: bool
    ollama_model_ready: bool = False
    documents: list[str] = Field(default_factory=list)

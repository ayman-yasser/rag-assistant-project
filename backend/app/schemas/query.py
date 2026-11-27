from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="User question to answer using the NASA document corpus.",
        examples=["Which three U.S. companies did NASA select for the Artemis Human Landing System (HLS)?"],
    )

    @field_validator("question")
    @classmethod
    def strip_and_validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("Question must contain at least 3 non-whitespace characters.")
        return cleaned


class QueryResponse(BaseModel):
    answer: str = Field(..., description="Grounded answer generated from retrieved document chunks.")
    sources: list[str] = Field(
        default_factory=list,
        description="Cited document filenames and page numbers used to ground the answer.",
    )


class HealthResponse(BaseModel):
    status: str = Field(..., description="Service health status.")
    vector_store_chunks: int = Field(..., description="Number of indexed chunks loaded from disk.")
    embedding_model: str = Field(..., description="Loaded sentence-transformer model name.")
    ollama_model: str = Field(..., description="Configured local Ollama model.")
    ollama_connected: bool = Field(..., description="Whether the local Ollama server is reachable.")

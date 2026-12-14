from pydantic import BaseModel, Field, model_validator
from typing import List
from enum import Enum
import uuid


class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int

    @model_validator(mode='after')
    def validate_chunk_size(self) -> "MinimalSource":
        if self.first_character_index < 0:
            raise ValueError("first_character_index must be >= 0")
        if self.last_character_index < self.first_character_index:
            raise ValueError("last_character_index < first_character_index")
        if self.last_character_index - self.first_character_index > 2000:
            raise ValueError("source wider than 2000 characters")
        return self


class UnansweredQuestion(BaseModel):
    question_id: str = Field(default_factory=lambda:
                             str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    answer: str


class StudentSearchResults(BaseModel):
    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    search_results: List[MinimalAnswer]
    k: int


class Kind(Enum):
    CODE = "code"
    DOC = "doc"


class Chunk(BaseModel):
    file_path: str
    start: int
    end: int
    kind: Kind
    title: str = ""

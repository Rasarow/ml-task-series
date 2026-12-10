from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .summarization import SummaryInputError, load_model, summarize


class SummaryRequest(BaseModel):
    text: str
    max_new_tokens: int = Field(default=64, ge=16, le=256)


class SummaryResponse(BaseModel):
    summary: str
    model: str
    revision: str
    input_tokens: int
    generated_tokens: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(title="Task 1 Summarization API", lifespan=lifespan)


@app.post("/summarize", response_model=SummaryResponse)
def create_summary(request: SummaryRequest) -> SummaryResponse:
    try:
        result = summarize(request.text, request.max_new_tokens)
    except SummaryInputError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return SummaryResponse.model_validate(result)

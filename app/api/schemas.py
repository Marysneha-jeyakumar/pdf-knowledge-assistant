from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)


class ChatRequest(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )

    action: Literal[
        "ask",
        "resume",
        "recover"
    ] = "ask"

    text: str | None = Field(
        default=None,
        max_length=4000
    )

    @model_validator(mode="after")
    def validate_action(self):

        if self.action in ["ask", "resume"]:

            if not self.text:
                raise ValueError(
                    "Text is required for this action."
                )

        if self.action == "recover":

            if self.text is not None:
                raise ValueError(
                    "Recovery does not require text."
                )

        return self


class Source(BaseModel):

    file_name: str

    page: int | None = None


class ChatResponse(BaseModel):

    conversation_id: str

    status: Literal["completed", "paused"]

    answer: str | None = None

    sources: list[Source] = Field(
        default_factory=list
    )

    evidence_verified: bool = False

    interrupts: list[dict] = Field(
        default_factory=list
    )

    metrics: dict = Field(
        default_factory=dict
    )

    llm_provider: str
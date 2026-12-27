"""The JSON contract of the annotation routes: request and response models, shared by the HTTP API
and ``lince disambiguate``."""

from __future__ import annotations

from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    ModelWrapValidatorHandler,
    PrivateAttr,
    StrictInt,
    model_validator,
)

from lince.serving.limits import mention_cap


class MentionOffsets(BaseModel):
    """Code point offsets into ``text``, end exclusive. Unknown keys are refused, so optional
    fields can be added later on purpose."""

    model_config = ConfigDict(extra="forbid")
    start: StrictInt
    end: StrictInt


class DisambiguateIn(BaseModel):
    """``mentions`` is required: ``[]`` is a document without mentions."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"text": "Santos venceu o Palmeiras.", "mentions": [{"start": 0, "end": 6}]}
            ]
        }
    )
    text: str
    mentions: list[MentionOffsets]
    _over_cap: int | None = PrivateAttr(None)

    @model_validator(mode="wrap")
    @classmethod
    def _count_mentions(cls, data: Any, handler: ModelWrapValidatorHandler) -> DisambiguateIn:
        """A list over LINCE_MAX_MENTIONS is counted, not parsed: the 16 MiB body cap alone
        admits about 700k mention objects."""
        cap = mention_cap.get()
        raw = data.get("mentions") if isinstance(data, dict) else None
        if cap is None or not isinstance(raw, list) or len(raw) <= cap:
            return handler(data)
        body = handler({**data, "mentions": []})
        body._over_cap = len(raw)
        return body

    @property
    def mentions_over_cap(self) -> int | None:
        return self._over_cap


class BatchDocIn(DisambiguateIn):
    id: str | None = None  # echoed in the result; default: the position in the list


class BatchIn(BaseModel):
    documents: list[BatchDocIn]


class EntityOut(BaseModel):
    start: int
    end: int
    surface: str  # text[start:end]
    entity: str | None  # the linked URI; None is NIL
    score: float


class DisambiguateOut(BaseModel):
    kb_version: int
    entities: list[EntityOut]  # one per mention, in the request's order


class DocOut(DisambiguateOut):
    id: str


class DocErrorDetail(BaseModel):
    status: int  # what /disambiguate would have answered for this document alone
    detail: str


class DocError(BaseModel):
    id: str
    error: DocErrorDetail


class BatchOut(BaseModel):
    kb_version: int  # one version for the whole batch
    results: list[DocOut | DocError]  # in input order


BATCH_OPENAPI: dict[str, Any] = {
    "response_model": BatchOut,
    "responses": {
        413: {
            "description": "over LINCE_BATCH_MAX_DOCS, LINCE_BATCH_MAX_CHARS or LINCE_MAX_REQUEST_BYTES"
        }
    },
}


def request_order(body: DisambiguateIn, entities: list[dict]) -> list[dict]:
    """``entities`` (text order, as engines link) in the order of the request's mentions."""
    at = {(e["start"], e["end"]): e for e in entities}
    return [at[(m.start, m.end)] for m in body.mentions]

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")



class HazardKnowledgeSource(Contract):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    url: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    section: str = Field(min_length=1)


class HazardTypeExplanation(Contract):
    risk_type: str = Field(min_length=1)
    type_id: str | None = None
    description: str = Field(min_length=1)
    found: bool
    sources: list[HazardKnowledgeSource] = Field(default_factory=list)
    scope: Literal["type_meaning"] = "type_meaning"
    generation_status: Literal["retrieved", "generated", "not_found", "unavailable", "failed"] = "retrieved"
    generation_model: str | None = None
    trace_id: str | None = None
    cache_hit: bool = False
    retrieved_definition: str | None = None
    knowledge_version: str | None = None

    @model_validator(mode="after")
    def generated_explanation_has_provenance(self):
        if self.generation_status == "generated" and not (
            self.found and self.type_id and self.sources and self.trace_id
            and self.generation_model and self.retrieved_definition and self.knowledge_version
        ):
            raise ValueError("Generated type explanations require retrieval and generation provenance")
        return self

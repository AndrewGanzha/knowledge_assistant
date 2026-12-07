from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DocumentMetadata:
    source_type: str
    allowed_groups: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.source_type.strip():
            raise ValueError("source_type не должен быть пустым")
        if any(not group.strip() for group in self.allowed_groups):
            raise ValueError("allowed_groups не должен содержать пустые группы")


@dataclass(frozen=True, slots=True)
class AccessContext:
    groups: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if any(not group.strip() for group in self.groups):
            raise ValueError("groups не должен содержать пустые группы")
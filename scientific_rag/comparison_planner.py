"""Keep parallel paper streams independent and align dimensions for diagnosis."""
from .question_planner import DIMENSION_PATTERNS


def retrieve(lookup, plan, *, feedback_query=None):
    scopes = plan.versions or (None,)
    streams = []
    for version in scopes:
        hits = list(lookup(feedback_query or plan.question, version))
        if version and any(hit["version_id"] != version for hit in hits):
            raise ValueError("Retrieval returned evidence from an unexpected paper version")
        streams.append(hits)
    return streams


def align(plan, registry, extraction):
    dimensions = plan.dimensions or tuple(DIMENSION_PATTERNS)
    matrix = {}
    for version in plan.versions:
        matrix[version] = {dimension: [
            entry["citation_id"] for entry, fact in zip(registry, extraction, strict=True)
            if fact["source_version"] == version and dimension in fact["property"]
        ] for dimension in dimensions}
    return {"dimensions": matrix,
            "missing_dimensions": {version: [key for key, ids in values.items() if not ids]
                                   for version, values in matrix.items()},
            "direct_performance_comparison": "requires_verified_matching_noise_setup_and_metric"}

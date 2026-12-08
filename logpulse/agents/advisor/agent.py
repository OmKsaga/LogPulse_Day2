"""Monitoring node for evidence-backed recommendations."""
from __future__ import annotations

import json

from logpulse.agents.advisor.citations import validate_answer
from logpulse.agents.advisor.prompts import RECOMMEND_SYSTEM, RecommendationText, evidence_packet
from logpulse.agents.advisor.recommend import recommend_for_state
from logpulse.agents.advisor.safety import sanitize_recommendation
from logpulse.contracts import CorrelatedIncident, PipelineState, Prediction, Recommendation
from logpulse.llm.client import complete_json


def enrich_with_llm(
    rec: Recommendation, incident: CorrelatedIncident | None, prediction: Prediction | None,
) -> Recommendation:
    if rec.blocked or not rec.evidence:
        return rec
    prompt = json.dumps({
        "rationale": rec.rationale,
        "expected_impact": rec.expected_impact,
        "incident_id": incident.incident_id if incident else None,
        "prediction_id": prediction.prediction_id if prediction else None,
        "evidence": evidence_packet(rec.evidence),
    }, ensure_ascii=False)
    result = complete_json(prompt, RecommendationText, system=RECOMMEND_SYSTEM)
    if result is None:
        return rec
    known_ids = {ref.event_id for ref in rec.evidence}
    rationale, cited, _ = validate_answer(result.rationale, known_ids)
    if not cited:
        return rec
    impact, impact_cited, _ = validate_answer(result.expected_impact, known_ids)
    candidate = sanitize_recommendation(rec.model_copy(update={
        "rationale": rationale,
        "expected_impact": impact if impact_cited else rec.expected_impact,
    }))
    return rec if candidate.blocked else candidate


def advisor_recommend(state: PipelineState) -> dict:
    """Enrich up to five generated recommendations and return the graph update."""
    incidents = {item.incident_id: item for item in state.get("incidents", [])}
    predictions = {item.prediction_id: item for item in state.get("predictions", [])}
    recommendations = []
    for rec in recommend_for_state(state)[:5]:
        prediction = predictions.get(rec.target_id)
        incident = incidents.get(prediction.incident_id) if prediction else incidents.get(rec.target_id)
        recommendations.append(enrich_with_llm(rec, incident, prediction))
    return {"recommendations": recommendations}

"""Rule-based safety audit check recommendation library for ConflictLens.

Strictly deterministic and grounded in detected candidate conflict patterns.
No unrestricted generative AI claims and no promises of crash reduction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence

from config import ANIMAL_CLASSES, AUDIT_LABEL, PEDESTRIAN_CLASSES, TWO_WHEELER_CLASSES


@dataclass
class AuditRecommendation:
    """A structured engineering audit prompt tied to observed conflict patterns."""

    rule_id: str
    category: str
    priority: str  # "High Review Priority" | "Moderate Review Priority" | "Routine Check"
    trigger_summary: str
    supporting_event_count: int
    audit_checks: List[str]
    label: str = AUDIT_LABEL

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def generate_audit_recommendations(
    events: Sequence[Dict[str, Any]],
    zone_passages: int = 0,
) -> List[AuditRecommendation]:
    """Generate rule-based safety-audit checks from candidate conflict patterns."""
    if not events:
        return [
            AuditRecommendation(
                rule_id="DATA-NONE-01",
                category="No-Event Verification",
                priority="Routine Check",
                trigger_summary="No conflict candidates met the configured screening criteria in this session.",
                supporting_event_count=0,
                audit_checks=[
                    "Verify that the conflict zone covers the actual intersection area of interest.",
                    "Review the uploaded recording for stable camera position, glare, occlusion, and adequate resolution.",
                    "Repeat analysis across peak and off-peak periods before concluding that no conflicts occurred.",
                    "Treat zero candidates as a screening result, not evidence that the intersection is safe.",
                ],
            ),
            AuditRecommendation(
                rule_id="MON-01",
                category="Monitoring & Data Quality",
                priority="Routine Check",
                trigger_summary=f"The session recorded {zone_passages} detected zone passage(s).",
                supporting_event_count=zone_passages,
                audit_checks=[
                    "Confirm the PET threshold and confidence threshold match the site-specific review requirements.",
                    "Inspect the annotated video for missed road users, false detections, and tracking ID switches.",
                    "Maintain a written human-verification record for every engineering recommendation.",
                ],
            ),
        ]

    recommendations: List[AuditRecommendation] = []

    ped_vehicle = [
        e
        for e in events
        if e.get("involves_pedestrian")
        and (e.get("class_first") not in PEDESTRIAN_CLASSES or e.get("class_second") not in PEDESTRIAN_CLASSES)
    ]
    if ped_vehicle:
        overlap_n = sum(1 for e in ped_vehicle if e.get("is_overlap"))
        priority = "High Review Priority" if (len(ped_vehicle) >= 3 or overlap_n >= 1) else "Moderate Review Priority"
        recommendations.append(
            AuditRecommendation(
                rule_id="PED-VEH-01",
                category="Pedestrian–Vehicle Interactions",
                priority=priority,
                trigger_summary=(
                    f"{len(ped_vehicle)} potential pedestrian–vehicle conflict candidate(s) detected "
                    f"({overlap_n} simultaneous occupancy). Verify events visually before drawing conclusions."
                ),
                supporting_event_count=len(ped_vehicle),
                audit_checks=[
                    "Review pedestrian crossing visibility (lighting, striping contrast, and parked-vehicle obstruction).",
                    "Review availability, placement, and continuity of safe crossing facilities and kerb ramps.",
                    "Investigate sight-distance limitations between approaching drivers/riders and kerbside pedestrians.",
                    "Review pedestrian refuge island provisions on wide or multi-lane carriageways.",
                    "Examine signal phase timing and pedestrian green/clearance intervals, if signalised.",
                ],
            )
        )

    moto_vehicle = [
        e
        for e in events
        if any(str(e.get(key, "")).lower() in {"motorcycle", "bike"} for key in ("class_first", "class_second"))
        and not e.get("involves_pedestrian")
    ]
    if moto_vehicle:
        overlap_n = sum(1 for e in moto_vehicle if e.get("is_overlap"))
        priority = "High Review Priority" if (len(moto_vehicle) >= 3 or overlap_n >= 1) else "Moderate Review Priority"
        recommendations.append(
            AuditRecommendation(
                rule_id="TW-VEH-01",
                category="Motorcycle–Vehicle Interactions",
                priority=priority,
                trigger_summary=(
                    f"{len(moto_vehicle)} potential motorcycle–vehicle conflict candidate(s) detected "
                    f"({overlap_n} simultaneous occupancy). Human verification required."
                ),
                supporting_event_count=len(moto_vehicle),
                audit_checks=[
                    "Investigate conflicting turning movements and weaving behaviour in the intersection mouth.",
                    "Review intersection geometry, kerb radii, and approach alignment.",
                    "Review vehicle speed management measures (approach markings, rumble strips, speed humps where appropriate).",
                    "Investigate visibility, signage, and lane-marking arrangements for mixed two-wheeler traffic.",
                    "Check road-surface condition (potholes, gravel, waterlogging) that can cause sudden swerving.",
                ],
            )
        )

    bicycle_events = [
        e
        for e in events
        if any(str(e.get(key, "")).lower() in {"bicycle", "cycle"} for key in ("class_first", "class_second"))
    ]
    if bicycle_events:
        recommendations.append(
            AuditRecommendation(
                rule_id="CYC-VEH-01",
                category="Bicycle–Road-User Interactions",
                priority="Moderate Review Priority",
                trigger_summary=(
                    f"{len(bicycle_events)} potential bicycle-involved conflict candidate(s) detected."
                ),
                supporting_event_count=len(bicycle_events),
                audit_checks=[
                    "Review shoulder width and continuity for slow-moving cyclists.",
                    "Assess speed differential between cyclists and motorised vehicles during peak hours.",
                    "Check whether roadside obstructions or parked vehicles force cyclists into fast traffic lanes.",
                ],
            )
        )

    turning_events = [e for e in events if str(e.get("movement_type", "")).lower() == "turning"]
    if len(turning_events) >= 2:
        recommendations.append(
            AuditRecommendation(
                rule_id="TURN-01",
                category="Repeated Turning Interactions",
                priority="High Review Priority" if len(turning_events) >= 4 else "Moderate Review Priority",
                trigger_summary=(
                    f"{len(turning_events)} candidate(s) exhibited turning trajectory patterns in image coordinates."
                ),
                supporting_event_count=len(turning_events),
                audit_checks=[
                    "Review turning paths and swept-path overlap between right/left-turning vehicles and straight traffic.",
                    "Examine sight-distance restrictions (foliage, hoardings, utility poles, stacked stalls) on corners.",
                    "Review channelisation, stop-line setback, and directional signage clarity.",
                    "Consider dedicated turning pockets or protected signal phases during peak periods if warranted by full engineering study.",
                ],
            )
        )

    crossing_events = [e for e in events if str(e.get("movement_type", "")).lower() == "crossing"]
    if len(crossing_events) >= 2:
        recommendations.append(
            AuditRecommendation(
                rule_id="CROSS-01",
                category="Repeated Crossing Interactions",
                priority="Moderate Review Priority",
                trigger_summary=(
                    f"{len(crossing_events)} candidate(s) showed perpendicular/crossing trajectory patterns."
                ),
                supporting_event_count=len(crossing_events),
                audit_checks=[
                    "Review sight triangles on both conflicting approaches.",
                    "Verify yield/stop signage visibility, road markings, and intersection control compliance.",
                    "Evaluate approach lighting and night-time conspicuity of the crossing zone.",
                ],
            )
        )

    animal_events = [
        e
        for e in events
        if e.get("involves_animal")
        or str(e.get("class_first", "")).lower() in ANIMAL_CLASSES
        or str(e.get("class_second", "")).lower() in ANIMAL_CLASSES
    ]
    if animal_events:
        recommendations.append(
            AuditRecommendation(
                rule_id="ANM-01",
                category="Animal–Vehicle Interactions",
                priority="Moderate Review Priority",
                trigger_summary=(
                    f"{len(animal_events)} potential animal-involved interaction candidate(s) detected."
                ),
                supporting_event_count=len(animal_events),
                audit_checks=[
                    "Inspect roadside attractants (open waste bins, market stalls) near the conflict zone.",
                    "Check street lighting adequacy for early detection of stray animals on the carriageway.",
                    "Review local signage and coordination with municipal animal-control authorities where appropriate.",
                ],
            )
        )

    heavy_events = [
        e
        for e in events
        if str(e.get("class_first", "")).lower() in {"bus", "truck", "lorry", "tempo"}
        or str(e.get("class_second", "")).lower() in {"bus", "truck", "lorry", "tempo"}
    ]
    if heavy_events:
        recommendations.append(
            AuditRecommendation(
                rule_id="HVY-01",
                category="Heavy Vehicle Blind-Spot & Turning Audit",
                priority="High Review Priority" if any(e.get("involves_pedestrian") or e.get("involves_two_wheeler") for e in heavy_events) else "Moderate Review Priority",
                trigger_summary=(
                    f"{len(heavy_events)} candidate(s) involved buses, lorries, or tempos interacting inside the zone."
                ),
                supporting_event_count=len(heavy_events),
                audit_checks=[
                    "Review heavy-vehicle turning clearance and blind-spot risk areas near vulnerable road users.",
                    "Examine bus-stop placement relative to pedestrian crossings and intersection conflict zones.",
                    "Check loading/unloading encroachment affecting visibility around corners.",
                ],
            )
        )

    low_conf_ratio = sum(1 for e in events if e.get("is_low_confidence")) / len(events)
    if low_conf_ratio >= 0.35 or zone_passages < 15:
        recommendations.append(
            AuditRecommendation(
                rule_id="DATA-01",
                category="Data Quality & Camera Setup Check",
                priority="Routine Check",
                trigger_summary=(
                    f"Low-confidence share: {low_conf_ratio * 100:.0f}% of candidates; "
                    f"observed zone passages: {zone_passages}."
                ),
                supporting_event_count=sum(1 for e in events if e.get("is_low_confidence")),
                audit_checks=[
                    "Verify camera mounting height, angle, and lens cleanliness to reduce occlusion.",
                    "Collect longer observation windows across peak and off-peak periods before engineering decisions.",
                    "Manually audit low-confidence candidates to filter false positives and tracker ID switches.",
                ],
            )
        )

    # Sort High -> Moderate -> Routine, then by supporting event count desc
    order = {"High Review Priority": 0, "Moderate Review Priority": 1, "Routine Check": 2}
    recommendations.sort(key=lambda r: (order.get(r.priority, 3), -r.supporting_event_count))
    return recommendations

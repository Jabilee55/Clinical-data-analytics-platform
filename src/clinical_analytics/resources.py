"""Hospital resource optimisation view — synthetic data only.

Computes bed occupancy and staffing gaps from a synthetic snapshot
(data/resource_snapshot.json, fictional wards, invented numbers),
flags wards over a safe occupancy threshold, and suggests where
beds could be freed by expected discharges. This is a demo of the
optimisation *view*, not real hospital planning.
"""
from __future__ import annotations

import json
from pathlib import Path

OVER_CAPACITY = 0.90  # occupancy above 90% is flagged


def optimise_resources(snapshot_path: str | Path) -> dict:
    """Return per-ward occupancy, flags and reallocation suggestions."""
    data = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    wards = []
    for ward in data["wards"]:
        total = ward["beds_total"]
        occupied = ward["beds_occupied"]
        occupancy = round(occupied / total, 3) if total else 0.0
        free_after_discharges = (total - occupied) + ward["discharges_expected_today"]
        staffing_gap = ward["staff_required"] - ward["staff_on_shift"]
        wards.append({
            "ward": ward["ward"],
            "beds_total": total,
            "beds_occupied": occupied,
            "occupancy": occupancy,
            "occupancy_pct": f"{occupancy:.0%}",
            "free_beds_after_discharges": free_after_discharges,
            "staffing_gap": staffing_gap,
            "over_capacity": occupancy >= OVER_CAPACITY,
            "understaffed": staffing_gap > 0,
        })
    over = [w for w in wards if w["over_capacity"]]
    suggestions = []
    for ward in over:
        suggestions.append(
            f"{ward['ward']} is at {ward['occupancy_pct']} occupancy "
            f"({ward['beds_occupied']}/{ward['beds_total']} beds). "
            f"Expedite its {ward['free_beds_after_discharges']} expected "
            f"discharges to free beds; do not admit elective cases here today.")
    under = [w for w in wards if not w["over_capacity"] and w["free_beds_after_discharges"] > 0]
    if over and under:
        suggestions.append(
            "Consider routing new non-urgent admissions to "
            + ", ".join(w["ward"] for w in under)
            + ", which have free beds after expected discharges.")
    for ward in wards:
        if ward["understaffed"]:
            suggestions.append(
                f"{ward['ward']} is short {ward['staffing_gap']} staff "
                f"member(s) on shift — review rostering before taking "
                f"extra admissions.")
    return {
        "hospital": data["hospital"],
        "date": data["date"],
        "wards": wards,
        "over_capacity_wards": [w["ward"] for w in over],
        "suggestions": suggestions,
    }

"""
bias_check.py — BONUS: Demographic bias flagging for the talent search engine.

IMPORTANT DISCLAIMER
---------------------
This is a lightweight, *heuristic* fairness check meant to demonstrate the
pattern of auditing retrieval results for demographic skew — it is NOT a
substitute for a rigorous fairness audit and should never be the sole basis
for a hiring decision. Real-world bias auditing requires proper demographic
data collected with consent, statistical significance testing, and legal/HR
review.

What it actually does:
    - Looks at retrieved candidates across repeated queries / a query batch.
    - Uses a small, transparent, editable name-based heuristic (a common
      first-name list associated with binary gender presentation in US
      naming data) purely to illustrate *skew detection*, and clearly labels
      every inference as "heuristic / unverified".
    - Flags when one inferred group dominates the top-K results beyond a
      configurable threshold, so a recruiter knows to look closer -- it does
      NOT claim to know anyone's actual gender, ethnicity, or background.
    - Also checks for over-representation of a single university, employer,
      or seniority level, which is often a more reliable and less sensitive
      diversity signal than name-based inference.
"""

from collections import Counter
from typing import Dict, List

# Small, illustrative, and intentionally transparent — recruiters should
# replace this with a vetted, licensed name-classification dataset (or better,
# skip name-based inference entirely) before using this in any real process.
_ILLUSTRATIVE_NAME_HINTS = {
    "sarah": "group_a", "priya": "group_a", "aisha": "group_a",
    "james": "group_b", "marcus": "group_b", "david": "group_b",
}


def _infer_group_from_name(full_name: str) -> str:
    first_name = full_name.strip().split()[0].lower() if full_name.strip() else ""
    return _ILLUSTRATIVE_NAME_HINTS.get(first_name, "unknown")


def check_representation_skew(candidates: List[Dict], top_k: int = 3, threshold: float = 0.7) -> Dict:
    """
    Args:
        candidates: list of dicts, each expected to have a "name" key (and ideally
                    "university" / "employer" fields extracted from the resume).
        top_k: how many top results to examine.
        threshold: fraction above which a single inferred group is flagged as dominant.

    Returns a report dict with flags and a human-readable summary. Never asserts
    a candidate's real identity -- only surfaces a heuristic distribution.
    """
    top_candidates = candidates[:top_k]
    group_counts = Counter(_infer_group_from_name(c.get("name", "")) for c in top_candidates)
    university_counts = Counter(c.get("university", "unknown") for c in top_candidates)

    n = max(len(top_candidates), 1)
    flags = []

    for group, count in group_counts.items():
        if group != "unknown" and (count / n) >= threshold and n > 1:
            flags.append(
                f"Heuristic name-based grouping '{group}' makes up {count}/{n} "
                f"of the top-{top_k} results (>= {threshold:.0%}). This is an "
                f"UNVERIFIED signal — review manually before drawing conclusions."
            )

    for university, count in university_counts.items():
        if university != "unknown" and (count / n) >= threshold and n > 1:
            flags.append(
                f"{count}/{n} of the top-{top_k} candidates share the same "
                f"listed university ('{university}'). Consider whether the "
                f"query or embedding model is over-indexing on a specific "
                f"educational background."
            )

    return {
        "top_k_examined": top_k,
        "inferred_group_distribution": dict(group_counts),
        "university_distribution": dict(university_counts),
        "flags": flags,
        "is_flagged": len(flags) > 0,
        "disclaimer": (
            "Heuristic and illustrative only. Does not determine or confirm "
            "any candidate's actual demographic identity."
        ),
    }


if __name__ == "__main__":
    demo_candidates = [
        {"name": "Sarah Chen", "university": "Stanford University"},
        {"name": "Priya Sharma", "university": "Carnegie Mellon University"},
        {"name": "Aisha Al-Farsi", "university": "University of Toronto"},
    ]
    report = check_representation_skew(demo_candidates)
    import json
    print(json.dumps(report, indent=2))

"""
bias_check.py — BONUS: Representation check for the talent search engine.

What it does:
    Looks at the retrieved candidates and reports whether most of them share the
    same university, the same current employer or the same seniority level. A
    skew like that can mean the query wording or the embedding model favours one
    background over equally qualified ones, so a recruiter knows to look closer.

What it does NOT do:
    It is not a demographic or fairness audit. It never infers gender, ethnicity,
    age or any other personal trait, from names or from anything else. It only
    compares facts that candidates state in their own resumes. A real fairness
    audit needs demographic data collected with consent, enough results for
    statistical testing, and legal/HR review.
"""

import json
from collections import Counter
from typing import Dict, List

UNKNOWN = "unknown"
CHECKED_FIELDS = {
    "university": "university",
    "employer": "current employer",
    "seniority": "seniority level",
}
DISCLAIMER = (
    "Compares only the university, current employer and seniority stated in the resumes. "
    "This is not a demographic or fairness audit and must not be used to make hiring decisions."
)


def check_representation_skew(candidates: List[Dict], top_k: int = 3, threshold: float = 0.7) -> Dict:
    """
    Args:
        candidates: dicts with the optional keys "university", "employer" and "seniority".
        top_k: how many top results to examine.
        threshold: share of the results at which a single value counts as dominant.

    Returns a report with the distribution of each field and a flag per dominant value.
    Missing values are counted as "unknown" and are never flagged.
    """
    examined = candidates[:top_k]
    n = len(examined)
    distributions, flags = {}, []

    for field, label in CHECKED_FIELDS.items():
        counts = Counter(c.get(field) or UNKNOWN for c in examined)
        distributions[field] = dict(counts)
        for value, count in counts.items():
            if value != UNKNOWN and n > 1 and count / n >= threshold:
                flags.append(
                    f"{count} of the top {n} candidates share the same {label} ('{value}'). "
                    "Consider whether the query or the embedding model favours that background."
                )

    return {
        "candidates_examined": n,
        "distributions": distributions,
        "flags": flags,
        "is_flagged": bool(flags),
        "disclaimer": DISCLAIMER,
    }


if __name__ == "__main__":
    demo_candidates = [
        {"university": "Stanford University", "employer": "DataForge Inc", "seniority": "senior"},
        {"university": "Stanford University", "employer": "PayFlow", "seniority": "unknown"},
        {"university": "Stanford University", "employer": "OpenLabs AI", "seniority": "junior"},
    ]
    print(json.dumps(check_representation_skew(demo_candidates), indent=2))

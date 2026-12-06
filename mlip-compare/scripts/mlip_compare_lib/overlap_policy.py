"""Explicit, evidence-bound exception for previously disclosed geometric overlap."""
import hashlib
import json

OVERLAP_ERROR = "Exact train/test structure fingerprint overlap detected"


def overlap_digest(records):
    required = ("test_set", "test", "method", "N", "train")
    normal = []
    for item in records:
        if not isinstance(item, dict) or any(k not in item for k in required):
            raise ValueError("Malformed overlap record cannot be approved")
        normal.append({key: item[key] for key in required})
    normal.sort(key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False))
    return hashlib.sha256(json.dumps(normal, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def assess(result, config):
    """Compute remaining blockers without erasing the raw errors or overlaps."""
    errors = list(result.get("errors", []))
    allowed = config.get("analysis", {}).get("approved_overlap_pairs", [])
    expected = config.get("analysis", {}).get("approved_overlap_sha256")
    records = result.get("leakage", {}).get("exact", [])
    allowed_set = {(x.get("test_set"), x.get("method")) for x in allowed if isinstance(x, dict)}
    if (OVERLAP_ERROR in errors and records and allowed_set and isinstance(expected, str)
            and all((x.get("test_set"), x.get("method")) in allowed_set for x in records)
            and overlap_digest(records) == expected):
        errors.remove(OVERLAP_ERROR)
        approval = {"code": "known_exact_overlap", "count": len(records),
                    "overlap_pairs": allowed, "overlap_sha256": expected,
                    "description": "用户明确允许保留已知训练/验证与测试几何重叠；结果仅供探索，不是独立测试。"}
        return errors, [approval]
    return errors, []

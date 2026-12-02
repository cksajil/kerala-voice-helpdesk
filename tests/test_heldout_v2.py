"""The blind set v2 is frozen: any edit to eval/heldout_v2.jsonl fails here. Nothing here runs the help desk."""
import hashlib
from collections import Counter

from eval import check_heldout_v2 as H


def test_heldout_v2_unchanged():
    assert hashlib.sha256(H.HELDOUT.read_bytes()).hexdigest() == H.SHA256, \
        "eval/heldout_v2.jsonl changed; it is frozen (make a v3 instead)"


def test_heldout_v2_labels_valid():
    assert H.label_errors(H.load()) == []


def test_heldout_v2_composition():
    c = Counter(r["category"] for r in H.load())
    assert sum(c.values()) >= 40 and c["in_scope"] >= 25 and c["weather"] >= 5 and c["news"] >= 5
    assert c["out_of_scope"] >= 5 and c["kb_gap"] >= 3


def test_heldout_v2_not_copied_from_older_sets_or_v1():
    worst = max(H.nearest(H.load()), key=lambda x: x[1])
    assert worst[1] < 0.5, worst

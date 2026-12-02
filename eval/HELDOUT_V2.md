# Blind held-out set v2 (`eval/heldout_v2.jsonl`), for v1.1

51 Malayalam questions written on 2 Dec 2026, before any v1.1 change was built or measured. Same schema and
scoring as v1 (`eval/HELDOUT.md`), scored with `python -m eval.run_heldout --set eval/heldout_v2.jsonl`.

**Why a v2.** v1's 46 questions were seen while fixing v1 (the 13 Nov re-run and later checks), so v1 is now a
**dev set**: use it freely to compare variants. v2 is the blind set: it is run **once per final candidate**
(v1 baseline, then each v1.1 candidate that is meant to ship), never to choose settings.

| category | n | notes |
|---|---|---|
| `in_scope` | 30 | 21 different Tier-1 entries, including the 15 added on 24–25 Nov (pensions, occupancy, well permit, job card, pet licence, vacant-building tax, RTI fee, PHC) that v1 never tested |
| `kb_gap` | 4 | on-time birth-registration documents, LIFE Mission housing, late building-tax penalty, road-cutting permission |
| `weather` | 5 | five districts, today / tomorrow; "കൊല്ലത്ത്" as the district |
| `news` | 5 | two with a district (Thiruvananthapuram, Malappuram) |
| `out_of_scope` | 7 | Aadhaar, passport, vehicle RC, ration card (Civil Supplies), recipe, village income certificate, train |

Styles: 30 colloquial, 14 plain, 7 ASR-style (consonant + virama for chillus, no punctuation). Traps: "കൊല്ലം"
meaning *year* (v12), a district name in an off-topic question (o07), "certificate" in an off-topic question
(o06), a ration-card change with no "name" word (o04), the widow pension (v21, open since 25 Nov).

**Checks** (`python -m eval.check_heldout_v2`, `tests/test_heldout_v2.py`): SHA-256 pinned; every `expect_kb` id
exists; band fees equal `helpdesk/fees.py` (registration 10 and 120 days, marriage 30 days and 7 years, licence
15 lakh service and 70 lakh manufacturing); no question has character-trigram Jaccard ≥ 0.5 with any question
in the older sets, the KB example questions **or v1** (highest 0.49). Six drafts above 0.5 and one that asked
the same fact as an `answer_eval` question were rewritten before the freeze.

**Limits.** Written by the same author (Claude Code) who builds the system, from the KB texts; written text, not
speech; one question per fact, so n per service is small (one question moves a category by 3–20 points).

A31-A40 were relabeled on all 10,698 passages with the user-supplied definitions (notes_4.md) using
gpt-5-mini-2025-08-07 (primary) and gpt-4.1-mini-2025-04-14 (cross-check). The earlier A01-A40 reviews in
provenance/semantic_reviews.jsonl and crosscheck_reviews.jsonl are kept unchanged; their A31-A40 decisions
were made against the earlier provisional definitions and are superseded. Two assistant spot-check
overrides (A33, A37) from that earlier pass are superseded too. A01-A30 labels are unchanged.

Claude adjudication: 3,609 passages (every passage where either model said yes/unsure for A31-A40, plus
400 random both-no passages listed in adjudication_selection.json) were labeled blind by Claude subagents.
Per decision: unanimous or 2-1 majority -> accepted as the working label; Claude unsure, or Claude against
both models -> flagged for human review, kept at the gpt-5-mini label, listed in uncertain_anchor_ids.
Accepted labels are AI labels, not human-approved. See combined_votes.jsonl.

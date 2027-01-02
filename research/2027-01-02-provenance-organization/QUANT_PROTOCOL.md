# Quantitative mentions — frozen offline diagnostic
Quantitative extraction is not identity, completeness, currency conversion,
or answer computation. Test two deterministic candidates: strict full-message
self-report grammar, and sentence-local grammar with same syntax. User role
required, one explicit amount with supported unit, action (spent/paid/earned/
raised/ran/walked/attended/completed/bought), bounded single target phrase;
explicit numeric amount, no fuzzy numbers, ranges, negation, quotes, plans,
conditionals, multiple amounts, or unsafe context. Bare quantities are
mentions, not unique events. A previous turn can change apparent meaning;
even full-match self-report is unverified and must not grant trusted IDs.
No merging or exact count. Compare synthetic authored positive/negative
families, including contextual traps for sentence-local extraction, exact
unit/value checks and source-span provenance; report precision/recall on
mentions not events. Threshold >=98% synthetic precision and >=70% recall
only to justify further manual real-data adjudication; no deployment.
Then measure coverage (not precision) on turn-labelled gold passages
from quantitative-routed questions in the frozen fresh cohort. No answers
examined, no derived totals; abstention default. Source scope checked by
caller; tests distinguish source role from semantic subject. No paid calls.

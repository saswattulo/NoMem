# Exploratory second design, frozen after v1 synthetic results

V1 synthetic gates failed: aggregation 96/112, strong event pair precision
75%. Do not retroactively change original evaluation. V2 is a separate
design sanity check on newly authored template families, not independent
external validation. Improve precise directive routing for noun phrases
before an explicitly named speaker (e.g. request to name/list multiple
items), never override native protection for count/duration/relations.
Add global event-key consistency check: an explicit scoped key with
conflicting dates anywhere, uncertain/negative polarity anywhere, or a
multi-ID mention is not eligible for automatic linking. Require explicit
key and same known speaker across pair. Keep all source records and do
not return counts. Report pair precision, recall, abstention including
inherently ambiguous cases. No QA or production promotion even if gates
pass. V1 corpus evaluation continues unchanged, prior metrics preserved.

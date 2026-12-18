# Stage 6 · Crossover design

This exploratory extension starts from the Stage 5 fixed-budget policy. A search has n viable predecessors, padded width D, and a budget of ceil(c √D). The switch pays for a possible fallback check and requires a strict saving against n unpadded evaluations. The inherited primary factor is 16. Report both the policy boundary and the mean completed-query count. Report accuracy separately, with pointwise one-sided 95% upper limits on the failure probability. A 0.1% error screen is an additional sensitivity check per lookup, without a family-wide or full-path guarantee.

1. Check the structure of all ten frozen models, the full Stage 5 window census, and the effect of merging adjacent emission bins, including a single uninformative symbol. Hold the transition graph fixed.
2. Sample the rank search at powers of two and on either side of padding and policy cutoffs. Include smaller and larger budgets. Invalid final addresses pay one fallback evaluation. Treat a fallback as a failure for the conservative rank error diagnostic.
3. Vary state count, transition density and observation ambiguity in balanced synthetic HMMs. Use a full factorial structural grid and a separate set of explicitly instantiated eight-reading windows below and above the crossing. Report synthetic and AMPds results separately.
4. Compare classical reduction, ideal queries, and reversible access cost for the same predecessor lists. Carry errors into the full path. Measure the effect of threshold switching on intermediate decisions separately from the final pooled search. Evaluate the cost of loading fresh prefix scores. Retain classical input preparation, gate counts, and CPU timing as separate units.

A positive query saving by itself cannot demonstrate elapsed-time advantage. No physical processor is used. The models and recordings are the same exploratory inputs as in the earlier stages.

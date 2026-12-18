# Stage 8 · Approximate probability compression

Use the ten frozen models and the Stage 7 24-fractional-bit log representation.
Drop fractional bits with round-to-nearest, ties upward, on each input factor
separately. Test 0 through 16, 20 and 24 fractional bits. Integer parts and
validity are exact. Keep every supported edge in its original tie order.

1. Use all ordered two-observation decisions. The five paper models evaluate
   52,000 overlapping pairs apiece with training overlap. The five week models
   exclude the last 10,080 observations from training and evaluate those
   endpoints. The first preceding reading supplies context. Return state zero
   for unsupported pairs as in the original decoder. Separate them in counts.
   Compare with both original floating arithmetic and the 24-bit reference.
2. Measure joint destination changes, per-load predictions, binary F1,
   finite-state F1, disaggregation accuracy and absolute current error against
   aligned submeter data. Treat identical predictions as the primary accuracy
   requirement. Also show all changes, including improvements. Report the
   smallest tested precision reproducing the 24-bit predictions in the paper
   group and apply that choice unchanged to the week group. These are reused
   exploratory recordings, not a new blind validation set.
3. Quantize entire eight-observation trellises on Stage 7's 33 starts per model.
   Test full traceback, final state and the six intermediate layers. Compare
   first-phase costs at the same peak group and layout as Stage 7. Keep path
   and two-observation results separate.
4. Compare like-for-like packed phase circuits at incumbent zero on all
   supported pairs. Include reverse reads and arithmetic. Check estimates
   against gate execution. Also run explicit simulated searches on fixed
   examples. Separate stochastic misses from changes due to compression.
5. Test an optional exact second pass over near-minimum candidates and charge
   the host scan. This is a control for accuracy and its required work.

All experiments are ideal logical simulations. Gate savings do not imply a
wall-time advantage. Keep preparation, search, memory and host work separate.

## Exploratory extension after the first pair sweep

The initial sweep showed nonmonotonic sensitivity to ties. Fill in 17, 18,
19 and 21 through 23, keeping the original grid identifiable. Audit near-ties
against the actual floating result. In addition to the one-unit screen for
24-bit scores, test a two-unit band followed by the original floating
multiplications. Check every pair directly. Do not infer a universal floating
point error bound. Record any selection from this extended sweep separately.

## Wider path check

The 330 sampled windows showed no path changes at eight fractional bits.
Check this observation across every complete eight-reading block with the
Stage 5 stride of seven, using the same 25 precisions. Include every supported
block. Share just the context reading, and score its seven following states.
Treat this as a sensitivity analysis. The same recordings have been reused.

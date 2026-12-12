# Next generalisation experiments

The completed native-binding v1 study reached 33.33% mean exact accuracy for the
hybrid, with no changed predictions when its count table was removed at inference.
The uniform-prior substitution preserved answers and slightly improved gold loss.
The separately trained pointer averaged 26.17%; its training trajectory differs,
so an effect of Counts during training remains an open question.

## Is the training effect specific to Counts?

Use identical initial weights, example order, optimizer and model-selection rules
for three training conditions: pointer alone, pointer with actual Counts, and
pointer with a uniform-prior mixture. Keep the mixture architecture and trainable
gate identical in the two mixtures. At inference, remove or substitute the prior
without retraining. This tests whether a benefit requires the count table's
learned contents or follows from generic smoothing of the training objective.

Use a fresh data seed and separately reserved test set. Keep the published v1 test
as a historical result; do not select another architecture against its answers.
Report every paired seed, including corrections and regressions, rather than
choosing the best seed. The current hybrid's advantage was uneven across seeds.

## Make the learned binding survive irrelevant changes

The current network generally identifies the four candidate values but often
chooses the wrong association. Train on paired examples in which values are
substituted and records reordered while the queried relation is preserved. Add
fresh held-out labels as well as fresh values, and hold out complete wording and
length conditions. All transformations belong to data generation; no record
parser or answer dictionary enters model inference.

Compare one architectural change at a time, such as learned local/relative
position encoding before global attention. Keep the existing attention model as
the matched baseline. Require the fit check before interpreting transfer, then
report accuracy and prediction consistency under the paired interventions.

## Website promotion

The programmed exact-history addition and native-binding v1 remain research
artifacts. Promotion needs a learned model improvement that meets the declared
generalisation targets, has a demonstrated contribution from its claimed
components, and survives the wider frozen chat tests including multi-token
answers, stopping, repeated text and missing-information cases. One-token
selection alone is not a complete website assistant evaluation.

These are the next documented experiments. No new rental or additional training
was launched as part of this handoff.

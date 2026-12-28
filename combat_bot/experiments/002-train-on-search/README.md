# 002: does training on the search's findings improve the network?

Written 2026-12-28, before any training run.

**Question.** If the network is fine-tuned toward the moves that search measured
as better on random decks, does it play random decks better, both alone and as
the guide for search?

**Teacher.** Experiment 001's `search` settings, not `strong`. `strong` plays a
little better but takes three times as long, and for training more fights with
noisier labels should teach more than fewer fights with cleaner ones. That is a
judgement, not a measurement.

**Data.** Random Ironclad fights from index 1,000,000 up, starting with 4,000.
They share no index with any panel. 5% of the fights are held out to watch for
overfitting.

**Arms.**

| arm | comparator | panel |
|---|---|---|
| A: trained network alone | published network alone | `greedy` panel: 4,000 fights, indices 200,000 to 203,999 |
| B: trained network with `strong` search | published network with `strong` search (001) | 400 development fights |

Learning rate, epochs and label temperature may be chosen on the `greedy` panel.
B is run once, for the chosen network.

**Power.** Fights alone cost 0.1 s, so A uses 4,000 and should have a standard
error near 0.004. B has 400 fights and a standard error near 0.01, so it can only
see gains above about 0.02.

**Read rule.** A passes if the paired utility gain is more than two standard
errors above zero and the win rate is not more than two below; because A is also
used for choosing settings, its size is optimistic. B passes by the same rule. If
B is within two standard errors of zero it is a null at this sample size.

**Decision.** A passes: generate the next round of fights with the trained
network. A fails: look at the labels before generating more. The test panel is
used once, at the end, for the final player against the published network.

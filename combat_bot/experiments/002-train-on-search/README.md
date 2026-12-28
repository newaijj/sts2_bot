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

## Result (2026-12-28)

4,000 fights gave 54,204 decisions, 40,034 of them searched. Three networks, 4
epochs each (about 10 minutes on the Mac's GPU), scored alone on the `greedy`
panel against the published network:

| network | win rate difference | utility difference |
|---|---|---|
| `edge` loss, learning rate 1e-4 | -0.2 points (0.2) | -0.000 (0.002) |
| `edge` loss, learning rate 3e-5 | -0.1 points (0.2) | +0.001 (0.001) |
| `target` loss, learning rate 1e-4 | +0.0 points (0.2) | +0.001 (0.001) |

**A fails: a null.** Any gain is smaller than about 0.004, against 0.044 for
search itself. B was not run and the test panel is untouched.

**Looking at the labels, as planned.** On held-out fights the best network gains
at most 0.0004 of utility per searched decision, where search gains about 0.004.
Training loss keeps falling while the held-out gain does not, so the networks
learn these fights and not a general lesson. The published network has seen
about 11 billion decisions. Its remaining mistakes look specific to a position:
play-time search finds them, 40,000 examples do not teach them.

**Decision.** No second round of data for now. Work moves to play-time search,
which is where the gain is.

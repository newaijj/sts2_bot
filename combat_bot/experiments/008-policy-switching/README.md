# 008: play each fight out with several networks, and follow the one that does best

Written 2026-12-28, before any number.

**Question.** Search judges a move by letting one network finish the fight, so
it inherits that network's plan. Upstream's three Ironclad-capable networks win
about equally often (007) but not the same fights. Averaging them gained
nothing. Would picking, for each fight, the one whose playouts do best?

**Stage 1, a probe.** Each network plays the 400 development fights greedily in
12 resampled worlds. For every fight, choose the network with the best mean
utility in half the worlds and score it in the other half, both ways round. The
comparator is always using ours (`allchar-d11000`).

Pass: the gain is more than two standard errors above zero and at least 0.01 of
utility (a sixth of what search gives). This is a floor for the idea, since a
search could switch at every decision and with more worlds. Otherwise stop here.

**Stage 2, only if stage 1 passes.** Let the search try each network's move with
that network finishing the fight, beside the present candidates, and compare
with `strong` on the development panel by the rule of 001.


## Result (2026-12-28)

Stage 1, 400 fights in 12 worlds with three networks, no errors. Mean utility:
`allchar-d11000` 0.623, `ironclad` 0.609, `allchar-d4500` 0.610.

Choosing the network per fight on six worlds and scoring on the other six:
utility +0.001 (0.003), win rate -0.1 points (0.3), against always using ours.
Choosing on 3 or 9 worlds, or between two networks only, gives the same.

**Null, stopped at stage 1.** No fight-long plan of one network is reliably
better than another's: which one wins a given fight is luck of the draw. With
007 this closes the idea of getting more from upstream's other Ironclad
networks.

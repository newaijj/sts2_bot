//! Choosing a move: the network's pick, unless playing the fight out in
//! resampled worlds shows that another move is better.

use serde::{Deserialize, Serialize};
use sts2_e2e::net::{softmax, PolicyRow};
use sts2_e2e::rollout::Fight;

use crate::fight::{class_keys, encode, rollouts, Baseline, Nets, Prices, R};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Never search (the bare network).
    pub greedy: bool,
    /// Search only where the network's top probability is below this ...
    pub p_skip: f64,
    /// ... or this, in elite and boss fights.
    pub p_skip_hard: f64,
    /// Candidates taken from the network's top moves.
    pub top_m: usize,
    /// Also always try the likeliest potion move.
    pub potion: bool,
    /// Worlds added in each round; after a round the weaker half of the
    /// challengers is dropped.
    pub rounds: Vec<usize>,
    /// Standard errors by which a challenger must beat the network's pick.
    pub z: f64,
    /// Moves after which a rollout is cut off (and counts as lost).
    pub steps: usize,
    pub prices: Prices,
}

impl Default for Config {
    fn default() -> Self {
        Self { greedy: false, p_skip: 0.95, p_skip_hard: 0.999, top_m: 4, potion: true, rounds: vec![4, 8], z: 1.0, steps: 200, prices: Prices::default() }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Stats { pub decisions: usize, pub searched: usize, pub flips: usize, pub rollouts: usize, pub evals: usize }

/// What was decided and why.
#[derive(Clone, Debug, Serialize)]
pub struct Choice {
    pub class: usize,
    pub net: usize,
    pub probs: Vec<f64>,
    /// `(class, worlds, mean utility, win rate)` of every move tried.
    pub tried: Vec<(usize, usize, f64, f64)>,
    /// `(class, worlds, mean, standard error)` of the utility of every move
    /// tried minus the network's pick's in the same worlds.
    pub edge: Vec<(usize, usize, f64, f64)>,
    /// The network's input at the decision.
    #[serde(skip)]
    pub row: PolicyRow,
}

fn mix(a: u64, b: u64) -> u64 {
    let mut z = (a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn mean(v: &[f64]) -> f64 { v.iter().sum::<f64>() / v.len().max(1) as f64 }

/// Choose a class for the pending decision. `key` names the decision's worlds.
pub fn choose(nets: &Nets, fight: &mut Fight, base: &Baseline, cfg: &Config, key: u64, st: &mut Stats) -> R<Choice> {
    let row: PolicyRow = encode(fight)?.into();
    let logits = nets.fast.logits(std::slice::from_ref(&row))?.remove(0);
    let probs = softmax(&logits);
    let net = crate::fight::argmax(&logits);
    st.decisions += 1;
    st.evals += 1;
    let mut choice = Choice { class: net, net, probs, tried: Vec::new(), edge: Vec::new(), row };
    let hard = matches!(fight.base.room, "elite" | "boss");
    if cfg.greedy || choice.probs[net] >= if hard { cfg.p_skip_hard } else { cfg.p_skip } { return Ok(choice); }
    let p = fight.pending().ok_or("choose: the fight is over")?;
    let keys = class_keys(p);
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by(|&a, &b| choice.probs[b].total_cmp(&choice.probs[a]));
    let mut cands: Vec<usize> = order.iter().copied().take(cfg.top_m).collect();
    if cfg.potion {
        cands.extend(order.iter().copied().skip(cfg.top_m).find(|&c| keys[c].contains("potion")));
    }
    if cands.len() < 2 { return Ok(choice); }
    st.searched += 1;
    let mut u: Vec<Vec<f64>> = vec![Vec::new(); cands.len()];
    let mut won: Vec<usize> = vec![0; cands.len()];
    let mut alive: Vec<usize> = (0..cands.len()).collect(); // cands[0] is the network's pick
    let mut world = 0u64;
    for (r, &n) in cfg.rounds.iter().enumerate() {
        let seeds: Vec<u64> = (0..n as u64).map(|j| mix(key, world + j) >> 33).collect();
        world += n as u64;
        let cs: Vec<usize> = alive.iter().map(|&i| cands[i]).collect();
        let ends = rollouts(nets, fight, base, &cfg.prices, &cs, &seeds, cfg.steps, &mut st.evals)?;
        st.rollouts += cs.len() * n;
        for (&i, e) in alive.iter().zip(&ends) {
            u[i].extend(e.iter().map(|e| e.utility));
            won[i] += e.iter().filter(|e| e.won).count();
        }
        // Keep the network's pick and the better half of the challengers
        // that are ahead of it.
        let m0 = mean(&u[0]);
        let mut ch: Vec<usize> = alive.iter().copied().filter(|&i| i != 0 && mean(&u[i]) > m0).collect();
        ch.sort_by(|&a, &b| mean(&u[b]).total_cmp(&mean(&u[a])));
        let left = cfg.rounds.len() - r - 1;
        let keep = if left <= 1 { 1 } else { ch.len().div_ceil(2) };
        ch.truncate(keep);
        alive = std::iter::once(0).chain(ch).collect();
        if alive.len() < 2 { break; }
    }
    choice.edge = (0..cands.len()).map(|i| {
        let d: Vec<f64> = u[i].iter().zip(&u[0]).map(|(a, b)| a - b).collect();
        let m = mean(&d);
        let var = d.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (d.len().max(2) - 1) as f64;
        (cands[i], d.len(), m, (var / d.len() as f64).sqrt())
    }).collect();
    if let Some(&i) = alive.get(1) {
        let (_, _, m, se) = choice.edge[i];
        if m > (cfg.z * se).max(1e-9) { choice.class = cands[i]; }
    }
    st.flips += usize::from(choice.class != net);
    choice.tried = (0..cands.len()).map(|i| (cands[i], u[i].len(), mean(&u[i]), won[i] as f64 / u[i].len().max(1) as f64)).collect();
    Ok(choice)
}

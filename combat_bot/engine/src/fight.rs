//! One fight: how it starts, what its end is worth, and playing it forward in
//! many resampled worlds at once.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sts2_core::run_manager::RunManager;
use sts2_core::runstate::RoomType;
use sts2_core::{CombatState, GameVersion, PersistentBaseline};
use sts2_e2e::env::{fight_room, new_run_for_mode, parse_character_for, E2eEnv, Step};
use sts2_e2e::intent_log::IntentLog;
use sts2_e2e::net::{E2eNet, PolicyRow};
use sts2_e2e::rollout::{advance, apply_legal, Fight, FightBase, Pending, Stop, MAX_SEARCH_STEPS};
use sts2_e2e::tokens::{encode_for, TokCache, TokRow};

use crate::net::FastNet;

pub type R<T> = Result<T, String>;

/// The game build fights are simulated on.
pub const RUN_BUILD: GameVersion = GameVersion::V0_115_0;

/// The networks that play, all reading the same input: upstream's view of the
/// first (its header names the tables the tokenizer reads) and the batched
/// forward of each.
pub struct Nets {
    pub up: E2eNet,
    pub fast: Vec<FastNet>,
}

impl Nets {
    /// `path` is one `.e2ew` file or several joined by commas.
    pub fn load(path: &str) -> R<Self> {
        let mut up: Option<E2eNet> = None;
        let mut fast = Vec::new();
        for p in path.split(',') {
            let b = std::fs::read(p).map_err(|e| format!("{p}: {e}"))?;
            let n = E2eNet::from_bytes(&b)?;
            if up.as_ref().is_some_and(|u| u.build().ok() != n.build().ok()) { return Err(format!("{p}: reads another build's tables")); }
            up.get_or_insert(n);
            fast.push(FastNet::from_bytes(&b)?);
        }
        Ok(Self { up: up.ok_or("no weights")?, fast })
    }

    /// The networks' logits, averaged.
    pub fn logits(&self, rows: &[PolicyRow]) -> R<Vec<Vec<f32>>> {
        let mut out = self.fast[0].logits(rows)?;
        for n in &self.fast[1..] {
            for (a, b) in out.iter_mut().zip(n.logits(rows)?) {
                for (x, y) in a.iter_mut().zip(b) { *x += y; }
            }
        }
        let k = 1.0 / self.fast.len() as f32;
        if self.fast.len() > 1 { for x in out.iter_mut().flatten() { *x *= k; } }
        Ok(out)
    }
}

/// A fight with any deck and set-up. Card ids take `+1` for an upgrade, or an
/// object with `id`, `upgraded`, `enchantment`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Scenario {
    pub id: String,
    pub seed: i64,
    #[serde(default = "ironclad")]
    pub character: String,
    #[serde(default = "ten")]
    pub ascension: u8,
    pub act: u8,
    pub floor: i32,
    pub encounter: String,
    /// `monster`, `elite` or `boss`.
    pub room: String,
    pub deck: Vec<Value>,
    pub relics: Vec<String>,
    pub potions: Vec<String>,
    pub hp: i32,
    pub max_hp: i32,
    pub gold: i32,
}

fn ironclad() -> String { "Ironclad".into() }
fn ten() -> u8 { 10 }

/// A run standing at the first decision of a fight.
#[derive(Clone)]
pub struct Start {
    pub id: String,
    pub rm: RunManager,
}

impl Scenario {
    pub fn start(&self) -> R<Start> {
        let _run = sts2_e2e::build::Scope::enter(RUN_BUILD);
        let ch = parse_character_for(&self.character, RUN_BUILD)?;
        let mut rm = new_run_for_mode(self.seed, ch, self.ascension, sts2_core::GameMode::Standard);
        rm.debug_park_at_act_entrance(self.act, self.floor)?;
        rm.debug_clear_pending_choices();
        rm.run_state.relics.clear();
        for r in &self.relics { sts2_wire::graft::force_add_relic(&mut rm, r)?; }
        rm.debug_clear_pending_choices();
        // After the relics: some change the deck, gold or HP when obtained.
        let missing = sts2_wire::graft::set_master_deck(&mut rm, &Value::Array(self.deck.clone()))?;
        if !missing.is_empty() { return Err(format!("{}: unknown cards {missing:?}", self.id)); }
        rm.debug_set_player(Some(self.hp), Some(self.max_hp), Some(self.gold));
        sts2_wire::graft::set_potion_state(&mut rm, &self.potions, &[])?;
        let room = match self.room.as_str() {
            "elite" => RoomType::Elite,
            "boss" => RoomType::Boss,
            _ => RoomType::Monster,
        };
        rm.debug_set_room_type(room);
        sts2_wire::graft::set_combat_encounter(&mut rm, &self.encounter)?;
        let cs = sts2_content::run_callbacks::enter_combat_for_encounter(&mut rm.run_state, &self.encounter, room)
            .ok_or_else(|| format!("{}: unknown encounter {}", self.id, self.encounter))?;
        rm.debug_enter_combat(cs, room);
        Ok(Start { id: self.id.clone(), rm })
    }
}

impl Start {
    /// The fight, advanced to its first real decision.
    pub fn fight(&self, nets: &Nets) -> R<Fight> {
        let mut cache = TokCache::new();
        cache.set_chars(nets.up.fills("chars"));
        let cs = self.rm.combat.clone().ok_or("start: no combat")?;
        Fight::new(FightBase::new(self.rm.clone(), fight_room(&self.rm), false, cache, None), cs)
    }
}

/// Play a whole run greedily and return the start of every fight in it, and
/// whether the run was won.
pub fn capture_run(nets: &Nets, seed: i64, character: &str) -> R<(Vec<Start>, bool)> {
    let mut env = {
        let _run = sts2_e2e::build::Scope::enter(RUN_BUILD);
        let ch = parse_character_for(character, RUN_BUILD)?;
        E2eEnv::over_run(new_run_for_mode(seed, ch, 10, sts2_core::GameMode::Standard), seed)
    };
    let mut cache = TokCache::new();
    let mut out: Vec<Start> = Vec::new();
    let mut fight = -1;
    let mut step = env.reset();
    loop {
        match step {
            Step::Terminal(t) => return Ok((out, t.won)),
            Step::Decision(d) => {
                if let Some(c) = &d.combat {
                    let f = i64::try_from(c.fight).unwrap_or(-1);
                    if f != fight {
                        fight = f;
                        out.push(Start { id: format!("run{seed}-a{}-f{}", d.act, d.floor), rm: env.rm().clone() });
                    }
                }
                let row: PolicyRow = encode_for(&nets.up, &d, env.rm(), &mut cache)?.into();
                let l = nets.logits(std::slice::from_ref(&row))?;
                step = env.step(argmax(&l[0]));
            }
        }
    }
}

pub fn argmax(v: &[f32]) -> usize {
    let mut b = 0;
    for (i, &x) in v.iter().enumerate() { if x > v[b] { b = i; } }
    b
}

/// What a fight's end is worth. Losing is 0. Winning is 1 plus everything the
/// fight changed that outlasts it, in HP-equivalents times `hp`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Prices {
    /// Worth of one HP, in win probability.
    pub hp: f64,
    /// HP-equivalents of one potion, kept or gained.
    pub potion: f64,
    /// A win is never worth less than this.
    pub floor: f64,
}

impl Default for Prices {
    fn default() -> Self { Self { hp: 0.005, potion: 10.0, floor: 0.05 } }
}

/// The state every gain is measured from: the fight's first decision.
#[derive(Clone, Debug)]
pub struct Baseline { hp: i32, potions: usize, keep: PersistentBaseline }

fn n_potions(cs: &CombatState) -> usize {
    sts2_e2e::snapshot::state_dict(cs).ok()
        .and_then(|d| Some(d.get("player")?.get("potions")?.as_array()?.iter().filter(|p| p.as_str().is_some_and(|s| !s.is_empty())).count()))
        .unwrap_or(0)
}

/// How a fight ended.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct End {
    pub won: bool,
    pub hp: i32,
    pub hp_delta: i32,
    pub max_hp_delta: i32,
    pub potions_delta: i32,
    pub gold_delta: i32,
    pub utility: f64,
}

impl Baseline {
    pub fn of(cs: &CombatState) -> Self {
        Self { hp: cs.player.current_hp, potions: n_potions(cs), keep: PersistentBaseline::of(cs) }
    }

    pub fn end(&self, cs: &CombatState, p: &Prices) -> End {
        let won = cs.is_over && cs.player_won && cs.player.current_hp > 0;
        let hp_delta = cs.player.current_hp - self.hp;
        let potions_delta = n_potions(cs) as i32 - self.potions as i32;
        let gain = f64::from(hp_delta) + p.potion * f64::from(potions_delta)
            + f64::from(sts2_core::persistent_gain_hp_equiv(cs, &self.keep))
            - f64::from(sts2_core::loot_at_risk_hp_equiv(cs));
        End {
            won,
            hp: cs.player.current_hp,
            hp_delta,
            max_hp_delta: cs.player.max_hp - self.keep.max_hp,
            potions_delta,
            gold_delta: cs.gold - self.keep.gold,
            utility: if won { (1.0 + p.hp * gain).max(p.floor) } else { 0.0 },
        }
    }
}

/// A first move, and the moves planned after it. The network plays on from the
/// first planned move that is not on offer.
#[derive(Clone, Debug)]
pub struct Line { pub class: usize, pub tail: Vec<String> }

struct Branch { cs: CombatState, ilog: IntentLog, stop: Stop, steps: usize, line: usize, at: usize }

fn is_end_turn(key: &str) -> bool { key.starts_with("[\"END_TURN") }

/// The offered class a planned move means. Ending the turn is numbered by its
/// place in the list, which differs between hands.
pub fn find_class(p: &Pending, key: &str) -> Option<usize> {
    p.d.members.iter().position(|m| { let k = &p.d.keys[m[0]]; k == key || is_end_turn(k) && is_end_turn(key) })
}

struct Roller<'a> { nets: &'a Nets, fight: &'a Fight, p: &'a Pending, max_hp: i64, peek: bool }

impl<'a> Roller<'a> {
    fn new(nets: &'a Nets, fight: &'a Fight, peek: bool) -> R<Self> {
        let p = fight.pending().ok_or("rollouts: the fight is over")?;
        Ok(Self { nets, fight, p, max_hp: i64::from(fight.base.rm.run_state.max_hp), peek })
    }

    fn go(&self, cs: &mut CombatState, ilog: &mut IntentLog) -> R<Stop> {
        let b = &self.fight.base;
        advance(cs, ilog, b.room, b.act, b.floor, self.max_hp, MAX_SEARCH_STEPS)
    }

    /// The fight after `class` in the world of `seed`, or in the real one if
    /// peeking.
    fn branch(&self, class: usize, seed: u64, line: usize) -> R<Branch> {
        let mut cs = self.fight.cs.clone();
        if !self.peek { sts2_core::blindfold::blindfold_root(&mut cs, seed); }
        let mut ilog = self.fight.ilog.clone();
        apply_legal(&mut cs, &self.p.d.actions, self.p.d.members[class][0])?;
        let stop = self.go(&mut cs, &mut ilog)?;
        Ok(Branch { cs, ilog, stop, steps: 0, line, at: 0 })
    }

    fn step(&self, x: &mut Branch, class: usize) -> R<()> {
        let Stop::Decision(p) = &x.stop else { return Ok(()) };
        apply_legal(&mut x.cs, &p.d.actions, p.d.members[class][0])?;
        x.stop = self.go(&mut x.cs, &mut x.ilog)?;
        x.steps += 1;
        Ok(())
    }

    /// The network's logits for the branches of `which` that await a decision.
    fn ask(&self, fb: &mut FightBase, br: &mut [Branch], mut which: impl FnMut(&Branch) -> bool, evals: &mut usize) -> R<Vec<(usize, Vec<f32>)>> {
        let mut live = Vec::new();
        let mut rows: Vec<PolicyRow> = Vec::new();
        for (i, x) in br.iter_mut().enumerate() {
            if !which(x) { continue; }
            if let Stop::Decision(p) = &mut x.stop {
                rows.push(fb.encode(p, &x.cs, false)?.into());
                live.push(i);
            }
        }
        if live.is_empty() { return Ok(Vec::new()); }
        *evals += rows.len();
        Ok(live.into_iter().zip(self.nets.logits(&rows)?).collect())
    }
}

/// The fight played on from one decision: each of `lines` in each world of
/// `seeds`, the network choosing after the planned moves. `[line][world]`.
///
/// `blindfold_root` redraws everything the player cannot see (draw order and
/// every random stream) from the world's seed, so no line is judged on hidden
/// information. `peek` skips that and plays in the real world: only for
/// measuring what knowing the future would be worth.
pub fn rollouts(nets: &Nets, fight: &Fight, peek: bool, base: &Baseline, prices: &Prices, lines: &[&Line], seeds: &[u64], max_steps: usize, evals: &mut usize) -> R<Vec<Vec<End>>> {
    let r = Roller::new(nets, fight, peek)?;
    let mut br = Vec::with_capacity(lines.len() * seeds.len());
    for (i, l) in lines.iter().enumerate() {
        for &s in seeds { br.push(r.branch(l.class, s, i)?); }
    }
    let mut fb = fight.base.clone();
    loop {
        for x in &mut br {
            // A plan is for this turn only.
            while x.at < lines[x.line].tail.len() && x.steps < max_steps && x.cs.round == fight.cs.round {
                let Stop::Decision(p) = &x.stop else { break };
                let Some(c) = find_class(p, &lines[x.line].tail[x.at]) else { x.at = usize::MAX; break };
                r.step(x, c)?;
                x.at += 1;
            }
        }
        let l = r.ask(&mut fb, &mut br, |x| x.steps < max_steps, evals)?;
        if l.is_empty() { break; }
        for (i, l) in l { r.step(&mut br[i], argmax(&l))?; }
    }
    Ok(br.chunks(seeds.len()).map(|w| w.iter().map(|x| base.end(&x.cs, prices)).collect()).collect())
}

/// Ways to play the rest of this turn, drawn from the network's own preferences
/// flattened by each of `temps`, in the one world of `seed`. Lines that reach
/// the same state as an earlier one, or as the network's own play after one of
/// the moves in `known`, are left out.
pub fn sample_lines(nets: &Nets, fight: &Fight, peek: bool, probs: &[f64], known: &[usize], temps: &[f64], seed: u64, evals: &mut usize) -> R<Vec<Line>> {
    let r = Roller::new(nets, fight, peek)?;
    let round = fight.cs.round;
    let mut z = seed;
    let mut unit = || { z = z.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (z >> 33) as f64 / (1u64 << 31) as f64 };
    let mut draw = |w: Vec<f64>| {
        let mut u = unit() * w.iter().sum::<f64>();
        w.iter().position(|x| { u -= x; u <= 0.0 }).unwrap_or(0)
    };
    let mut lines: Vec<Line> = known.iter().map(|&class| Line { class, tail: Vec::new() }).collect();
    for t in temps { lines.push(Line { class: draw(probs.iter().map(|p| p.powf(1.0 / t)).collect()), tail: Vec::new() }); }
    let mut br: Vec<Branch> = lines.iter().enumerate().map(|(i, l)| r.branch(l.class, seed, i)).collect::<R<_>>()?;
    let mut fb = fight.base.clone();
    let mut hash = vec![0u64; br.len()];
    loop {
        // A turn is over when its end is chosen: the state before it is what
        // the line reached.
        let l = r.ask(&mut fb, &mut br, |x| x.at == 0 && x.steps < 30 && x.cs.round == round, evals)?;
        if l.is_empty() { break; }
        for (i, l) in l {
            let c = if i < known.len() { argmax(&l) } else {
                let t = temps[i - known.len()];
                let m = l.iter().copied().fold(f32::MIN, f32::max);
                draw(l.iter().map(|x| (f64::from(x - m) / t).exp()).collect())
            };
            let Stop::Decision(p) = &br[i].stop else { continue };
            let key = p.d.keys[p.d.members[c][0]].clone();
            let end = is_end_turn(&key);
            lines[i].tail.push(key);
            if end { hash[i] = sts2_core::tt_hash_v2(&br[i].cs); br[i].at = 1; } else { r.step(&mut br[i], c)?; }
        }
    }
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for (i, l) in lines.into_iter().enumerate() {
        let h = if hash[i] == 0 { sts2_core::tt_hash_v2(&br[i].cs) } else { hash[i] };
        if seen.insert(h) && i >= known.len() { out.push(l); }
    }
    Ok(out)
}

/// Encode a fight's pending decision for the network.
pub fn encode(fight: &mut Fight) -> R<TokRow> { fight.encode(false) }

/// The pending decision's classes, named by their first member's key.
pub fn class_keys(p: &Pending) -> Vec<String> {
    p.d.members.iter().map(|m| p.d.keys[m[0]].clone()).collect()
}

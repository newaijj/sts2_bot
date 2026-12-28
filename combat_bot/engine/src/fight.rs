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

/// Both views of the network: upstream's (its header names the tables the
/// tokenizer reads) and the batched forward.
pub struct Nets {
    pub up: E2eNet,
    pub fast: FastNet,
}

impl Nets {
    pub fn load(path: &str) -> R<Self> {
        let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Ok(Self { up: E2eNet::from_bytes(&b)?, fast: FastNet::from_bytes(&b)? })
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
                let l = nets.fast.logits(std::slice::from_ref(&row))?;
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

struct Branch { cs: CombatState, ilog: IntentLog, stop: Stop, steps: usize }

/// The fight played on from one decision: each of `cands` in each world of
/// `seeds`, the network choosing after that. `[candidate][world]`.
///
/// `blindfold_root` redraws everything the player cannot see (draw order and
/// every random stream) from the world's seed, so no candidate is judged on
/// hidden information.
pub fn rollouts(nets: &Nets, fight: &Fight, base: &Baseline, prices: &Prices, cands: &[usize], seeds: &[u64], max_steps: usize, evals: &mut usize) -> R<Vec<Vec<End>>> {
    let p = fight.pending().ok_or("rollouts: the fight is over")?;
    let b = &fight.base;
    let max_hp = i64::from(b.rm.run_state.max_hp);
    let go = |cs: &mut CombatState, ilog: &mut IntentLog| advance(cs, ilog, b.room, b.act, b.floor, max_hp, MAX_SEARCH_STEPS);
    let mut br = Vec::with_capacity(cands.len() * seeds.len());
    for &c in cands {
        let ai = p.d.members[c][0];
        for &s in seeds {
            let mut cs = fight.cs.clone();
            sts2_core::blindfold::blindfold_root(&mut cs, s);
            let mut ilog = fight.ilog.clone();
            apply_legal(&mut cs, &p.d.actions, ai)?;
            let stop = go(&mut cs, &mut ilog)?;
            br.push(Branch { cs, ilog, stop, steps: 0 });
        }
    }
    let mut fb = b.clone();
    loop {
        let mut live = Vec::new();
        let mut rows: Vec<PolicyRow> = Vec::new();
        for (i, x) in br.iter_mut().enumerate() {
            if x.steps >= max_steps { continue; }
            if let Stop::Decision(p) = &mut x.stop {
                rows.push(fb.encode(p, &x.cs, false)?.into());
                live.push(i);
            }
        }
        if live.is_empty() { break; }
        *evals += rows.len();
        let logits = nets.fast.logits(&rows)?;
        for (&i, l) in live.iter().zip(&logits) {
            let x = &mut br[i];
            let Stop::Decision(p) = &x.stop else { continue };
            let ai = p.d.members[argmax(l)][0];
            apply_legal(&mut x.cs, &p.d.actions, ai)?;
            x.stop = go(&mut x.cs, &mut x.ilog)?;
            x.steps += 1;
        }
    }
    Ok(br.chunks(seeds.len()).map(|w| w.iter().map(|x| base.end(&x.cs, prices)).collect()).collect())
}

/// Encode a fight's pending decision for the network.
pub fn encode(fight: &mut Fight) -> R<TokRow> { fight.encode(false) }

/// The pending decision's classes, named by their first member's key.
pub fn class_keys(p: &Pending) -> Vec<String> {
    p.d.members.iter().map(|m| p.d.keys[m[0]].clone()).collect()
}

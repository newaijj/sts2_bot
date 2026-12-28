//! `combat-bot check WEIGHTS SEEDS`            the batched forward against upstream's, and its speed
//! `combat-bot play WEIGHTS FIGHTS.jsonl [CONFIG]`  play fights with the chosen player and print every move
//! `combat-bot bench WEIGHTS OUT.jsonl ...`    play a panel of fights with several configurations
//!
//! WEIGHTS is one `.e2ew` file, or several joined by commas, whose logits are averaged.
//!
//! `bench` options: `--runs START:N` (every fight of greedy full runs),
//! `--per-run K` (keep K fights of each run), `--scenarios FILE.jsonl`,
//! `--limit N`, `--threads N`, `--repeat N`, `--dump FILE` (training rows), and one `--config NAME=JSON` for
//! each configuration (see `search::Config`).

mod dump;
mod fight;
mod net;
mod search;

use std::io::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use fight::{capture_run, encode, Baseline, Nets, Scenario, Start, R};
use search::{choose, Config, Stats};
use sts2_e2e::net::PolicyRow;

fn par<T: Send>(threads: usize, n: usize, nets: &Nets, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let out = Mutex::new(Vec::with_capacity(n));
    std::thread::scope(|s| {
        for _ in 0..threads {
            std::thread::Builder::new().stack_size(16 << 20).spawn_scoped(s, || {
                let _tables = sts2_e2e::build::Scope::enter(nets.up.build().expect("weights build"));
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n { break; }
                    let r = f(i);
                    out.lock().expect("lock").push((i, r));
                }
            }).expect("spawn");
        }
    });
    let mut v = out.into_inner().expect("lock");
    v.sort_by_key(|x| x.0);
    v.into_iter().map(|x| x.1).collect()
}

fn play(nets: &Nets, start: &Start, cfg: &Config, world: u64, dump: Option<&dump::Dump>) -> R<serde_json::Value> {
    let t = Instant::now();
    let mut start = start.clone();
    if world > 0 {
        if let Some(cs) = start.rm.combat.as_mut() { sts2_core::blindfold::blindfold_root(cs, world); }
    }
    let mut f = start.fight(nets)?;
    let base = Baseline::of(&f.cs);
    let mut st = Stats::default();
    let mut n = 0u64;
    let mut plan = Vec::new();
    while f.pending().is_some() && n < 1000 {
        let c = choose(nets, &mut f, &base, cfg, fnv(&start.id) ^ (world << 40) ^ n, &plan, &mut st)?;
        // Every searched decision, and one in four of the others.
        if let Some(d) = dump {
            if !c.edge.is_empty() || n % 4 == 0 { d.write(fnv(&start.id), f.base.room, f.base.act, &c)?; }
        }
        let round = f.cs.round;
        f.apply_class(c.class)?;
        plan = if f.cs.round == round { c.tail } else { Vec::new() };
        n += 1;
    }
    let end = base.end(&f.cs, &cfg.prices);
    Ok(serde_json::json!({"id": start.id, "world": world, "act": f.base.act, "room": f.base.room,
        "encounter": f.base.encounter_id, "hp0": f.base.rm.run_state.current_hp, "end": end, "stats": st, "s": t.elapsed().as_secs_f64()}))
}

/// A move's key in words: `Bash+ on enemy 0`.
fn words(key: &str) -> String {
    use serde_json::Value;
    fn name(id: &str) -> String {
        let id = id.strip_suffix("_CARD").unwrap_or(id);
        id.split('_').map(|w| w[..1].to_owned() + &w[1..].to_lowercase()).collect::<Vec<_>>().join(" ")
    }
    fn card(v: &Value) -> Option<String> {
        let c: Value = serde_json::from_str(v.as_str()?).ok()?;
        Some(name(c.get("id")?.as_str()?) + if c.get("upgraded") == Some(&Value::Bool(true)) { "+" } else { "" })
    }
    let say = |v: &Value| -> Option<String> {
        let on = v.get(2).and_then(Value::as_i64).map_or_else(String::new, |t| format!(" on enemy {t}"));
        Some(match v.get(0)?.as_str()? {
            "play" => card(v.get(1)?)? + &on,
            "potion" => format!("drink {}{on}", name(v.get(1)?.as_str()?)),
            "END_TURN" => "end turn".into(),
            "choose" => {
                let picks: Vec<String> = v.get(2)?.as_array()?.iter().map(|k| card(k).unwrap_or_else(|| k.to_string())).collect();
                if picks.is_empty() { "choose nothing".into() } else { format!("choose {}", picks.join(", ")) }
            }
            _ => return None,
        })
    };
    let Ok(v) = serde_json::from_str::<Value>(key) else { return key.into() };
    // A play whose card shows other numbers than usual is wrapped with them.
    let inner = v.get(0).and_then(Value::as_str).and_then(|s| serde_json::from_str::<Value>(s).ok());
    say(inner.as_ref().unwrap_or(&v)).unwrap_or_else(|| key.into())
}

/// The visible board in one line.
fn board(cs: &sts2_core::CombatState) -> R<String> {
    let d = sts2_e2e::snapshot::state_dict(cs)?;
    let p = &d["player"];
    let foes: Vec<String> = d["encounter"].as_array().into_iter().flatten().enumerate().filter(|(_, e)| e["is_dead"] != true).map(|(i, e)| {
        let does: Vec<String> = e["intents"].as_array().into_iter().flatten().map(|t| {
            let n = t["effective_amount"].as_i64().map_or_else(String::new, |n| format!(" {n}"));
            let hits = t["times"].as_i64().filter(|&h| h > 1).map_or_else(String::new, |h| format!("x{h}"));
            t["kind"].as_str().unwrap_or("?").to_lowercase() + &n + &hits
        }).collect();
        format!("enemy {i} {} {} HP ({})", e["kind"].as_str().unwrap_or("?"), e["hp"], does.join(", "))
    }).collect();
    Ok(format!("{} HP, {} energy; {}", p["hp"], p["energy"], foes.join("; ")))
}

/// Play the fights of a file one after the other and print every decision.
fn show(nets: &Nets, path: &str, cfg: &Config) -> R<()> {
    let _tables = sts2_e2e::build::Scope::enter(nets.up.build()?);
    for l in std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?.lines().filter(|l| !l.trim().is_empty()) {
        let s: Scenario = serde_json::from_str(l).map_err(|e| e.to_string())?;
        let start = s.start()?;
        let mut f = start.fight(nets)?;
        let base = Baseline::of(&f.cs);
        println!("{}: {} against {}, act {}", s.id, s.character, s.encounter, s.act);
        let (mut st, mut n, mut plan, mut round) = (Stats::default(), 0u64, Vec::new(), None);
        while f.pending().is_some() && n < 1000 {
            if round != Some(f.cs.round) {
                round = Some(f.cs.round);
                println!("\nTurn {}: {}", f.cs.round, board(&f.cs)?);
            }
            let c = choose(nets, &mut f, &base, cfg, fnv(&start.id) ^ n, &plan, &mut st)?;
            let keys = fight::class_keys(f.pending().ok_or("no decision")?);
            let tried = |k: usize| c.tried.iter().find(|t| t.0 == k);
            print!("  {}", words(&keys[c.class]));
            match (tried(c.class), tried(c.net)) {
                (Some(a), Some(b)) if c.class != c.net => print!("   [won {:.0}% of {} playouts, worth {:+.3} over the network's pick, {}]", 100.0 * a.3, a.1, a.2 - b.2, words(&keys[c.net])),
                (Some(a), _) => print!("   [won {:.0}% of {} playouts]", 100.0 * a.3, a.1),
                _ => {}
            }
            println!();
            let now = f.cs.round;
            f.apply_class(c.class)?;
            plan = if f.cs.round == now { c.tail } else { Vec::new() };
            n += 1;
        }
        let e = base.end(&f.cs, &cfg.prices);
        println!("\n{} at {} HP ({:+}), utility {:.2}. {} decisions, {} played out, {} changed.\n", if e.won { "Won" } else { "Lost" }, e.hp, e.hp_delta, e.utility, st.decisions, st.searched, st.flips);
    }
    Ok(())
}

fn fnv(s: &str) -> u64 { s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)) }

fn check(nets: &Nets, seeds: usize) -> R<()> {
    let t = Instant::now();
    let runs = par(8, seeds, nets, |i| capture_run(nets, 900_000 + i as i64, "Ironclad"));
    let mut rows: Vec<PolicyRow> = Vec::new();
    let mut wins = 0;
    let _tables = sts2_e2e::build::Scope::enter(nets.up.build()?);
    for r in runs {
        let (starts, won) = r?;
        wins += usize::from(won);
        for s in starts { let mut f = s.fight(nets)?; if f.pending().is_some() { rows.push(encode(&mut f)?.into()); } }
    }
    println!("{seeds} greedy runs in {:.1}s, {wins} won; {} fight starts", t.elapsed().as_secs_f64(), rows.len());
    let toks: usize = rows.iter().map(|r| r.sec.len()).sum();
    println!("tokens per row: {:.0}", toks as f64 / rows.len() as f64);
    if nets.fast.len() > 1 { return Err("check: one network at a time".into()); }
    let t = Instant::now();
    let slow: Vec<Vec<f32>> = rows.iter().map(|r| nets.up.try_logits(r)).collect::<R<_>>()?;
    println!("upstream forward: {:.2} ms/row", 1e3 * t.elapsed().as_secs_f64() / rows.len() as f64);
    for b in [1, 8, 32] {
        let t = Instant::now();
        let mut worst = 0.0f32;
        let mut same = 0;
        for (r, s) in rows.chunks(b).zip(slow.chunks(b)) {
            for (a, s) in nets.logits(r)?.iter().zip(s) {
                same += usize::from(fight::argmax(a) == fight::argmax(s));
                for (x, y) in a.iter().zip(s) { worst = worst.max((x - y).abs()); }
            }
        }
        println!("batch {b}: {:.2} ms/row, same choice {same}/{}, largest logit difference {worst:.1e}", 1e3 * t.elapsed().as_secs_f64() / rows.len() as f64, rows.len());
    }
    let t = Instant::now();
    let reps = 8;
    par(8, reps * rows.len() / 32, nets, |i| { let a = (i * 32) % (rows.len() - 32); nets.logits(&rows[a..a + 32]).map(|_| ()) });
    println!("8 threads, batch 32: {:.2} ms/row overall", 1e3 * t.elapsed().as_secs_f64() / ((reps * rows.len() / 32) * 32) as f64);
    Ok(())
}

fn bench(nets: &Nets, out: &str, args: &[String]) -> R<()> {
    let (mut runs, mut per_run, mut scen, mut limit, mut threads, mut repeat) = ((0i64, 0usize), 0usize, None, usize::MAX, 8usize, 1u64);
    let mut configs: Vec<(String, Config)> = Vec::new();
    let mut dump = None;
    let mut it = args.iter();
    while let Some(k) = it.next() {
        let v = it.next().ok_or_else(|| format!("{k} needs a value"))?;
        let num = || v.parse::<usize>().map_err(|e| format!("{k} {v}: {e}"));
        match k.as_str() {
            "--runs" => { let (a, b) = v.split_once(':').ok_or("--runs START:N")?; runs = (a.parse().map_err(|_| "--runs")?, b.parse().map_err(|_| "--runs")?); }
            "--per-run" => per_run = num()?,
            "--scenarios" => scen = Some(v.clone()),
            "--limit" => limit = num()?,
            "--threads" => threads = num()?,
            "--dump" => dump = Some(dump::Dump::create(v)?),
            "--repeat" => repeat = num()? as u64,
            "--config" => { let (n, j) = v.split_once('=').ok_or("--config NAME=JSON")?; configs.push((n.into(), serde_json::from_str(j).map_err(|e| format!("{n}: {e}"))?)); }
            _ => return Err(format!("unknown option {k}")),
        }
    }
    let mut starts: Vec<Start> = Vec::new();
    for r in par(threads, runs.1, nets, |i| capture_run(nets, runs.0 + i as i64, "Ironclad")) {
        let (mut s, _) = r?;
        if per_run > 0 && s.len() > per_run {
            s.sort_by_key(|x| fnv(&x.id));
            s.truncate(per_run);
        }
        starts.extend(s);
    }
    if let Some(p) = scen {
        for l in std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}"))?.lines().filter(|l| !l.trim().is_empty()) {
            let s: Scenario = serde_json::from_str(l).map_err(|e| e.to_string())?;
            starts.push(s.start()?);
        }
    }
    starts.truncate(limit);
    let n = starts.len() * repeat as usize;
    eprintln!("{} fights x {repeat} worlds x {} configurations", starts.len(), configs.len());
    let f = Mutex::new(std::fs::File::create(out).map_err(|e| format!("{out}: {e}"))?);
    let t = Instant::now();
    let done = AtomicUsize::new(0);
    par(threads, n * configs.len(), nets, |i| {
        let (name, cfg) = &configs[i % configs.len()];
        let j = i / configs.len();
        let (s, w) = (&starts[j % starts.len()], (j / starts.len()) as u64);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| play(nets, s, cfg, w, dump.as_ref()))).unwrap_or_else(|_| Err("panic".into()));
        let mut v = r.unwrap_or_else(|e| serde_json::json!({"id": s.id, "world": w, "error": e}));
        v["config"] = name.clone().into();
        writeln!(f.lock().expect("lock"), "{v}").expect("write");
        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        if d % 200 == 0 { eprintln!("{d}/{} after {:.0}s", n * configs.len(), t.elapsed().as_secs_f64()); }
    });
    if let Some(d) = &dump { d.flush()?; }
    eprintln!("done in {:.0}s", t.elapsed().as_secs_f64());
    Ok(())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let r = (|| -> R<()> {
        let nets = Nets::load(a.get(1).ok_or("usage: combat-bot check|bench WEIGHTS ...")?)?;
        match a[0].as_str() {
            "check" => check(&nets, a.get(2).and_then(|s| s.parse().ok()).unwrap_or(8)),
            "play" => {
                let cfg = match a.get(3) { Some(j) => serde_json::from_str(j).map_err(|e| e.to_string())?, None => Config::player() };
                show(&nets, a.get(2).ok_or("play WEIGHTS FIGHTS.jsonl [CONFIG]")?, &cfg)
            }
            "bench" => bench(&nets, a.get(2).ok_or("bench WEIGHTS OUT.jsonl ...")?, &a[3..]),
            c => Err(format!("unknown command {c}")),
        }
    })();
    if let Err(e) = r { eprintln!("error: {e}"); std::process::exit(1); }
}

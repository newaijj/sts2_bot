//! Training rows: what the network saw at a decision, what it preferred, and
//! what the search measured. `train/rows.py` reads them.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::Mutex;

use crate::search::Choice;

pub const MAGIC: u32 = 0x5432_5253;

pub struct Dump(Mutex<BufWriter<File>>);

fn put<const N: usize>(b: &mut Vec<u8>, v: impl IntoIterator<Item = [u8; N]>) { for x in v { b.extend_from_slice(&x); } }

impl Dump {
    pub fn create(path: &str) -> Result<Self, String> {
        Ok(Self(Mutex::new(BufWriter::new(File::create(path).map_err(|e| format!("{path}: {e}"))?))))
    }

    /// One record: ten `u32` counts and flags, then the arrays in order.
    pub fn write(&self, fight: u64, room: &str, act: u8, c: &Choice) -> Result<(), String> {
        let r = &c.row;
        let (nt, na, np) = (r.sec.len(), r.cls_tok.len(), r.pool_tok.len());
        let nz: Vec<(u32, u16)> = r.cont.iter().enumerate().filter(|x| *x.1 != 0).map(|(i, &v)| (i as u32, v)).collect();
        let room = match room { "boss" => 2, "elite" => 1, _ => 0 };
        let head = [MAGIC, nt as u32, na as u32, np as u32, nz.len() as u32, c.edge.len() as u32,
            fight as u32, room, u32::from(act), c.net as u32];
        let mut b = Vec::with_capacity(40 + nt * 66 + nz.len() * 6 + na * 7 + np * 6 + c.edge.len() * 16);
        put(&mut b, head.map(u32::to_le_bytes));
        put(&mut b, r.cat.iter().map(|x| x.to_le_bytes()));
        put(&mut b, nz.iter().map(|x| x.0.to_le_bytes()));
        put(&mut b, nz.iter().map(|x| x.1.to_le_bytes()));
        b.extend_from_slice(&r.sec);
        b.extend_from_slice(&r.tok_flags);
        put(&mut b, r.cls_tok.iter().map(|x| x.to_le_bytes()));
        b.extend_from_slice(&r.cls_kind);
        put(&mut b, r.pool_tok.iter().map(|x| x.to_le_bytes()));
        put(&mut b, r.pool_vid.iter().map(|x| x.to_le_bytes()));
        put(&mut b, r.pool_w.iter().map(|x| x.to_le_bytes()));
        put(&mut b, c.probs.iter().map(|x| (*x as f32).to_le_bytes()));
        put(&mut b, c.edge.iter().map(|x| (x.0 as f32).to_le_bytes()));
        put(&mut b, c.edge.iter().map(|x| (x.1 as f32).to_le_bytes()));
        put(&mut b, c.edge.iter().map(|x| (x.2 as f32).to_le_bytes()));
        put(&mut b, c.edge.iter().map(|x| (x.3 as f32).to_le_bytes()));
        self.0.lock().map_err(|e| e.to_string())?.write_all(&b).map_err(|e| e.to_string())
    }

    pub fn flush(&self) -> Result<(), String> { self.0.lock().map_err(|e| e.to_string())?.flush().map_err(|e| e.to_string()) }
}

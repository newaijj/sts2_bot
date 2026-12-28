//! Batched policy forward on Apple's Accelerate BLAS.
//!
//! The same function as upstream `sts2_e2e::net::E2eNet::try_logits` (one row
//! at a time, plain Rust), computed for many rows in one call so a search can
//! afford thousands of evaluations. `check` in `main.rs` compares the two.

use serde::Deserialize;
use sts2_e2e::net::{f16_to_f32, LayoutHeader, NetDims, PolicyRow};

type R<T> = Result<T, String>;

const NO_TRANS: i32 = 111;
const TRANS: i32 = 112;
const ROW_MAJOR: i32 = 101;

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn cblas_sgemm(
        order: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f32,
        a: *const f32, lda: i32, b: *const f32, ldb: i32, beta: f32, c: *mut f32, ldc: i32,
    );
    fn vvexpf(y: *mut f32, x: *const f32, n: *const i32);
}

fn exp_in_place(x: &mut [f32]) {
    let n = x.len() as i32;
    let p = x.as_mut_ptr();
    // SAFETY: vForce allows the input and output to be the same array.
    unsafe { vvexpf(p, p, &n) }
}

#[derive(Deserialize)]
struct Entry { name: String, shape: Vec<usize>, offset: usize }

#[derive(Deserialize)]
struct Header { format: String, net: NetDims, layout: LayoutHeader, tensors: Vec<Entry>, data_bytes: usize }

/// `[n_out, n_in]` row-major weight and an optional bias.
struct Lin { w: Vec<f32>, b: Option<Vec<f32>>, ni: usize, no: usize }

impl Lin {
    /// `y[m, no] = x[m, ni] W^T + b`.
    fn fwd(&self, x: &[f32], m: usize, y: &mut [f32]) {
        assert!(x.len() >= m * self.ni && y.len() >= m * self.no);
        if m == 0 { return; }
        // SAFETY: the sizes are checked above and in `Weights::lin`.
        unsafe {
            cblas_sgemm(ROW_MAJOR, NO_TRANS, TRANS, m as i32, self.no as i32, self.ni as i32, 1.0,
                x.as_ptr(), self.ni as i32, self.w.as_ptr(), self.ni as i32, 0.0,
                y.as_mut_ptr(), self.no as i32);
        }
        if let Some(b) = &self.b {
            for r in y[..m * self.no].chunks_exact_mut(self.no) { add(r, b); }
        }
    }
}

struct Block { n1: Vec<f32>, qkv: Lin, out: Lin, n2: Vec<f32>, w1: Lin, v: Lin, w2: Lin }
struct Head { opt: Lin, state: Lin, kind: Lin, out: Lin }

/// The policy half of the network.
pub struct FastNet {
    net: NetDims,
    l: LayoutHeader,
    id_gain: Vec<f32>, pool_gain: Vec<f32>, prior: Vec<f32>, ids: Vec<f32>, small: Vec<f32>, sec: Vec<f32>,
    num_inp: Lin, num_out: Lin, blocks: Vec<Block>, norm: Vec<f32>, kind: Vec<f32>,
    combat: Head, ooc: Head,
}

fn add(y: &mut [f32], x: &[f32]) { for (a, &b) in y.iter_mut().zip(x) { *a += b; } }
fn axpy(y: &mut [f32], k: f32, x: &[f32]) { for (a, &b) in y.iter_mut().zip(x) { *a += k * b; } }

/// `x / (1 + exp(-x))`, elementwise; `tmp` is scratch of the same length.
fn silu(x: &mut [f32], tmp: &mut Vec<f32>) {
    tmp.clear();
    tmp.extend(x.iter().map(|v| -v));
    exp_in_place(tmp);
    for (a, &e) in x.iter_mut().zip(tmp.iter()) { *a /= 1.0 + e; }
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let d = w.len();
    for (xr, o) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let mut acc = [0.0f32; 8];
        for c in xr.chunks_exact(8) { for (a, &v) in acc.iter_mut().zip(c) { *a += v * v; } }
        let r = 1.0 / (acc.iter().sum::<f32>() / d as f32 + eps).sqrt();
        for ((o, &a), &g) in o.iter_mut().zip(xr).zip(w) { *o = a * r * g; }
    }
}

struct Weights<'a> { data: &'a [u8], t: &'a [Entry] }

impl Weights<'_> {
    fn get(&self, name: &str, shape: &[usize]) -> R<Vec<f32>> {
        let e = self.t.iter().find(|e| e.name == name).ok_or_else(|| format!("missing tensor {name}"))?;
        if e.shape != shape { return Err(format!("{name}: shape {:?}, expected {shape:?}", e.shape)); }
        let n: usize = shape.iter().product();
        let b = self.data.get(e.offset..e.offset + 4 * n).ok_or_else(|| format!("{name}: outside the file"))?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    fn lin(&self, name: &str, ni: usize, no: usize, bias: bool) -> R<Lin> {
        let b = if bias { Some(self.get(&format!("{name}.bias"), &[no])?) } else { None };
        Ok(Lin { w: self.get(&format!("{name}.weight"), &[no, ni])?, b, ni, no })
    }
    fn head(&self, n: &str, d: usize, h: usize) -> R<Head> {
        Ok(Head {
            opt: self.lin(&format!("{n}.opt"), d, h, true)?,
            state: self.lin(&format!("{n}.state"), d, h, false)?,
            kind: self.lin(&format!("{n}.kind"), d, h, false)?,
            out: self.lin(&format!("{n}.out"), h, 1, true)?,
        })
    }
}

/// One row's place in the batch.
struct Span { start: usize, n: usize, cls: Vec<usize> }

impl FastNet {
    /// Load an `.e2ew` file (upstream's format: magic, version, JSON, floats).
    pub fn from_bytes(b: &[u8]) -> R<Self> {
        if b.len() < 12 || &b[..4] != b"E2EW" { return Err("not an .e2ew file".into()); }
        let hl = u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize;
        let h: Header = serde_json::from_slice(b.get(12..12 + hl).ok_or("truncated header")?).map_err(|e| e.to_string())?;
        let data = &b[12 + hl..];
        if h.format != "e2ew/1" || data.len() != h.data_bytes { return Err("unsupported or truncated .e2ew".into()); }
        let w = Weights { data, t: &h.tensors };
        let (n, l) = (h.net, h.layout);
        let d = n.dim;
        let blocks = (0..n.n_layers).map(|i| {
            let p = format!("blocks.{i}");
            Ok(Block {
                n1: w.get(&format!("{p}.n1.weight"), &[d])?,
                qkv: w.lin(&format!("{p}.qkv"), d, 3 * d, false)?,
                out: w.lin(&format!("{p}.out"), d, d, false)?,
                n2: w.get(&format!("{p}.n2.weight"), &[d])?,
                w1: w.lin(&format!("{p}.w1"), d, n.ffn, false)?,
                v: w.lin(&format!("{p}.v"), d, n.ffn, false)?,
                w2: w.lin(&format!("{p}.w2"), n.ffn, d, false)?,
            })
        }).collect::<R<Vec<_>>>()?;
        let small_rows = 1 + l.small_sizes.iter().sum::<usize>();
        Ok(Self {
            id_gain: w.get("id_gain", &[4, d])?,
            pool_gain: w.get("pool_gain", &[d])?,
            prior: w.get("prior", &[l.vocab_rows, l.n_prior])?,
            ids: w.get("ids.weight", &[l.vocab_rows, d])?,
            small: w.get("small.weight", &[small_rows, d])?,
            sec: w.get("sec.weight", &[l.n_section, d])?,
            num_inp: w.lin("num.inp", l.n_cont + l.n_prior, n.num_hidden, true)?,
            num_out: w.lin("num.out", n.num_hidden, d, true)?,
            blocks,
            norm: w.get("norm.weight", &[d])?,
            kind: w.get("kind.weight", &[l.n_kind, d])?,
            combat: w.head("head_combat", d, n.head_hidden)?,
            ooc: w.head("head_ooc", d, n.head_hidden)?,
            net: n, l,
        })
    }

    fn id(&self, v: i16) -> R<usize> {
        usize::try_from(v).ok().filter(|&i| i < self.l.vocab_rows).ok_or_else(|| format!("id {v} out of range"))
    }

    /// Append one row's embedded tokens to `x` and its stem inputs to `stem`.
    fn embed(&self, row: &PolicyRow, x: &mut Vec<f32>, stem: &mut Vec<f32>) -> R<Span> {
        let (l, d) = (&self.l, self.net.dim);
        let nt = row.sec.len();
        if nt == 0 || row.cat.len() != nt * l.n_cat || row.cont.len() != nt * l.n_cont || row.tok_flags.len() != nt {
            return Err("row: inconsistent token arrays".into());
        }
        let start = x.len() / d;
        let mut newpos = vec![usize::MAX; nt];
        let si = l.n_cont + l.n_prior;
        let mut n = 0;
        for g in 0..nt {
            if row.tok_flags[g] & l.tf_hidden != 0 { continue; }
            newpos[g] = n;
            n += 1;
            let cat = &row.cat[g * l.n_cat..(g + 1) * l.n_cat];
            let s = usize::from(row.sec[g]);
            if s >= l.n_section { return Err("row: section out of range".into()); }
            let at = x.len();
            x.extend_from_slice(&self.sec[s * d..(s + 1) * d]);
            let xr = &mut x[at..];
            for (k, &col) in l.id_cols.iter().enumerate() {
                let id = self.id(cat[col])?;
                let (e, gn) = (&self.ids[id * d..(id + 1) * d], &self.id_gain[k * d..(k + 1) * d]);
                for ((o, &a), &b) in xr.iter_mut().zip(e).zip(gn) { *o += a * b; }
            }
            for (i, &col) in l.small_cols.iter().enumerate() {
                let v = i64::from(cat[col]);
                if v < 0 || v as usize >= l.small_sizes[i] { return Err(format!("row: column {col} value {v}")); }
                if v == l.small_absent[i] { continue; }
                let r = v as usize + l.small_offsets[i];
                add(xr, &self.small[r * d..(r + 1) * d]);
            }
            stem.extend(row.cont[g * l.n_cont..(g + 1) * l.n_cont].iter().map(|&h| f16_to_f32(h)));
            let m = self.id(cat[l.main_col])?;
            stem.extend_from_slice(&self.prior[m * l.n_prior..(m + 1) * l.n_prior]);
        }
        if newpos[0] != 0 { return Err("row: token 0 is hidden".into()); }
        // Pools: a pooled token gets the weighted mean of its entries.
        let np = row.pool_tok.len();
        let mut done = vec![false; nt];
        let (mut pe, mut pp) = (vec![0.0f32; d], vec![0.0f32; l.n_prior]);
        for i in 0..np {
            let pt = usize::from(row.pool_tok[i]);
            let p = *newpos.get(pt).filter(|&&p| p != usize::MAX).ok_or("row: bad pool token")?;
            if std::mem::replace(&mut done[pt], true) { continue; }
            pe.fill(0.0);
            pp.fill(0.0);
            let mut ws = 0.0f32;
            for j in (i..np).filter(|&j| usize::from(row.pool_tok[j]) == pt) {
                let vid = usize::from(row.pool_vid[j]);
                if vid == 0 || vid >= l.vocab_rows { return Err("row: pool id out of range".into()); }
                let w = f16_to_f32(row.pool_w[j]);
                ws += w;
                axpy(&mut pe, w, &self.ids[vid * d..(vid + 1) * d]);
                axpy(&mut pp, w, &self.prior[vid * l.n_prior..(vid + 1) * l.n_prior]);
            }
            let w = ws.max(1.0);
            let a = (start + p) * d;
            for ((o, &v), &g) in x[a..a + d].iter_mut().zip(&pe).zip(&self.pool_gain) { *o += v / w * g; }
            let a = (start + p) * si + l.n_cont;
            for (o, &v) in stem[a..a + l.n_prior].iter_mut().zip(&pp) { *o += v / w; }
        }
        let cls = row.cls_tok.iter().map(|&c| {
            newpos.get(usize::from(c)).copied().filter(|&p| p != usize::MAX).ok_or_else(|| "row: bad class token".to_owned())
        }).collect::<R<Vec<_>>>()?;
        if cls.is_empty() || row.cls_kind.len() != cls.len() || row.cls_kind.iter().any(|&k| usize::from(k) >= l.n_kind) {
            return Err("row: bad classes".into());
        }
        Ok(Span { start, n, cls })
    }

    /// The logits of every row's merged classes.
    pub fn logits(&self, rows: &[PolicyRow]) -> R<Vec<Vec<f32>>> {
        if rows.is_empty() { return Ok(Vec::new()); }
        let (d, eps) = (self.net.dim, self.l.rmsnorm_eps);
        let (mut x, mut stem) = (Vec::new(), Vec::new());
        let spans = rows.iter().map(|r| self.embed(r, &mut x, &mut stem)).collect::<R<Vec<_>>>()?;
        let nn = x.len() / d;
        let mut tmp = Vec::new();
        for v in &mut stem { *v = if *v == 0.0 { 0.0 } else { v.signum() * v.abs().ln_1p() }; }
        let mut hid = vec![0.0f32; nn * self.num_inp.no];
        self.num_inp.fwd(&stem, nn, &mut hid);
        silu(&mut hid, &mut tmp);
        let mut h = vec![0.0f32; nn * d];
        self.num_out.fwd(&hid, nn, &mut h);
        add(&mut x, &h);

        // The rows the heads read: every row's token 0 and class tokens.
        let mut want: Vec<Vec<usize>> = Vec::with_capacity(rows.len());
        for s in &spans {
            let mut w: Vec<usize> = std::iter::once(0).chain(s.cls.iter().copied()).collect();
            w.sort_unstable();
            w.dedup();
            want.push(w);
        }
        let heads = self.net.n_heads;
        let hd = d / heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let f = self.net.ffn;
        let mut qkv = vec![0.0f32; nn * 3 * d];
        let last = self.blocks.len() - 1;
        let mut scores: Vec<f32> = Vec::new();
        let mut q_sel: Vec<f32> = Vec::new();
        for (bi, b) in self.blocks.iter().enumerate() {
            rmsnorm(&x, &b.n1, eps, &mut h);
            b.qkv.fwd(&h, nn, &mut qkv);
            let sel = bi == last;
            let m: usize = if sel { want.iter().map(Vec::len).sum() } else { nn };
            let mut att = vec![0.0f32; m * d];
            let mut at = 0;
            for (s, w) in spans.iter().zip(&want) {
                let base = &qkv[s.start * 3 * d..(s.start + s.n) * 3 * d];
                let nq = if sel { w.len() } else { s.n };
                let (q, ldq): (&[f32], usize) = if sel {
                    q_sel.clear();
                    for &t in w { q_sel.extend_from_slice(&base[t * 3 * d..t * 3 * d + d]); }
                    (&q_sel, d)
                } else { (base, 3 * d) };
                scores.resize(nq * s.n, 0.0);
                for hx in 0..heads {
                    let o = hx * hd;
                    // SAFETY: q holds nq rows of stride ldq, base s.n rows of
                    // stride 3d, and every head offset plus hd stays in a row.
                    unsafe {
                        cblas_sgemm(ROW_MAJOR, NO_TRANS, TRANS, nq as i32, s.n as i32, hd as i32, scale,
                            q[o..].as_ptr(), ldq as i32, base[d + o..].as_ptr(), (3 * d) as i32, 0.0,
                            scores.as_mut_ptr(), s.n as i32);
                    }
                    for r in scores[..nq * s.n].chunks_exact_mut(s.n) {
                        let mx = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        for v in r.iter_mut() { *v -= mx; }
                    }
                    exp_in_place(&mut scores[..nq * s.n]);
                    for r in scores[..nq * s.n].chunks_exact_mut(s.n) {
                        let inv = 1.0 / r.iter().sum::<f32>();
                        for v in r.iter_mut() { *v *= inv; }
                    }
                    // SAFETY: as above; att has nq rows of stride d from `at`.
                    unsafe {
                        cblas_sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nq as i32, hd as i32, s.n as i32, 1.0,
                            scores.as_ptr(), s.n as i32, base[2 * d + o..].as_ptr(), (3 * d) as i32, 0.0,
                            att[at * d + o..].as_mut_ptr(), d as i32);
                    }
                }
                at += nq;
            }
            let mut proj = vec![0.0f32; m * d];
            b.out.fwd(&att, m, &mut proj);
            if sel {
                // Keep only the rows that are read from here on.
                let mut kept = Vec::with_capacity(m * d);
                for (s, w) in spans.iter().zip(&want) {
                    for &t in w { kept.extend_from_slice(&x[(s.start + t) * d..(s.start + t + 1) * d]); }
                }
                x = kept;
            }
            add(&mut x, &proj);
            let mut h2 = vec![0.0f32; m * d];
            rmsnorm(&x, &b.n2, eps, &mut h2);
            let (mut a, mut v) = (vec![0.0f32; m * f], vec![0.0f32; m * f]);
            b.w1.fwd(&h2, m, &mut a);
            b.v.fwd(&h2, m, &mut v);
            silu(&mut a, &mut tmp);
            for (a, &v) in a.iter_mut().zip(&v) { *a *= v; }
            b.w2.fwd(&a, m, &mut proj);
            add(&mut x, &proj);
        }

        let mut hn = vec![0.0f32; x.len()];
        rmsnorm(&x, &self.norm, eps, &mut hn);
        let mut out = Vec::with_capacity(rows.len());
        let mut at = 0;
        for ((row, s), w) in rows.iter().zip(&spans).zip(&want) {
            let head = if row.is_combat { &self.combat } else { &self.ooc };
            let (na, hh) = (s.cls.len(), head.opt.no);
            let hr = &hn[at * d..(at + w.len()) * d];
            at += w.len();
            let mut st = vec![0.0f32; hh];
            head.state.fwd(&hr[..d], 1, &mut st);
            let (mut hc, mut kc) = (Vec::with_capacity(na * d), Vec::with_capacity(na * d));
            for (&p, &k) in s.cls.iter().zip(&row.cls_kind) {
                let i = w.binary_search(&p).map_err(|_| "row: class not kept".to_owned())?;
                hc.extend_from_slice(&hr[i * d..(i + 1) * d]);
                let k = usize::from(k);
                kc.extend_from_slice(&self.kind[k * d..(k + 1) * d]);
            }
            let (mut z, mut zk) = (vec![0.0f32; na * hh], vec![0.0f32; na * hh]);
            head.opt.fwd(&hc, na, &mut z);
            head.kind.fwd(&kc, na, &mut zk);
            for (r, k) in z.chunks_exact_mut(hh).zip(zk.chunks_exact(hh)) {
                add(r, k);
                add(r, &st);
            }
            silu(&mut z, &mut tmp);
            let mut lo = vec![0.0f32; na];
            head.out.fwd(&z, na, &mut lo);
            out.push(lo);
        }
        Ok(out)
    }
}

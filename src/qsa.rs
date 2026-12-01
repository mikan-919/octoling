//! Qwen Sparse Attention (QSA Indexer) の `QSAW` v1 リーダーと CPU 参照実装。
//!
//! 形式は `Tamanekokko/Strata` (`tools/qsa/train_qsa_modal_v3.py`, `inkling2_engine.cu`) に合わせている。
//!
//! ## `QSAW` v1 バイナリ構造 (すべてリトルエンディアン)
//! - ヘッダ (32 バイト):
//!   - `magic: u32 = 0x51534157` (`QSAW`)
//!   - `version: u32 = 1`
//!   - `n_full: i32` (全注意仮想層の数。Inkling-2-Mini では 8)
//!   - `n_embd: i32` (2304)
//!   - `h_idx: i32` (4)
//!   - `d_idx: i32` (128)
//!   - `blk_sz: i32` (4)
//!   - `rope_theta: f32` (0.0 なら NoPE)
//! - `full_vls: [i32; n_full]` (実行順の仮想層番号。Inkling-2-Mini では `[5, 11, 17, 23, 29, 35, 41, 47]`)
//! - 各層 (`0..n_full`):
//!   - `wq`: FP16 `[h_idx * d_idx, n_embd]`
//!   - `wk`: FP16 `[d_idx, n_embd]`
//!   - `q_norm_w`: F32 `[d_idx]`
//!   - `k_norm_w`: F32 `[d_idx]`
//!   - `w_head`: F32 `[h_idx]`

use crate::model::{CORE, D, EPS, N_LAYER, N_SLOT, PASSES};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

pub const MAGIC: u32 = 0x5153_4157;
pub const VERSION: u32 = 1;
pub const H_IDX: usize = 4;
pub const D_IDX: usize = 128;
pub const BLK_SZ: usize = 4;
pub const DEFAULT_BUDGET: usize = 4096;
pub const DEFAULT_LOCAL: usize = 256;
pub const DEFAULT_SINK: usize = 16;

/// QSA の疎注意パラメータ。`OCTO_QSA_BUDGET` / `OCTO_QSA_LOCAL` / `OCTO_QSA_SINK` または CLI フラグで指定する。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaConfig {
    pub budget_tokens: usize,
    pub local_tokens: usize,
    pub sink_tokens: usize,
}

impl Default for QsaConfig {
    fn default() -> Self {
        Self { budget_tokens: DEFAULT_BUDGET, local_tokens: DEFAULT_LOCAL, sink_tokens: DEFAULT_SINK }
    }
}

impl QsaConfig {
    /// 環境変数 (`OCTO_QSA_BUDGET`, `OCTO_QSA_LOCAL`, `OCTO_QSA_SINK`) から設定を読む
    pub fn from_env() -> Self {
        let parse = |name: &str, default: usize| -> usize {
            std::env::var(name).ok().map_or(default, |s| s.parse().unwrap_or_else(|_| panic!("{name} は非負整数 ({s})")))
        };
        Self {
            budget_tokens: parse("OCTO_QSA_BUDGET", DEFAULT_BUDGET),
            local_tokens: parse("OCTO_QSA_LOCAL", DEFAULT_LOCAL),
            sink_tokens: parse("OCTO_QSA_SINK", DEFAULT_SINK),
        }
    }

    /// 予算に相当するブロック数 (最小 16 ブロック = 64 トークン)
    pub fn k_blocks(self, blk_sz: usize) -> usize {
        (self.budget_tokens / blk_sz).max(16)
    }

    /// 先頭から常に保持する sink ブロック数
    pub fn sink_blocks(self, blk_sz: usize) -> usize {
        (self.sink_tokens / blk_sz).min(self.k_blocks(blk_sz))
    }

    /// 末尾から常に保持する local ブロック数 (sink と合わせて k_blocks を超えないよう丸める)
    pub fn local_blocks(self, blk_sz: usize) -> usize {
        (self.local_tokens / blk_sz).min(self.k_blocks(blk_sz).saturating_sub(self.sink_blocks(blk_sz)))
    }
}

/// 1 仮想全注意層ぶんの QSA Indexer 重み
pub struct QsaLayer {
    pub wq: Vec<u16>,       // [h_idx * d_idx, n_embd] IEEE 754 FP16
    pub wk: Vec<u16>,       // [d_idx, n_embd] IEEE 754 FP16
    pub q_norm_w: Vec<f32>, // [d_idx]
    pub k_norm_w: Vec<f32>, // [d_idx]
    pub w_head: Vec<f32>,   // [h_idx]
}

/// 読み込んだ `QSAW` v1 インデクサ全体
pub struct QsaIndexer {
    pub n_full: usize,
    pub n_embd: usize,
    pub h_idx: usize,
    pub d_idx: usize,
    pub blk_sz: usize,
    pub rope_theta: f32,
    pub full_vls: Vec<usize>,
    pub layers: Vec<QsaLayer>,
    pub cfg: QsaConfig,
}

/// CPU 参照実行用の 1 層ぶんの QSA キー状態
#[derive(Clone, Default)]
pub struct QsaCpuLayerState {
    pub k_tail: Vec<Vec<f32>>, // [4][D]
    pub k_comp: Vec<Vec<u16>>, // [n_blocks][d_idx] FP16
}

/// octoling の内部スロット番号 (`0..48`) を実行順の仮想層番号 (`vl: 0..48`) に変換する。
///
/// octoling の `slots` は `0..24` が物理層 `0..24` (postlude の物理 18..23 がスロット 18..23)、
/// `24..48` がコア 2〜3 周目 (`pass = 1, 2`) に対応する。
/// 一方 `QSAW` の `full_vls` (`[5, 11, 17, 23, 29, 35, 41, 47]`) は実行順の仮想層番号なので、
/// - prelude (`slot 0..6`) → `vl 0..6`
/// - core pass 0 (`slot 6..18`) → `vl 6..18`
/// - core pass 1 (`slot 24..36`) → `vl 18..30`
/// - core pass 2 (`slot 36..48`) → `vl 30..42`
/// - postlude (`slot 18..24`) → `vl 42..48`
///
/// へと対応付ける。
pub fn slot_to_vl(slot: usize) -> usize {
    assert!(slot < N_SLOT, "slot {slot} が範囲外 ({N_SLOT})");
    if slot < CORE.1 {
        slot
    } else if slot < N_LAYER {
        slot + (PASSES - 1) * (CORE.1 - CORE.0)
    } else {
        slot - (N_LAYER - CORE.1)
    }
}

/// ファイルの先頭 8 バイトが `QSAW` v1 か判定する
pub fn is_qsaw(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut hdr = [0u8; 8];
    if f.read_exact(&mut hdr).is_err() {
        return false;
    }
    let magic = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
    let ver = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
    magic == MAGIC && ver == VERSION
}

/// 指定ディレクトリ内の `QSAW` v1 ファイルを探す (名前順で最初のもの)
pub fn find_in_dir(dir: &Path) -> Option<PathBuf> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir).ok()?.filter_map(|e| Some(e.ok()?.path())).collect();
    entries.sort();
    entries.into_iter().find(|p| p.is_file() && p.extension().is_some_and(|ext| ext == "bin" || ext == "qsaw") && is_qsaw(p))
}

/// パス (ファイルまたはディレクトリ) から `QSAW` v1 ファイルのパスを解決する
pub fn resolve_path(path: &Path) -> Result<PathBuf, String> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if path.is_dir() {
        return find_in_dir(path).ok_or_else(|| format!("{} に QSAW v1 ファイルが見つからない", path.display()));
    }
    Err(format!("QSA Indexer が見つからない: {}", path.display()))
}

/// IEEE 754 FP16 → F32
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h as u32 & 0x8000) << 16, (h as u32 >> 10) & 31, h as u32 & 0x3ff);
    let mag = match e {
        0 => m as f32 * f32::powi(2.0, -24),
        31 => f32::from_bits(0x7f80_0000 | (m << 13)),
        _ => f32::from_bits(((e + 112) << 23) | (m << 13)),
    };
    f32::from_bits(mag.to_bits() | s)
}

/// IEEE 754 F32 → FP16 (最近接偶数丸め)
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 255 {
        // Inf / NaN
        let m = if mant != 0 { ((mant >> 13) as u16).max(1) } else { 0 };
        return sign | 0x7c00 | m;
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00; // Inf
    }
    if unbiased < -24 {
        return sign; // 0
    }
    if unbiased < -14 {
        // サブノーマル
        let full = mant | 0x80_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half_bit = 1u32 << (shift - 1);
        let rem = full & ((1u32 << shift) - 1);
        let mut out = full >> shift;
        if rem > half_bit || (rem == half_bit && (out & 1) != 0) {
            out += 1;
        }
        return sign | (out as u16);
    }
    let half_exp = ((unbiased + 15) as u32) << 10;
    let rem = mant & 0x1fff;
    let mut out = half_exp | (mant >> 13);
    if rem > 0x1000 || (rem == 0x1000 && (out & 1) != 0) {
        out += 1;
    }
    sign | (out as u16)
}

fn read_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes(b.try_into().unwrap())
}

fn read_i32(b: &[u8]) -> i32 {
    i32::from_le_bytes(b.try_into().unwrap())
}

fn read_f32(b: &[u8]) -> f32 {
    f32::from_le_bytes(b.try_into().unwrap())
}

impl QsaIndexer {
    /// `QSAW` v1 バイト列を解析する
    pub fn from_bytes(bytes: &[u8], cfg: QsaConfig) -> Result<Self, String> {
        if bytes.len() < 32 {
            return Err(format!("QSAW ヘッダが短すぎる ({} バイト)", bytes.len()));
        }
        let magic = read_u32(&bytes[0..4]);
        let ver = read_u32(&bytes[4..8]);
        if magic != MAGIC {
            return Err(format!("QSAW のマジックが不正: 0x{magic:08x} (期待 0x{MAGIC:08x})"));
        }
        if ver != VERSION {
            return Err(format!("未対応の QSAW バージョン: {ver} (対応は v{VERSION})"));
        }
        let n_full = read_i32(&bytes[8..12]);
        let n_embd = read_i32(&bytes[12..16]);
        let h_idx = read_i32(&bytes[16..20]);
        let d_idx = read_i32(&bytes[20..24]);
        let blk_sz = read_i32(&bytes[24..28]);
        let rope_theta = read_f32(&bytes[28..32]);
        if n_full <= 0 || n_embd as usize != D || h_idx as usize != H_IDX || d_idx as usize != D_IDX || blk_sz as usize != BLK_SZ {
            return Err(format!(
                "QSAW の次元が Inkling-2-Mini と一致しない: n_full={n_full}, n_embd={n_embd} (期待 {D}), h_idx={h_idx} (期待 {H_IDX}), d_idx={d_idx} (期待 {D_IDX}), blk_sz={blk_sz} (期待 {BLK_SZ})"
            ));
        }
        let (n_full, n_embd, h_idx, d_idx, blk_sz) = (n_full as usize, n_embd as usize, h_idx as usize, d_idx as usize, blk_sz as usize);
        let vls_end = 32 + n_full * 4;
        if bytes.len() < vls_end {
            return Err("QSAW の full_vls が途中で切れている".into());
        }
        let mut full_vls = Vec::with_capacity(n_full);
        for i in 0..n_full {
            let vl = read_i32(&bytes[32 + i * 4..36 + i * 4]);
            if vl < 0 || (vl as usize) >= N_SLOT {
                return Err(format!("QSAW の仮想層番号 vl={vl} が範囲外 (0..{N_SLOT})"));
            }
            full_vls.push(vl as usize);
        }

        let wq_n = h_idx * d_idx * n_embd;
        let wk_n = d_idx * n_embd;
        let layer_bytes = wq_n * 2 + wk_n * 2 + d_idx * 4 + d_idx * 4 + h_idx * 4;
        let expected = vls_end + n_full * layer_bytes;
        if bytes.len() != expected {
            return Err(format!("QSAW のファイルサイズが一致しない: {} バイト (期待 {expected} バイト)", bytes.len()));
        }

        let mut at = vls_end;
        let take_u16 = |at: &mut usize, n: usize| -> Vec<u16> {
            let s = &bytes[*at..*at + n * 2];
            *at += n * 2;
            s.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect()
        };
        let take_f32 = |at: &mut usize, n: usize| -> Vec<f32> {
            let s = &bytes[*at..*at + n * 4];
            *at += n * 4;
            s.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
        };

        let mut layers = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            let wq = take_u16(&mut at, wq_n);
            let wk = take_u16(&mut at, wk_n);
            let q_norm_w = take_f32(&mut at, d_idx);
            let k_norm_w = take_f32(&mut at, d_idx);
            let w_head = take_f32(&mut at, h_idx);
            layers.push(QsaLayer { wq, wk, q_norm_w, k_norm_w, w_head });
        }

        Ok(Self { n_full, n_embd, h_idx, d_idx, blk_sz, rope_theta, full_vls, layers, cfg })
    }

    /// ファイル (またはファイルを含むディレクトリ) から `QSAW` v1 を開く
    pub fn open(path: &Path, cfg: QsaConfig) -> Result<Self, String> {
        let resolved = resolve_path(path)?;
        let bytes = fs::read(&resolved).map_err(|e| format!("{} を読めない: {e}", resolved.display()))?;
        let qsa = Self::from_bytes(&bytes, cfg)?;
        eprintln!(
            "QSA Indexer を読み込んだ: {} ({} 層, budget={}, local={}, sink={}, rope_theta={})",
            resolved.display(),
            qsa.n_full,
            qsa.cfg.budget_tokens,
            qsa.cfg.local_tokens,
            qsa.cfg.sink_tokens,
            qsa.rope_theta
        );
        Ok(qsa)
    }

    /// octoling の内部スロット番号 (`0..N_SLOT`) から QSA 層インデックス (`0..n_full`) を引く
    pub fn full_idx(&self, slot: usize) -> Option<usize> {
        let vl = slot_to_vl(slot);
        self.full_vls.iter().position(|&v| v == vl)
    }

    /// `KvStore` 署名用のフィンガープリント
    pub fn fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        for v in [self.n_full as u64, self.n_embd as u64, self.h_idx as u64, self.d_idx as u64, self.blk_sz as u64, self.rope_theta.to_bits() as u64] {
            mix(&mut h, &v.to_le_bytes());
        }
        for &vl in &self.full_vls {
            mix(&mut h, &(vl as u64).to_le_bytes());
        }
        if let Some(l0) = self.layers.first() {
            for &w in l0.wq.iter().take(256) {
                mix(&mut h, &w.to_le_bytes());
            }
            for &w in l0.wk.iter().take(256) {
                mix(&mut h, &w.to_le_bytes());
            }
            for &w in &l0.w_head {
                mix(&mut h, &w.to_le_bytes());
            }
        }
        h
    }

    /// (CPU 参照) 1 トークンぶんの `xk` を `k_tail` に追加し、4 トークン揃ったら圧縮ブロックキーを `k_comp` に書く
    pub fn update_k_cpu(&self, fidx: usize, st: &mut QsaCpuLayerState, pos: usize, xk: &[f32]) {
        assert_eq!(xk.len(), self.n_embd);
        if st.k_tail.len() != self.blk_sz {
            st.k_tail = vec![vec![0.0; self.n_embd]; self.blk_sz];
        }
        let sub = pos % self.blk_sz;
        st.k_tail[sub].copy_from_slice(xk);
        if sub + 1 != self.blk_sz {
            return;
        }
        let mut mean = vec![0.0f32; self.n_embd];
        let inv = 1.0 / self.blk_sz as f32;
        for row in &st.k_tail {
            for (m, &x) in mean.iter_mut().zip(row) {
                *m += x * inv;
            }
        }
        let l = &self.layers[fidx];
        let mut k = vec![0.0f32; self.d_idx];
        for r in 0..self.d_idx {
            let wrow = &l.wk[r * self.n_embd..(r + 1) * self.n_embd];
            k[r] = mean.iter().zip(wrow).map(|(&x, &w)| x * f16_to_f32(w)).sum();
        }
        qsa_rmsnorm(&mut k, &l.k_norm_w);
        let blk = pos / self.blk_sz;
        apply_rope(&mut k, blk * self.blk_sz, self.rope_theta);
        let k16: Vec<u16> = k.into_iter().map(f32_to_f16).collect();
        if blk < st.k_comp.len() {
            st.k_comp[blk] = k16;
        } else {
            assert_eq!(blk, st.k_comp.len());
            st.k_comp.push(k16);
        }
    }

    /// (CPU 参照) 位置 `pos` のクエリ `xq` に対して各圧縮ブロックを採点し、予算分のブロック番号を返す。
    /// `n_full_blk <= k_blocks` のときは密注意を使うので `None` を返す。
    pub fn select_blocks_cpu(&self, fidx: usize, st: &QsaCpuLayerState, pos: usize, xq: &[f32]) -> Option<Vec<usize>> {
        let n_full_blk = (pos + 1) / self.blk_sz;
        let k_blk = self.cfg.k_blocks(self.blk_sz);
        if n_full_blk <= k_blk {
            return None;
        }
        assert!(st.k_comp.len() >= n_full_blk, "k_comp のブロック数不足: {} < {n_full_blk}", st.k_comp.len());
        let scores = self.score_blocks_cpu(fidx, &st.k_comp[..n_full_blk], pos, xq);
        let mut idx: Vec<usize> = (0..n_full_blk).collect();
        idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
        idx.truncate(k_blk);
        Some(idx)
    }

    /// (CPU 参照) `k_comp[0..n_full_blk]` に対するブロックスコアを計算する
    pub fn score_blocks_cpu(&self, fidx: usize, k_comp: &[Vec<u16>], pos: usize, xq: &[f32]) -> Vec<f32> {
        let l = &self.layers[fidx];
        let n_full_blk = k_comp.len();
        let sink_blk = self.cfg.sink_blocks(self.blk_sz);
        let local_blk = self.cfg.local_blocks(self.blk_sz);

        let mut q = vec![0.0f32; self.h_idx * self.d_idx];
        for r in 0..self.h_idx * self.d_idx {
            let wrow = &l.wq[r * self.n_embd..(r + 1) * self.n_embd];
            q[r] = xq.iter().zip(wrow).map(|(&x, &w)| x * f16_to_f32(w)).sum();
        }
        for h in 0..self.h_idx {
            let qh = &mut q[h * self.d_idx..(h + 1) * self.d_idx];
            qsa_rmsnorm(qh, &l.q_norm_w);
            apply_rope(qh, pos, self.rope_theta);
        }

        let inv_sqrt_d = 1.0 / (self.d_idx as f32).sqrt();
        let mut scores = vec![0.0f32; n_full_blk];
        for b in 0..n_full_blk {
            if b < sink_blk || b >= n_full_blk.saturating_sub(local_blk) {
                scores[b] = 1e30;
                continue;
            }
            let kb = &k_comp[b];
            let mut sc = 0.0f32;
            for h in 0..self.h_idx {
                let qh = &q[h * self.d_idx..(h + 1) * self.d_idx];
                let dot: f32 = qh.iter().zip(kb).map(|(&qv, &kv)| qv * f16_to_f32(kv)).sum();
                sc += l.w_head[h] * dot.max(0.0);
            }
            scores[b] = sc * inv_sqrt_d;
        }
        scores
    }
}

fn qsa_rmsnorm(x: &mut [f32], w: &[f32]) {
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + EPS).sqrt();
    for (xi, &wi) in x.iter_mut().zip(w) {
        *xi = *xi * inv * wi;
    }
}

fn apply_rope(x: &mut [f32], pos: usize, rope_theta: f32) {
    if rope_theta <= 0.0 {
        return;
    }
    let half = x.len() / 2;
    for i in 0..half {
        let inv_freq = rope_theta.powf(-(i as f32) / half as f32);
        let angle = pos as f32 * inv_freq;
        let (s, c) = angle.sin_cos();
        let v0 = x[i];
        let v1 = x[i + half];
        x[i] = v0 * c - v1 * s;
        x[i + half] = v1 * c + v0 * s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_qsaw(vls: &[i32], rope_theta: f32) -> Vec<u8> {
        let n_full = vls.len();
        let mut out = Vec::new();
        for v in [MAGIC, VERSION, n_full as u32, D as u32, H_IDX as u32, D_IDX as u32, BLK_SZ as u32, rope_theta.to_bits()] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &vl in vls {
            out.extend_from_slice(&vl.to_le_bytes());
        }
        let mut seed = 12345u64;
        let mut next_f = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 33) as i32 % 2001) - 1000) as f32 * 0.001
        };
        for _ in 0..n_full {
            for _ in 0..(H_IDX * D_IDX * D) {
                out.extend_from_slice(&f32_to_f16(next_f()).to_le_bytes());
            }
            for _ in 0..(D_IDX * D) {
                out.extend_from_slice(&f32_to_f16(next_f()).to_le_bytes());
            }
            for _ in 0..D_IDX {
                out.extend_from_slice(&(1.0f32 + 0.1 * next_f()).to_le_bytes());
            }
            for _ in 0..D_IDX {
                out.extend_from_slice(&(1.0f32 + 0.1 * next_f()).to_le_bytes());
            }
            for h in 0..H_IDX {
                out.extend_from_slice(&(0.5f32 + 0.25 * h as f32).to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn slot_to_vl_matches_execution_order() {
        // Inkling-2-Mini の 8 個の全注意仮想層
        let expected = [(5, 5), (11, 11), (17, 17), (29, 23), (35, 29), (41, 35), (47, 41), (23, 47)];
        for (slot, vl) in expected {
            assert_eq!(slot_to_vl(slot), vl, "slot={slot}");
        }
        // 全 48 スロットが 0..48 への全単射になっている
        let mut seen = [false; N_SLOT];
        for s in 0..N_SLOT {
            let vl = slot_to_vl(s);
            assert!(!seen[vl], "重複 vl={vl} (slot={s})");
            seen[vl] = true;
        }
        assert!(seen.iter().all(|&x| x));
    }

    #[test]
    fn parses_qsaw_v1_and_maps_slots() {
        let vls = [5, 11, 17, 23, 29, 35, 41, 47];
        let raw = build_synthetic_qsaw(&vls, 0.0);
        // 実ファイル inkling2-qsa-indexer-v3.bin と完全に一致するバイト数
        assert_eq!(raw.len(), 23_601_344);
        let qsa = QsaIndexer::from_bytes(&raw, QsaConfig::default()).unwrap();
        assert_eq!(qsa.n_full, 8);
        assert_eq!(qsa.full_idx(5), Some(0));
        assert_eq!(qsa.full_idx(11), Some(1));
        assert_eq!(qsa.full_idx(17), Some(2));
        assert_eq!(qsa.full_idx(29), Some(3));
        assert_eq!(qsa.full_idx(35), Some(4));
        assert_eq!(qsa.full_idx(41), Some(5));
        assert_eq!(qsa.full_idx(47), Some(6));
        assert_eq!(qsa.full_idx(23), Some(7));
        assert_eq!(qsa.full_idx(0), None);
        assert_eq!(qsa.full_idx(18), None);
    }

    #[test]
    fn rejects_invalid_qsaw() {
        let mut raw = build_synthetic_qsaw(&[5], 0.0);
        raw[0] ^= 0xff;
        assert!(QsaIndexer::from_bytes(&raw, QsaConfig::default()).is_err());
        let raw2 = build_synthetic_qsaw(&[5], 0.0);
        assert!(QsaIndexer::from_bytes(&raw2[..raw2.len() - 4], QsaConfig::default()).is_err());
    }

    #[test]
    fn f16_roundtrip_exact() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, 0.25, 3.5, -12.75, 65504.0, 2f32.powi(-14), 2f32.powi(-24)] {
            let h = f32_to_f16(v);
            assert_eq!(f16_to_f32(h).to_bits(), v.to_bits(), "v={v}");
        }
    }

    #[test]
    fn cpu_indexer_selects_sink_local_and_top_remote() {
        let raw = build_synthetic_qsaw(&[5], 0.0);
        let cfg = QsaConfig { budget_tokens: 80, local_tokens: 16, sink_tokens: 8 }; // K=20, local=4, sink=2
        let qsa = QsaIndexer::from_bytes(&raw, cfg).unwrap();
        let mut st = QsaCpuLayerState::default();
        // 30 ブロック (= 120 トークン) + 末尾 2 トークン
        for pos in 0..122 {
            let xk: Vec<f32> = (0..D).map(|i| (((pos * 31 + i * 7) % 100) as f32 - 50.0) * 0.02).collect();
            qsa.update_k_cpu(0, &mut st, pos, &xk);
        }
        assert_eq!(st.k_comp.len(), 30);
        let xq: Vec<f32> = (0..D).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
        let sel = qsa.select_blocks_cpu(0, &st, 121, &xq).unwrap();
        assert_eq!(sel.len(), 20);
        // sink (0, 1) と local (26, 27, 28, 29) は必ず含まれる
        for must in [0, 1, 26, 27, 28, 29] {
            assert!(sel.contains(&must), "must contain block {must}, got {sel:?}");
        }
        // 重複なし
        let mut uniq = sel.clone();
        uniq.sort();
        uniq.dedup();
        assert_eq!(uniq.len(), 20);
    }
}

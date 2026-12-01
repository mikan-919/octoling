//! GGUF v3 の重みを CPU で f32 / BF16 に展開して読む。Inkling-2-Mini の GSQ-RCO ビルド用。
//!
//! ggml の量子化ブロックは ne0 (最初の次元) に沿って並ぶ。したがってテンソル全体を
//! ブロック順に展開したバイト列は [ne3][ne2][ne1][ne0] の行優先行列になる。
//! 2D の重みは [in, out] で保存されているので、展開結果はちょうどモデルが要求する
//! [out, in] の行優先行列になる (別途 transpose は不要)。expert の 3D 重みも
//! [in, out, expert] で保存され、展開結果は [expert, out, in] になる。
//!
//! dequant カーネルと格子表は llama.cpp の ggml/src/ggml-quants.c, ggml-common.h
//! (commit 918fe468dbaae80bcdaf975c1b368023f2578ead) の参照実装を移植したもの。

use crate::model::{D, Experts, FF, N_EXP};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::Path;

const QK_K: usize = 256;
const K_SCALE_SIZE: usize = 12;
const IQ1S_DELTA: f32 = 0.125;

#[derive(Clone)]
struct Info {
    ne: [usize; 4],
    n_dims: usize,
    ty: u32,
    off: usize,
    bytes: usize,
}

/// GGUF v3 ファイル。mmap をリークさせて返すバイト列は 'static にする (strata.rs と同じ方針)。
pub struct Gguf {
    data: &'static [u8],
    infos: HashMap<String, Info>,
    strings: HashMap<String, String>,
    arrays: HashMap<String, Vec<String>>,
    experts: std::sync::OnceLock<Vec<&'static GgufExperts>>,
}

impl Gguf {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: 重みファイルは読み取り専用で、実行中に書き換えられない前提
        let map: &'static Mmap = Box::leak(Box::new(unsafe { Mmap::map(&file)? }));
        Self::from_bytes(map, &path.display().to_string())
    }

    fn from_bytes(map: &'static [u8], what: &str) -> io::Result<Self> {
        let mut rd = Reader { b: map, at: 0, what: what.to_owned() };
        if rd.take(4)? != b"GGUF" {
            return rd.fail("GGUF の magic ではない");
        }
        if rd.u32()? != 3 {
            return rd.fail("GGUF v3 しか対応していない");
        }
        let n_tensors = usize::try_from(rd.i64()?).map_err(|_| io::Error::other(format!("{what}: n_tensors が大きすぎる")))?;
        let n_kv = usize::try_from(rd.i64()?).map_err(|_| io::Error::other(format!("{what}: n_kv が大きすぎる")))?;

        let mut alignment = 32usize;
        let mut strings = HashMap::new();
        let mut arrays = HashMap::new();
        for _ in 0..n_kv {
            let key = rd.string()?;
            let ty = rd.u32()?;
            match ty {
                8 => {
                    let v = rd.string()?;
                    strings.insert(key, v);
                }
                9 => {
                    let elem = rd.u32()?;
                    let n = usize::try_from(rd.u64()?).map_err(|_| io::Error::other(format!("{what}: 配列が大きすぎる")))?;
                    if elem == 8 {
                        let mut v = Vec::with_capacity(n.min(1 << 20));
                        for _ in 0..n {
                            v.push(rd.string()?);
                        }
                        arrays.insert(key, v);
                    } else {
                        let sz = fixed_size(elem).ok_or_else(|| io::Error::other(format!("{what}: 配列の要素型 {elem} は未対応")))?;
                        let total = n.checked_mul(sz).ok_or_else(|| io::Error::other(format!("{what}: 配列が大きすぎる")))?;
                        rd.skip(total)?;
                    }
                }
                4 => {
                    let v = rd.u32()?;
                    if key == "general.alignment" {
                        alignment = v.max(1) as usize;
                    }
                }
                _ => {
                    let sz = fixed_size(ty).ok_or_else(|| io::Error::other(format!("{what}: KV の型 {ty} は未対応")))?;
                    rd.skip(sz)?;
                }
            }
        }

        let mut infos = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = rd.string()?;
            let n_dims = rd.u32()? as usize;
            if n_dims == 0 || n_dims > 4 {
                return rd.fail("テンソルの次元数が 1..4 の範囲外");
            }
            let mut ne = [1usize; 4];
            for d in &mut ne[..n_dims] {
                let x = rd.i64()?;
                if x <= 0 {
                    return rd.fail("テンソルの次元が正ではない");
                }
                *d = x as usize;
            }
            let ty = rd.u32()?;
            let (blk, block_bytes) = layout(ty).ok_or_else(|| io::Error::other(format!("{what}: {name} の形式 {ty} は未対応")))?;
            if ne[0] % blk != 0 {
                return rd.fail("ne0 が量子化ブロックの倍数ではない");
            }
            let row = (ne[0] / blk).checked_mul(block_bytes).ok_or_else(|| io::Error::other(format!("{what}: 行の大きさが溢れた")))?;
            let rows = ne[1].checked_mul(ne[2]).and_then(|x| x.checked_mul(ne[3])).ok_or_else(|| io::Error::other(format!("{what}: テンソルが大きすぎる")))?;
            let bytes = row.checked_mul(rows).ok_or_else(|| io::Error::other(format!("{what}: テンソルが大きすぎる")))?;
            let off = rd.u64()? as usize;
            infos.insert(name, Info { ne, n_dims, ty, off, bytes });
        }

        let at = rd.at.checked_add(alignment - 1).ok_or_else(|| io::Error::other(format!("{what}: ヘッダが大きすぎる")))?;
        let data_at = at / alignment * alignment;
        if data_at > map.len() {
            return rd.fail("テンソルデータ領域がファイルの外を指している");
        }
        let data = &map[data_at..];
        for (name, t) in &infos {
            let end = t.off.checked_add(t.bytes).ok_or_else(|| io::Error::other(format!("{what}: {name} の範囲が溢れた")))?;
            if end > data.len() {
                return Err(io::Error::other(format!("{what}: {name} がファイルの外を指している")));
            }
        }
        Ok(Self { data, infos, strings, arrays, experts: std::sync::OnceLock::new() })
    }

    /// 文字列のメタデータ (chat template など)。無いキーや文字列でない値は None。
    pub fn metadata(&self, key: &str) -> Option<&str> {
        self.strings.get(key).map(String::as_str)
    }

    /// 文字列の配列のメタデータ (tokenizer.ggml.tokens など)。
    pub fn metadata_array(&self, key: &str) -> Option<&[String]> {
        self.arrays.get(key).map(Vec::as_slice)
    }

    /// 名前のテンソルを want (F32 か BF16) のバイト列で返す。
    /// shape の要素数はテンソルの要素数と一致しなければならない。
    pub fn tensor(&self, name: &str, want: &str, shape: &[usize]) -> &'static [u8] {
        let t = self.infos.get(name).unwrap_or_else(|| panic!("{name} というテンソルがない"));
        let n: usize = shape.iter().product();
        let total: usize = t.ne.iter().product();
        assert_eq!(n, total, "{name}: 要求した shape {shape:?} と GGUF の shape {:?} が違う", &t.ne[..t.n_dims]);
        assert!(matches!(want, "F32" | "BF16"), "{name}: 未対応の出力形式 {want}");
        let raw = &self.data[t.off..t.off + t.bytes];
        let aligned = |a: usize| (raw.as_ptr() as usize).is_multiple_of(a);
        match (t.ty, want) {
            (0, "F32") if aligned(4) => return raw,
            (30, "BF16") if aligned(2) => return raw,
            _ => {}
        }
        self.expand(t, raw, want, n, name)
    }

    fn expand(&self, t: &Info, raw: &'static [u8], want: &str, n: usize, name: &str) -> &'static [u8] {
        let ne0 = t.ne[0];
        let rows = n / ne0;
        let row_bytes = t.bytes / rows;
        // 1 チャンクは高々 64Ki 要素程度にして、スレッドごとの作業を均等にする
        let per = (65_536 / ne0).max(1);
        let chunk = ne0 * per;
        match want {
            "F32" => {
                let mut v = vec![0f32; n];
                crate::pool::chunks_mut(&mut v, chunk, |c, o| {
                    let first = c * per;
                    for (i, row) in o.chunks_mut(ne0).enumerate() {
                        decode_row(t.ty, &raw[(first + i) * row_bytes..][..row_bytes], row, name);
                    }
                });
                leak_bytes(v)
            }
            _ => {
                let mut v = vec![0u16; n];
                crate::pool::chunks_mut(&mut v, chunk, |c, o| {
                    let first = c * per;
                    let mut f = vec![0f32; ne0];
                    for (i, row) in o.chunks_mut(ne0).enumerate() {
                        decode_row(t.ty, &raw[(first + i) * row_bytes..][..row_bytes], &mut f, name);
                        row.iter_mut().zip(&f).for_each(|(o, &x)| *o = to_bf16(x));
                    }
                });
                leak_bytes(v)
            }
        }
    }

    /// 1 層の量子化済み expert 128 個。使う行だけ dequant するので、丸ごと BF16 には展開しない。
    /// w13 は [N_EXP, 2*FF, D]、w2 は [N_EXP, D, FF] として読む。
    pub(crate) fn experts(&self, il: usize) -> Experts {
        let e = self.expert_data(il);
        Experts { mx: false, gg: Some(e), w13: &[], s13: &[], a13: &[], w2: &[], s2: &[], a2: &[], sk: None, tq: None }
    }

    fn expert_data(&self, il: usize) -> &'static GgufExperts {
        self.experts.get_or_init(|| (0..crate::model::N_LAYER).map(|i| &*Box::leak(Box::new(GgufExperts::new(self, i)))).collect())[il]
    }

    pub(crate) fn raw(&self, name: &str, shape: &[usize]) -> (&'static [u8], u32) {
        let t = self.infos.get(name).unwrap_or_else(|| panic!("{name} というテンソルがない"));
        let n: usize = shape.iter().product();
        assert_eq!(n, t.ne.iter().copied().product::<usize>(), "{name}: shape が違う");
        (&self.data[t.off..t.off + t.bytes], t.ty)
    }

    /// 2D テンソルを SQ 形式の Q8_ROW ([rows] の f32 スケール; [rows][cols] の int8) に量子化し直す。
    /// GPU の注意の行列を BF16 に広げずに int8 で読むため (読む量が半分になる)
    pub(crate) fn q8_row(&self, name: &str) -> &'static [u8] {
        let t = self.infos.get(name).unwrap_or_else(|| panic!("{name} というテンソルがない"));
        let cols = t.ne[0];
        let rows = t.ne[1] * t.ne[2] * t.ne[3];
        let rb = t.bytes / rows;
        let raw = &self.data[t.off..t.off + t.bytes];
        let per = (65_536 / cols).max(1);
        let mut sc = vec![0f32; rows];
        crate::pool::chunks_mut(&mut sc, per, |c, o| {
            let mut f = vec![0f32; cols];
            for (i, s) in o.iter_mut().enumerate() {
                decode_row(t.ty, &raw[(c * per + i) * rb..][..rb], &mut f, name);
                *s = f.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
            }
        });
        let mut q = vec![0u8; rows * cols];
        crate::pool::chunks_mut(&mut q, per * cols, |c, o| {
            let mut f = vec![0f32; cols];
            for (i, row) in o.chunks_mut(cols).enumerate() {
                let r = c * per + i;
                decode_row(t.ty, &raw[r * rb..][..rb], &mut f, name);
                let s = sc[r];
                row.iter_mut().zip(&f).for_each(|(o, &x)| *o = if s > 0.0 { (x / s).round() as i8 as u8 } else { 0 });
            }
        });
        let mut v: Vec<u8> = sc.iter().flat_map(|s| s.to_le_bytes()).collect();
        v.extend(q);
        leak_bytes(v)
    }
}

/// GGUF の量子化済み expert 1 層分。3D テンソル [in, out, expert] のブロック列をそのまま持つ。
pub(crate) struct GgufExperts {
    w13: &'static [u8],
    w13_ty: u32,
    w13_row: usize,
    w2: &'static [u8],
    w2_ty: u32,
    w2_row: usize,
}

impl GgufExperts {
    fn new(g: &Gguf, il: usize) -> Self {
        let p = format!("blk.{il}.");
        let (w13, w13_ty) = g.raw(&format!("{p}ffn_gate_up_exps.weight"), &[D, 2 * FF, N_EXP]);
        let (w2, w2_ty) = g.raw(&format!("{p}ffn_down_exps.weight"), &[FF, D, N_EXP]);
        let row = |ty: u32, n: usize| {
            let (blk, bytes) = layout(ty).unwrap();
            assert_eq!(n % blk, 0);
            n / blk * bytes
        };
        Self { w13, w13_ty, w13_row: row(w13_ty, D), w2, w2_ty, w2_row: row(w2_ty, FF) }
    }

    /// gate/up の行 r を f32 に展開する
    pub(crate) fn dequant13(&self, ex: usize, r: usize, out: &mut [f32]) {
        let at = (ex * 2 * FF + r) * self.w13_row;
        decode_row(self.w13_ty, &self.w13[at..][..self.w13_row], out, "ffn_gate_up_exps.weight");
    }

    /// down の行 r を f32 に展開する
    pub(crate) fn dequant2(&self, ex: usize, r: usize, out: &mut [f32]) {
        let at = (ex * D + r) * self.w2_row;
        decode_row(self.w2_ty, &self.w2[at..][..self.w2_row], out, "ffn_down_exps.weight");
    }

    /// gate/up の行 r と x の内積
    pub(crate) fn up(&self, ex: usize, r: usize, x: &[f32]) -> f32 {
        let mut w = vec![0.0; D];
        self.dequant13(ex, r, &mut w);
        w.iter().zip(x).map(|(w, x)| w * x).sum()
    }

    /// down の行 r と act の内積
    pub(crate) fn down(&self, ex: usize, r: usize, act: &[f32]) -> f32 {
        let mut w = vec![0.0; FF];
        self.dequant2(ex, r, &mut w);
        w.iter().zip(act).map(|(w, x)| w * x).sum()
    }

    /// GPU に送る gate/up の生データ、(量子化形式, 1 行のバイト数)
    pub(crate) fn raw13(&self) -> (&'static [u8], u32, usize) {
        (self.w13, self.w13_ty, self.w13_row)
    }

    /// GPU に送る down の生データ、(量子化形式, 1 行のバイト数)
    pub(crate) fn raw2(&self) -> (&'static [u8], u32, usize) {
        (self.w2, self.w2_ty, self.w2_row)
    }
}

/// GPU の dequant カーネルが扱える量子化形式
pub(crate) fn gpu_supported(ty: u32) -> bool {
    matches!(ty, 19 | 29 | 16 | 17 | 22 | 18 | 21 | 42 | 20)
}

/// CUDA の dequant カーネルが読む格子表。gpu.cu の GG_* オフセットと同じ順で並べる。
/// IQ2* (値 {8,25,43}) と IQ1_S (値 {-1,0,1}) は __byte_perm 用に 4 ビット選択子へ圧縮する。
/// 合計 19,088 バイトで、すべて 16 バイト境界から始まる。
pub(crate) fn gpu_tables() -> Vec<u8> {
    let pack_iq2 = |grid: &[u64]| -> Vec<u32> {
        grid.iter()
            .map(|&g| {
                g.to_le_bytes()
                    .into_iter()
                    .enumerate()
                    .map(|(j, b)| {
                        let s = match b {
                            8 => 0u32,
                            25 => 1,
                            43 => 2,
                            _ => unreachable!("unexpected IQ2 grid value {b}"),
                        };
                        s << (4 * j)
                    })
                    .sum::<u32>()
            })
            .collect()
    };
    let ksigns_p: Vec<u32> = KSIGNS_IQ2XS.iter().map(|&s| (0..8).filter(|&j| (s >> j) & 1 != 0).map(|j| 4u32 << (4 * j)).sum::<u32>()).collect();
    let iq1_p: Vec<u32> = IQ1S_GRID
        .iter()
        .map(|&g| {
            g.to_le_bytes()
                .into_iter()
                .enumerate()
                .map(|(j, b)| {
                    let s = match b as i8 {
                        -1 => 0u32,
                        0 => 1,
                        1 => 2,
                        v => unreachable!("unexpected IQ1S grid value {v}"),
                    };
                    s << (4 * j)
                })
                .sum::<u32>()
        })
        .collect();
    let mut v = Vec::with_capacity(19_200);
    v.extend_from_slice(as_bytes(&pack_iq2(&IQ2XXS_GRID))); // 0..1024
    v.extend_from_slice(as_bytes(&ksigns_p)); // 1024..1536
    v.extend_from_slice(as_bytes(&pack_iq2(&IQ2XS_GRID))); // 1536..3584
    v.extend_from_slice(as_bytes(&pack_iq2(&IQ2S_GRID))); // 3584..7680
    v.extend_from_slice(as_bytes(&iq1_p)); // 7680..15872
    v.extend_from_slice(as_bytes(&KSIGNS_IQ2XS)); // 15872..16000
    v.extend_from_slice(as_bytes(&IQ3XXS_GRID)); // 16000..17024
    v.extend_from_slice(as_bytes(&IQ3S_GRID)); // 17024..19072
    v.extend_from_slice(as_bytes(&KVALUES_IQ4NL)); // 19072..19088
    assert_eq!(v.len(), 19_088);
    v
}

/// IQ4_NL (20) を expert ごとの planar 配置 `[qs[rows][nb*16] | d[rows][nb]]` に並べ替える。
pub(crate) fn repack_planar(raw: &[u8], ty: u32, rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(ty, 20);
    let nb = cols / 32;
    let row_bytes = nb * 18;
    let exp_bytes = rows * row_bytes;
    assert_eq!(raw.len() % exp_bytes, 0);
    let mut dst = vec![0u8; raw.len()];
    crate::pool::chunks_mut(&mut dst, exp_bytes, |ei, out| {
        let src = &raw[ei * exp_bytes..(ei + 1) * exp_bytes];
        let (qs_plane, d_plane) = out.split_at_mut(rows * nb * 16);
        for r in 0..rows {
            for b in 0..nb {
                let blk = &src[r * row_bytes + b * 18..][..18];
                d_plane[(r * nb + b) * 2..][..2].copy_from_slice(&blk[0..2]);
                let dst_q = &mut qs_plane[(r * nb + b) * 16..][..16];
                for m in 0..8 {
                    dst_q[m] = (blk[2 + 2 * m] & 0xf) | ((blk[2 + 2 * m + 1] & 0xf) << 4);
                    dst_q[8 + m] = (blk[2 + 2 * m] >> 4) | (blk[2 + 2 * m + 1] & 0xf0);
                }
            }
        }
    });
    dst
}

/// 任意の型の配列をバイト列として読む
fn as_bytes<T>(v: &[T]) -> &[u8] {
    // SAFETY: 数値の配列をバイト列として読むだけ
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
    what: String,
}

impl<'a> Reader<'a> {
    fn fail<T>(&self, msg: &str) -> io::Result<T> {
        Err(io::Error::other(format!("{}: {msg}", self.what)))
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self.at.checked_add(n).ok_or_else(|| io::Error::other(format!("{}: 範囲が溢れた", self.what)))?;
        let s = self.b.get(self.at..end).ok_or_else(|| io::Error::other(format!("{}: ヘッダが途中で終わっている", self.what)))?;
        self.at = end;
        Ok(s)
    }

    fn skip(&mut self, n: usize) -> io::Result<()> {
        self.take(n).map(|_| ())
    }

    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn i64(&mut self) -> io::Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> io::Result<String> {
        let n = usize::try_from(self.u64()?).map_err(|_| io::Error::other(format!("{}: 文字列が大きすぎる", self.what)))?;
        let b = self.take(n)?;
        std::str::from_utf8(b).map(str::to_owned).map_err(|e| io::Error::other(format!("{}: UTF-8 ではない文字列: {e}", self.what)))
    }
}

fn fixed_size(ty: u32) -> Option<usize> {
    match ty {
        0 | 4 | 5 | 6 => Some(4),
        1 | 7 => Some(1),
        2 | 3 => Some(2),
        10..=12 => Some(8),
        _ => None,
    }
}

/// (ブロックの要素数, ブロックのバイト数)
fn layout(ty: u32) -> Option<(usize, usize)> {
    match ty {
        0 => Some((1, 4)),       // F32
        30 => Some((1, 2)),      // BF16
        8 => Some((32, 34)),     // Q8_0
        42 => Some((64, 18)),    // Q2_0
        12 => Some((QK_K, 144)), // Q4_K
        13 => Some((QK_K, 176)), // Q5_K
        14 => Some((QK_K, 210)), // Q6_K
        16 => Some((QK_K, 66)),  // IQ2_XXS
        17 => Some((QK_K, 74)),  // IQ2_XS
        18 => Some((QK_K, 98)),  // IQ3_XXS
        19 => Some((QK_K, 50)),  // IQ1_S
        20 => Some((32, 18)),    // IQ4_NL
        21 => Some((QK_K, 110)), // IQ3_S
        22 => Some((QK_K, 82)),  // IQ2_S
        23 => Some((QK_K, 136)), // IQ4_XS
        29 => Some((QK_K, 56)),  // IQ1_M
        _ => None,
    }
}

fn leak_bytes<T: 'static>(v: Vec<T>) -> &'static [u8] {
    let s: &'static [T] = Box::leak(v.into_boxed_slice());
    // SAFETY: u16/f32 の配列をバイト列として読むだけ
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), std::mem::size_of_val(s)) }
}

fn f16(h: u16) -> f32 {
    let (s, e, m) = ((h as u32 & 0x8000) << 16, (h as u32 >> 10) & 31, h as u32 & 0x3ff);
    let mag = match e {
        0 => m as f32 * f32::powi(2.0, -24),
        31 => f32::from_bits(0x7f80_0000 | (m << 13)),
        _ => f32::from_bits(((e + 112) << 23) | (m << 13)),
    };
    f32::from_bits(mag.to_bits() | s)
}

fn to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    (u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1) >> 16) as u16
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 { (q[j] & 63, q[j + 4] & 63) } else { ((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)) }
}

/// 格子表 (u32 詰め) の index 番目のバイト。
fn grid_u32(table: &[u32], idx: usize, j: usize) -> u8 {
    table[idx].to_le_bytes()[j]
}

/// 1 行 (ne0 要素) のブロックを f32 に展開する。
pub(crate) fn decode_row(ty: u32, raw: &[u8], out: &mut [f32], name: &str) {
    match ty {
        0 => out.iter_mut().zip(raw.as_chunks::<4>().0).for_each(|(o, b)| *o = f32::from_le_bytes(*b)),
        30 => out.iter_mut().zip(raw.as_chunks::<2>().0).for_each(|(o, b)| *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)),
        8 => q8_0(raw, out),
        42 => q2_0(raw, out),
        12 => q4_k(raw, out),
        13 => q5_k(raw, out),
        14 => q6_k(raw, out),
        16 => iq2_xxs(raw, out),
        17 => iq2_xs(raw, out),
        18 => iq3_xxs(raw, out),
        19 => iq1_s(raw, out),
        20 => iq4_nl(raw, out),
        21 => iq3_s(raw, out),
        22 => iq2_s(raw, out),
        23 => iq4_xs(raw, out),
        29 => iq1_m(raw, out),
        _ => panic!("{name}: テンソルの形式 {ty} は展開できない"),
    }
}

fn q8_0(b: &[u8], y: &mut [f32]) {
    for (i, y) in y.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let d = f16(u16::from_le_bytes([b[i * 34], b[i * 34 + 1]]));
        for (j, y) in y.iter_mut().enumerate() {
            *y = b[i * 34 + 2 + j] as i8 as f32 * d;
        }
    }
}

fn q2_0(b: &[u8], y: &mut [f32]) {
    for (i, y) in y.as_chunks_mut::<64>().0.iter_mut().enumerate() {
        let d = f16(u16::from_le_bytes([b[i * 18], b[i * 18 + 1]]));
        for (j, y) in y.iter_mut().enumerate() {
            let q = (b[i * 18 + 2 + j / 4] >> (2 * (j % 4))) & 3;
            *y = (q as i32 - 1) as f32 * d;
        }
    }
}

fn q4_k(b: &[u8], y: &mut [f32]) {
    for (i, y) in y.as_chunks_mut::<QK_K>().0.iter_mut().enumerate() {
        let b = &b[i * 144..][..144];
        let d = f16(u16::from_le_bytes([b[0], b[1]]));
        let min = f16(u16::from_le_bytes([b[2], b[3]]));
        let sc = &b[4..4 + K_SCALE_SIZE];
        let q = &b[16..];
        for j in 0..QK_K / 64 {
            let (s0, m0) = get_scale_min_k4(2 * j, sc);
            let (s1, m1) = get_scale_min_k4(2 * j + 1, sc);
            let (d0, d1) = (d * s0 as f32, d * s1 as f32);
            let (m0, m1) = (min * m0 as f32, min * m1 as f32);
            for l in 0..32 {
                y[j * 64 + l] = d0 * (q[j * 32 + l] & 0xf) as f32 - m0;
                y[j * 64 + 32 + l] = d1 * (q[j * 32 + l] >> 4) as f32 - m1;
            }
        }
    }
}

fn q5_k(b: &[u8], y: &mut [f32]) {
    for (i, y) in y.as_chunks_mut::<QK_K>().0.iter_mut().enumerate() {
        let b = &b[i * 176..][..176];
        let d = f16(u16::from_le_bytes([b[0], b[1]]));
        let min = f16(u16::from_le_bytes([b[2], b[3]]));
        let sc = &b[4..4 + K_SCALE_SIZE];
        let qh = &b[16..16 + QK_K / 8];
        let q = &b[48..];
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for j in 0..QK_K / 64 {
            let (s0, m0) = get_scale_min_k4(2 * j, sc);
            let (s1, m1) = get_scale_min_k4(2 * j + 1, sc);
            let (d0, d1) = (d * s0 as f32, d * s1 as f32);
            let (m0, m1) = (min * m0 as f32, min * m1 as f32);
            for l in 0..32 {
                // qh は進めない。u1/u2 のマスクだけで 4 つの 64 要素ブロックを表す
                let h = qh[l];
                y[j * 64 + l] = d0 * ((q[j * 32 + l] & 0xf) as f32 + if h & u1 != 0 { 16.0 } else { 0.0 }) - m0;
                y[j * 64 + 32 + l] = d1 * ((q[j * 32 + l] >> 4) as f32 + if h & u2 != 0 { 16.0 } else { 0.0 }) - m1;
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

fn q6_k(b: &[u8], y: &mut [f32]) {
    for (i, y) in y.as_chunks_mut::<QK_K>().0.iter_mut().enumerate() {
        let b = &b[i * 210..][..210];
        // block_q6_K は ql, qh, scales, d の順に並ぶ
        let ql = &b[..QK_K / 2];
        let qh = &b[QK_K / 2..QK_K / 2 + QK_K / 4];
        let sc = &b[3 * QK_K / 4..3 * QK_K / 4 + QK_K / 16];
        let d = f16(u16::from_le_bytes([b[208], b[209]]));
        for n in (0..QK_K).step_by(128) {
            for l in 0..32 {
                let is = l / 16;
                let h = qh[n / 4 + l];
                let q1 = ((ql[n / 2 + l] & 0xf) | ((h & 3) << 4)) as i8 as i32 - 32;
                let q2 = ((ql[n / 2 + 32 + l] & 0xf) | (((h >> 2) & 3) << 4)) as i8 as i32 - 32;
                let q3 = ((ql[n / 2 + l] >> 4) | (((h >> 4) & 3) << 4)) as i8 as i32 - 32;
                let q4 = ((ql[n / 2 + 32 + l] >> 4) | (((h >> 6) & 3) << 4)) as i8 as i32 - 32;
                y[n + l] = d * sc[n / 16 + is] as i8 as f32 * q1 as f32;
                y[n + 32 + l] = d * sc[n / 16 + is + 2] as i8 as f32 * q2 as f32;
                y[n + 64 + l] = d * sc[n / 16 + is + 4] as i8 as f32 * q3 as f32;
                y[n + 96 + l] = d * sc[n / 16 + is + 6] as i8 as f32 * q4 as f32;
            }
        }
    }
}

fn iq2_xxs(b: &[u8], y: &mut [f32]) {
    for (i, y) in y.as_chunks_mut::<QK_K>().0.iter_mut().enumerate() {
        let b = &b[i * 66..][..66];
        let d = f16(u16::from_le_bytes([b[0], b[1]]));
        for ib32 in 0..QK_K / 32 {
            let a0 = u32::from_le_bytes(b[2 + 8 * ib32..][..4].try_into().unwrap());
            let a1 = u32::from_le_bytes(b[6 + 8 * ib32..][..4].try_into().unwrap());
            let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
            let mut aux = [0u8; 8];
            aux[..4].copy_from_slice(&a0.to_le_bytes());
            aux[4..].copy_from_slice(&a1.to_le_bytes());
            for l in 0..4 {
                let g = IQ2XXS_GRID[aux[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    y[ib32 * 32 + l * 8 + j] = db * g[j] as f32 * if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                }
            }
        }
    }
}

fn iq2_xs(b: &[u8], y: &mut [f32]) {
    for (i, y) in y.as_chunks_mut::<QK_K>().0.iter_mut().enumerate() {
        let b = &b[i * 74..][..74];
        let d = f16(u16::from_le_bytes([b[0], b[1]]));
        let sc = &b[66..66 + QK_K / 32];
        for ib32 in 0..QK_K / 32 {
            let db = [d * (0.5 + (sc[ib32] & 0xf) as f32) * 0.25, d * (0.5 + (sc[ib32] >> 4) as f32) * 0.25];
            for l in 0..4 {
                let v = u16::from_le_bytes([b[2 + 2 * (4 * ib32 + l)], b[3 + 2 * (4 * ib32 + l)]]);
                let g = IQ2XS_GRID[(v & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(v >> 9) as usize];
                for j in 0..8 {
                    y[ib32 * 32 + l * 8 + j] = db[l / 2] * g[j] as f32 * if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                }
            }
        }
    }
}

fn iq2_s(b: &[u8], y: &mut [f32]) {
    for (i, y) in y.as_chunks_mut::<QK_K>().0.iter_mut().enumerate() {
        let b = &b[i * 82..][..82];
        let d = f16(u16::from_le_bytes([b[0], b[1]]));
        let qs = &b[2..2 + QK_K / 4];
        let qh = &b[66..66 + QK_K / 32];
        let sc = &b[74..74 + QK_K / 32];
        for ib32 in 0..QK_K / 32 {
            let db = [d * (0.5 + (sc[ib32] & 0xf) as f32) * 0.25, d * (0.5 + (sc[ib32] >> 4) as f32) * 0.25];
            for l in 0..4 {
                let idx = qs[4 * ib32 + l] as usize | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                let g = IQ2S_GRID[idx].to_le_bytes();
                let signs = qs[32 + 4 * ib32 + l];
                for j in 0..8 {
                    y[ib32 * 32 + l * 8 + j] = db[l / 2] * g[j] as f32 * if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                }
            }
        }
    }
}

fn iq3_xxs(b: &[u8], y: &mut [f32]) {
    for (i, y) in y.as_chunks_mut::<QK_K>().0.iter_mut().enumerate() {
        let b = &b[i * 98..][..98];
        let d = f16(u16::from_le_bytes([b[0], b[1]]));
        let qs = &b[2..];
        let ss = &b[2 + QK_K / 4..];
        for ib32 in 0..QK_K / 32 {
            let a = u32::from_le_bytes(ss[4 * ib32..][..4].try_into().unwrap());
            let db = d * (0.5 + (a >> 28) as f32) * 0.5;
            for l in 0..4 {
                let g1 = [
                    grid_u32(&IQ3XXS_GRID, qs[8 * ib32 + 2 * l] as usize, 0),
                    grid_u32(&IQ3XXS_GRID, qs[8 * ib32 + 2 * l] as usize, 1),
                    grid_u32(&IQ3XXS_GRID, qs[8 * ib32 + 2 * l] as usize, 2),
                    grid_u32(&IQ3XXS_GRID, qs[8 * ib32 + 2 * l] as usize, 3),
                ];
                let g2 = [
                    grid_u32(&IQ3XXS_GRID, qs[8 * ib32 + 2 * l + 1] as usize, 0),
                    grid_u32(&IQ3XXS_GRID, qs[8 * ib32 + 2 * l + 1] as usize, 1),
                    grid_u32(&IQ3XXS_GRID, qs[8 * ib32 + 2 * l + 1] as usize, 2),
                    grid_u32(&IQ3XXS_GRID, qs[8 * ib32 + 2 * l + 1] as usize, 3),
                ];
                let signs = KSIGNS_IQ2XS[((a >> (7 * l)) & 127) as usize];
                for j in 0..4 {
                    y[ib32 * 32 + l * 8 + j] = db * g1[j] as f32 * if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                    y[ib32 * 32 + l * 8 + 4 + j] = db * g2[j] as f32 * if signs & (1 << (j + 4)) != 0 { -1.0 } else { 1.0 };
                }
            }
        }
    }
}

fn iq3_s(b: &[u8], y: &mut [f32]) {
    for (i, y) in y.as_chunks_mut::<QK_K>().0.iter_mut().enumerate() {
        let b = &b[i * 110..][..110];
        let d = f16(u16::from_le_bytes([b[0], b[1]]));
        let qs = &b[2..];
        let qh = &b[66..66 + QK_K / 32];
        let signs = &b[74..];
        let sc = &b[106..106 + 4];
        for ib32 in (0..QK_K / 32).step_by(2) {
            let db = [d * (1.0 + 2.0 * (sc[ib32 / 2] & 0xf) as f32), d * (1.0 + 2.0 * (sc[ib32 / 2] >> 4) as f32)];
            for half in 0..2 {
                let h = qh[ib32 + half] as usize;
                for l in 0..4 {
                    let at = 8 * ib32 + 8 * half + 2 * l;
                    let i1 = qs[at] as usize | ((h << (8 - 2 * l)) & 256);
                    let i2 = qs[at + 1] as usize | ((h << (7 - 2 * l)) & 256);
                    let g1 = [grid_u32(&IQ3S_GRID, i1, 0), grid_u32(&IQ3S_GRID, i1, 1), grid_u32(&IQ3S_GRID, i1, 2), grid_u32(&IQ3S_GRID, i1, 3)];
                    let g2 = [grid_u32(&IQ3S_GRID, i2, 0), grid_u32(&IQ3S_GRID, i2, 1), grid_u32(&IQ3S_GRID, i2, 2), grid_u32(&IQ3S_GRID, i2, 3)];
                    let s = signs[4 * ib32 + 4 * half + l];
                    let base = ib32 * 32 + half * 32 + l * 8;
                    for j in 0..4 {
                        y[base + j] = db[half] * g1[j] as f32 * if s & (1 << j) != 0 { -1.0 } else { 1.0 };
                        y[base + 4 + j] = db[half] * g2[j] as f32 * if s & (1 << (j + 4)) != 0 { -1.0 } else { 1.0 };
                    }
                }
            }
        }
    }
}

fn iq1_s(b: &[u8], y: &mut [f32]) {
    for (i, y) in y.as_chunks_mut::<QK_K>().0.iter_mut().enumerate() {
        let b = &b[i * 50..][..50];
        let d = f16(u16::from_le_bytes([b[0], b[1]]));
        let qs = &b[2..2 + QK_K / 8];
        let qh = &b[34..34 + QK_K / 16];
        for ib in 0..QK_K / 32 {
            let h = u16::from_le_bytes([qh[2 * ib], qh[2 * ib + 1]]);
            let dl = d * (2.0 * ((h >> 12) & 7) as f32 + 1.0);
            let delta = if h & 0x8000 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
            for l in 0..4 {
                let idx = qs[4 * ib + l] as usize | ((((h >> (3 * l)) & 7) as usize) << 8);
                let g = IQ1S_GRID[idx].to_le_bytes();
                for j in 0..8 {
                    y[ib * 32 + l * 8 + j] = dl * (g[j] as i8 as f32 + delta);
                }
            }
        }
    }
}

fn iq1_m(b: &[u8], y: &mut [f32]) {
    for (i, y) in y.as_chunks_mut::<QK_K>().0.iter_mut().enumerate() {
        let b = &b[i * 56..][..56];
        let qs = &b[..32];
        let qh = &b[32..32 + QK_K / 16];
        let sc = &b[48..48 + QK_K / 32];
        let s = |i: usize| u16::from_le_bytes([sc[2 * i], sc[2 * i + 1]]);
        let bits = (s(0) >> 12) | ((s(1) >> 8) & 0x00f0) | ((s(2) >> 4) & 0x0f00) | (s(3) & 0xf000);
        let d = f16(bits);
        for ib in 0..QK_K / 32 {
            let v = s(ib / 2);
            let dl = [d * (2.0 * ((v >> (6 * (ib % 2))) & 7) as f32 + 1.0), d * (2.0 * ((v >> (6 * (ib % 2) + 3)) & 7) as f32 + 1.0)];
            let idx = [
                qs[4 * ib] as usize | (((qh[2 * ib] as usize) << 8) & 0x700),
                qs[4 * ib + 1] as usize | (((qh[2 * ib] as usize) << 4) & 0x700),
                qs[4 * ib + 2] as usize | (((qh[2 * ib + 1] as usize) << 8) & 0x700),
                qs[4 * ib + 3] as usize | (((qh[2 * ib + 1] as usize) << 4) & 0x700),
            ];
            let delta = [
                if qh[2 * ib] & 0x08 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                if qh[2 * ib] & 0x80 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                if qh[2 * ib + 1] & 0x08 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                if qh[2 * ib + 1] & 0x80 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
            ];
            for l in 0..4 {
                let g = IQ1S_GRID[idx[l]].to_le_bytes();
                for j in 0..8 {
                    y[ib * 32 + l * 8 + j] = dl[if l < 2 { 0 } else { 1 }] * (g[j] as i8 as f32 + delta[l]);
                }
            }
        }
    }
}

fn iq4_nl(b: &[u8], y: &mut [f32]) {
    for (i, y) in y.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let b = &b[i * 18..][..18];
        let d = f16(u16::from_le_bytes([b[0], b[1]]));
        for j in 0..16 {
            y[j] = d * KVALUES_IQ4NL[(b[2 + j] & 0xf) as usize] as f32;
            y[j + 16] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
        }
    }
}

fn iq4_xs(b: &[u8], y: &mut [f32]) {
    for (i, y) in y.as_chunks_mut::<QK_K>().0.iter_mut().enumerate() {
        let b = &b[i * 136..][..136];
        let d = f16(u16::from_le_bytes([b[0], b[1]]));
        let sh = u16::from_le_bytes([b[2], b[3]]);
        let sl = &b[4..4 + QK_K / 64];
        let q = &b[8..];
        for ib in 0..QK_K / 32 {
            let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) as u16 | (((sh >> (2 * ib)) & 3) << 4);
            let dl = d * (ls as f32 - 32.0);
            for j in 0..16 {
                y[ib * 32 + j] = dl * KVALUES_IQ4NL[(q[ib * 16 + j] & 0xf) as usize] as f32;
                y[ib * 32 + 16 + j] = dl * KVALUES_IQ4NL[(q[ib * 16 + j] >> 4) as usize] as f32;
            }
        }
    }
}
// Extracted verbatim from ggml/src/ggml-common.h at llama.cpp 918fe468dbaae80bcdaf975c1b368023f2578ead
static KSIGNS_IQ2XS: [u8; 128] = [
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15, 144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159, 160, 33, 34,
    163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175, 48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63, 192, 65, 66, 195, 68,
    197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207, 80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95, 96, 225, 226, 99, 228, 101, 102,
    231, 232, 105, 106, 235, 108, 237, 238, 111, 240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
];
static IQ2XXS_GRID: [u64; 256] = [
    0x0808080808080808u64,
    0x080808080808082bu64,
    0x0808080808081919u64,
    0x0808080808082b08u64,
    0x0808080808082b2bu64,
    0x0808080808190819u64,
    0x0808080808191908u64,
    0x08080808082b0808u64,
    0x08080808082b082bu64,
    0x08080808082b2b08u64,
    0x08080808082b2b2bu64,
    0x0808080819080819u64,
    0x0808080819081908u64,
    0x0808080819190808u64,
    0x0808080819192b08u64,
    0x08080808192b0819u64,
    0x08080808192b1908u64,
    0x080808082b080808u64,
    0x080808082b08082bu64,
    0x080808082b082b2bu64,
    0x080808082b2b082bu64,
    0x0808081908080819u64,
    0x0808081908081908u64,
    0x0808081908190808u64,
    0x0808081908191919u64,
    0x0808081919080808u64,
    0x080808192b081908u64,
    0x080808192b192b08u64,
    0x0808082b08080808u64,
    0x0808082b0808082bu64,
    0x0808082b082b082bu64,
    0x0808082b2b08082bu64,
    0x0808190808080819u64,
    0x0808190808081908u64,
    0x0808190808190808u64,
    0x08081908082b0819u64,
    0x08081908082b1908u64,
    0x0808190819080808u64,
    0x080819081908082bu64,
    0x0808190819082b08u64,
    0x08081908192b0808u64,
    0x080819082b080819u64,
    0x080819082b081908u64,
    0x080819082b190808u64,
    0x080819082b2b1908u64,
    0x0808191908080808u64,
    0x080819190808082bu64,
    0x0808191908082b08u64,
    0x08081919082b0808u64,
    0x080819191908192bu64,
    0x08081919192b2b19u64,
    0x080819192b080808u64,
    0x080819192b190819u64,
    0x0808192b08082b19u64,
    0x0808192b08190808u64,
    0x0808192b19080808u64,
    0x0808192b2b081908u64,
    0x0808192b2b2b1908u64,
    0x08082b0808080808u64,
    0x08082b0808081919u64,
    0x08082b0808082b08u64,
    0x08082b0808191908u64,
    0x08082b08082b2b08u64,
    0x08082b0819080819u64,
    0x08082b0819081908u64,
    0x08082b0819190808u64,
    0x08082b081919082bu64,
    0x08082b082b082b08u64,
    0x08082b1908081908u64,
    0x08082b1919080808u64,
    0x08082b2b0808082bu64,
    0x08082b2b08191908u64,
    0x0819080808080819u64,
    0x0819080808081908u64,
    0x0819080808190808u64,
    0x08190808082b0819u64,
    0x0819080819080808u64,
    0x08190808192b0808u64,
    0x081908082b081908u64,
    0x081908082b190808u64,
    0x081908082b191919u64,
    0x0819081908080808u64,
    0x0819081908082b08u64,
    0x08190819082b0808u64,
    0x0819081919190808u64,
    0x0819081919192b2bu64,
    0x081908192b080808u64,
    0x0819082b082b1908u64,
    0x0819082b19081919u64,
    0x0819190808080808u64,
    0x0819190808082b08u64,
    0x08191908082b0808u64,
    0x08191908082b1919u64,
    0x0819190819082b19u64,
    0x081919082b080808u64,
    0x0819191908192b08u64,
    0x08191919192b082bu64,
    0x0819192b08080808u64,
    0x0819192b0819192bu64,
    0x08192b0808080819u64,
    0x08192b0808081908u64,
    0x08192b0808190808u64,
    0x08192b0819080808u64,
    0x08192b082b080819u64,
    0x08192b1908080808u64,
    0x08192b1908081919u64,
    0x08192b192b2b0808u64,
    0x08192b2b19190819u64,
    0x082b080808080808u64,
    0x082b08080808082bu64,
    0x082b080808082b2bu64,
    0x082b080819081908u64,
    0x082b0808192b0819u64,
    0x082b08082b080808u64,
    0x082b08082b08082bu64,
    0x082b0819082b2b19u64,
    0x082b081919082b08u64,
    0x082b082b08080808u64,
    0x082b082b0808082bu64,
    0x082b190808080819u64,
    0x082b190808081908u64,
    0x082b190808190808u64,
    0x082b190819080808u64,
    0x082b19081919192bu64,
    0x082b191908080808u64,
    0x082b191919080819u64,
    0x082b1919192b1908u64,
    0x082b192b2b190808u64,
    0x082b2b0808082b08u64,
    0x082b2b08082b0808u64,
    0x082b2b082b191908u64,
    0x082b2b2b19081908u64,
    0x1908080808080819u64,
    0x1908080808081908u64,
    0x1908080808190808u64,
    0x1908080808192b08u64,
    0x19080808082b0819u64,
    0x19080808082b1908u64,
    0x1908080819080808u64,
    0x1908080819082b08u64,
    0x190808081919192bu64,
    0x19080808192b0808u64,
    0x190808082b080819u64,
    0x190808082b081908u64,
    0x190808082b190808u64,
    0x1908081908080808u64,
    0x19080819082b0808u64,
    0x19080819192b0819u64,
    0x190808192b080808u64,
    0x190808192b081919u64,
    0x1908082b08080819u64,
    0x1908082b08190808u64,
    0x1908082b19082b08u64,
    0x1908082b1919192bu64,
    0x1908082b192b2b08u64,
    0x1908190808080808u64,
    0x1908190808082b08u64,
    0x19081908082b0808u64,
    0x190819082b080808u64,
    0x190819082b192b19u64,
    0x190819190819082bu64,
    0x19081919082b1908u64,
    0x1908192b08080808u64,
    0x19082b0808080819u64,
    0x19082b0808081908u64,
    0x19082b0808190808u64,
    0x19082b0819080808u64,
    0x19082b0819081919u64,
    0x19082b1908080808u64,
    0x19082b1919192b08u64,
    0x19082b19192b0819u64,
    0x19082b192b08082bu64,
    0x19082b2b19081919u64,
    0x19082b2b2b190808u64,
    0x1919080808080808u64,
    0x1919080808082b08u64,
    0x1919080808190819u64,
    0x1919080808192b19u64,
    0x19190808082b0808u64,
    0x191908082b080808u64,
    0x191908082b082b08u64,
    0x1919081908081908u64,
    0x191908191908082bu64,
    0x191908192b2b1908u64,
    0x1919082b2b190819u64,
    0x191919082b190808u64,
    0x191919082b19082bu64,
    0x1919191908082b2bu64,
    0x1919192b08080819u64,
    0x1919192b19191908u64,
    0x19192b0808080808u64,
    0x19192b0808190819u64,
    0x19192b0808192b19u64,
    0x19192b08192b1908u64,
    0x19192b1919080808u64,
    0x19192b2b08082b08u64,
    0x192b080808081908u64,
    0x192b080808190808u64,
    0x192b080819080808u64,
    0x192b0808192b2b08u64,
    0x192b081908080808u64,
    0x192b081919191919u64,
    0x192b082b08192b08u64,
    0x192b082b192b0808u64,
    0x192b190808080808u64,
    0x192b190808081919u64,
    0x192b191908190808u64,
    0x192b19190819082bu64,
    0x192b19192b081908u64,
    0x192b2b081908082bu64,
    0x2b08080808080808u64,
    0x2b0808080808082bu64,
    0x2b08080808082b2bu64,
    0x2b08080819080819u64,
    0x2b0808082b08082bu64,
    0x2b08081908081908u64,
    0x2b08081908192b08u64,
    0x2b08081919080808u64,
    0x2b08082b08190819u64,
    0x2b08190808080819u64,
    0x2b08190808081908u64,
    0x2b08190808190808u64,
    0x2b08190808191919u64,
    0x2b08190819080808u64,
    0x2b081908192b0808u64,
    0x2b08191908080808u64,
    0x2b0819191908192bu64,
    0x2b0819192b191908u64,
    0x2b08192b08082b19u64,
    0x2b08192b19080808u64,
    0x2b08192b192b0808u64,
    0x2b082b080808082bu64,
    0x2b082b1908081908u64,
    0x2b082b2b08190819u64,
    0x2b19080808081908u64,
    0x2b19080808190808u64,
    0x2b190808082b1908u64,
    0x2b19080819080808u64,
    0x2b1908082b2b0819u64,
    0x2b1908190819192bu64,
    0x2b1908192b080808u64,
    0x2b19082b19081919u64,
    0x2b19190808080808u64,
    0x2b191908082b082bu64,
    0x2b19190819081908u64,
    0x2b19191919190819u64,
    0x2b192b082b080819u64,
    0x2b192b19082b0808u64,
    0x2b2b08080808082bu64,
    0x2b2b080819190808u64,
    0x2b2b08082b081919u64,
    0x2b2b081908082b19u64,
    0x2b2b082b08080808u64,
    0x2b2b190808192b08u64,
    0x2b2b2b0819190808u64,
    0x2b2b2b1908081908u64,
];
static IQ2XS_GRID: [u64; 512] = [
    0x0808080808080808u64,
    0x080808080808082bu64,
    0x0808080808081919u64,
    0x0808080808082b08u64,
    0x0808080808082b2bu64,
    0x0808080808190819u64,
    0x0808080808191908u64,
    0x080808080819192bu64,
    0x0808080808192b19u64,
    0x08080808082b0808u64,
    0x08080808082b082bu64,
    0x08080808082b1919u64,
    0x08080808082b2b08u64,
    0x0808080819080819u64,
    0x0808080819081908u64,
    0x080808081908192bu64,
    0x0808080819082b19u64,
    0x0808080819190808u64,
    0x080808081919082bu64,
    0x0808080819191919u64,
    0x0808080819192b08u64,
    0x08080808192b0819u64,
    0x08080808192b1908u64,
    0x080808082b080808u64,
    0x080808082b08082bu64,
    0x080808082b081919u64,
    0x080808082b082b08u64,
    0x080808082b190819u64,
    0x080808082b191908u64,
    0x080808082b192b19u64,
    0x080808082b2b0808u64,
    0x0808081908080819u64,
    0x0808081908081908u64,
    0x080808190808192bu64,
    0x0808081908082b19u64,
    0x0808081908190808u64,
    0x080808190819082bu64,
    0x0808081908191919u64,
    0x0808081908192b08u64,
    0x0808081908192b2bu64,
    0x08080819082b0819u64,
    0x08080819082b1908u64,
    0x0808081919080808u64,
    0x080808191908082bu64,
    0x0808081919081919u64,
    0x0808081919082b08u64,
    0x0808081919190819u64,
    0x0808081919191908u64,
    0x08080819192b0808u64,
    0x08080819192b2b08u64,
    0x080808192b080819u64,
    0x080808192b081908u64,
    0x080808192b190808u64,
    0x0808082b08080808u64,
    0x0808082b0808082bu64,
    0x0808082b08081919u64,
    0x0808082b08082b08u64,
    0x0808082b08190819u64,
    0x0808082b08191908u64,
    0x0808082b082b0808u64,
    0x0808082b19080819u64,
    0x0808082b19081908u64,
    0x0808082b19190808u64,
    0x0808082b19191919u64,
    0x0808082b2b080808u64,
    0x0808082b2b082b2bu64,
    0x0808190808080819u64,
    0x0808190808081908u64,
    0x080819080808192bu64,
    0x0808190808082b19u64,
    0x0808190808190808u64,
    0x080819080819082bu64,
    0x0808190808191919u64,
    0x0808190808192b08u64,
    0x08081908082b0819u64,
    0x08081908082b1908u64,
    0x0808190819080808u64,
    0x080819081908082bu64,
    0x0808190819081919u64,
    0x0808190819082b08u64,
    0x0808190819190819u64,
    0x0808190819191908u64,
    0x080819081919192bu64,
    0x08081908192b0808u64,
    0x080819082b080819u64,
    0x080819082b081908u64,
    0x080819082b190808u64,
    0x0808191908080808u64,
    0x080819190808082bu64,
    0x0808191908081919u64,
    0x0808191908082b08u64,
    0x0808191908190819u64,
    0x0808191908191908u64,
    0x08081919082b0808u64,
    0x0808191919080819u64,
    0x0808191919081908u64,
    0x0808191919190808u64,
    0x08081919192b0819u64,
    0x080819192b080808u64,
    0x0808192b08080819u64,
    0x0808192b08081908u64,
    0x0808192b08190808u64,
    0x0808192b082b192bu64,
    0x0808192b19080808u64,
    0x0808192b1908082bu64,
    0x0808192b2b081908u64,
    0x08082b0808080808u64,
    0x08082b080808082bu64,
    0x08082b0808081919u64,
    0x08082b0808082b08u64,
    0x08082b0808082b2bu64,
    0x08082b0808190819u64,
    0x08082b0808191908u64,
    0x08082b08082b0808u64,
    0x08082b08082b1919u64,
    0x08082b0819080819u64,
    0x08082b0819081908u64,
    0x08082b0819190808u64,
    0x08082b0819192b08u64,
    0x08082b082b080808u64,
    0x08082b082b2b0808u64,
    0x08082b082b2b2b2bu64,
    0x08082b1908080819u64,
    0x08082b1908081908u64,
    0x08082b1908190808u64,
    0x08082b1919080808u64,
    0x08082b192b080819u64,
    0x08082b192b082b19u64,
    0x08082b2b08080808u64,
    0x08082b2b082b0808u64,
    0x08082b2b082b2b08u64,
    0x08082b2b2b19192bu64,
    0x08082b2b2b2b0808u64,
    0x0819080808080819u64,
    0x0819080808081908u64,
    0x081908080808192bu64,
    0x0819080808082b19u64,
    0x0819080808190808u64,
    0x081908080819082bu64,
    0x0819080808191919u64,
    0x0819080808192b08u64,
    0x08190808082b0819u64,
    0x08190808082b1908u64,
    0x0819080819080808u64,
    0x081908081908082bu64,
    0x0819080819081919u64,
    0x0819080819082b08u64,
    0x0819080819190819u64,
    0x0819080819191908u64,
    0x08190808192b0808u64,
    0x08190808192b2b2bu64,
    0x081908082b080819u64,
    0x081908082b081908u64,
    0x081908082b190808u64,
    0x0819081908080808u64,
    0x081908190808082bu64,
    0x0819081908081919u64,
    0x0819081908082b08u64,
    0x0819081908190819u64,
    0x0819081908191908u64,
    0x08190819082b0808u64,
    0x0819081919080819u64,
    0x0819081919081908u64,
    0x0819081919190808u64,
    0x081908192b080808u64,
    0x081908192b191908u64,
    0x081908192b19192bu64,
    0x0819082b08080819u64,
    0x0819082b08081908u64,
    0x0819082b0808192bu64,
    0x0819082b08190808u64,
    0x0819082b19080808u64,
    0x0819082b192b0808u64,
    0x0819190808080808u64,
    0x081919080808082bu64,
    0x0819190808081919u64,
    0x0819190808082b08u64,
    0x0819190808190819u64,
    0x0819190808191908u64,
    0x08191908082b0808u64,
    0x0819190819080819u64,
    0x0819190819081908u64,
    0x0819190819082b19u64,
    0x0819190819190808u64,
    0x08191908192b1908u64,
    0x081919082b080808u64,
    0x0819191908080819u64,
    0x0819191908081908u64,
    0x0819191908190808u64,
    0x0819191919080808u64,
    0x0819192b08080808u64,
    0x0819192b08191908u64,
    0x0819192b19082b19u64,
    0x08192b0808080819u64,
    0x08192b0808081908u64,
    0x08192b0808190808u64,
    0x08192b080819082bu64,
    0x08192b0819080808u64,
    0x08192b0819191908u64,
    0x08192b082b08192bu64,
    0x08192b1908080808u64,
    0x08192b1908081919u64,
    0x08192b19192b192bu64,
    0x08192b2b19190819u64,
    0x08192b2b2b2b2b19u64,
    0x082b080808080808u64,
    0x082b08080808082bu64,
    0x082b080808081919u64,
    0x082b080808082b08u64,
    0x082b080808082b2bu64,
    0x082b080808190819u64,
    0x082b080808191908u64,
    0x082b0808082b0808u64,
    0x082b080819080819u64,
    0x082b080819081908u64,
    0x082b080819190808u64,
    0x082b08082b080808u64,
    0x082b08082b2b0808u64,
    0x082b081908080819u64,
    0x082b081908081908u64,
    0x082b081908190808u64,
    0x082b081919080808u64,
    0x082b081919082b08u64,
    0x082b0819192b1919u64,
    0x082b082b08080808u64,
    0x082b082b082b082bu64,
    0x082b082b2b080808u64,
    0x082b082b2b2b2b08u64,
    0x082b190808080819u64,
    0x082b190808081908u64,
    0x082b190808190808u64,
    0x082b1908082b2b19u64,
    0x082b190819080808u64,
    0x082b191908080808u64,
    0x082b191919080819u64,
    0x082b19191919082bu64,
    0x082b19192b192b19u64,
    0x082b192b08080819u64,
    0x082b192b08192b2bu64,
    0x082b192b2b2b192bu64,
    0x082b2b0808080808u64,
    0x082b2b0808082b08u64,
    0x082b2b0808082b2bu64,
    0x082b2b08082b0808u64,
    0x082b2b0819191919u64,
    0x082b2b082b082b08u64,
    0x082b2b082b2b082bu64,
    0x082b2b19192b2b08u64,
    0x082b2b192b190808u64,
    0x082b2b2b08082b08u64,
    0x082b2b2b082b0808u64,
    0x082b2b2b2b08082bu64,
    0x082b2b2b2b082b08u64,
    0x082b2b2b2b082b2bu64,
    0x1908080808080819u64,
    0x1908080808081908u64,
    0x190808080808192bu64,
    0x1908080808082b19u64,
    0x1908080808190808u64,
    0x190808080819082bu64,
    0x1908080808191919u64,
    0x1908080808192b08u64,
    0x19080808082b0819u64,
    0x19080808082b1908u64,
    0x1908080819080808u64,
    0x190808081908082bu64,
    0x1908080819081919u64,
    0x1908080819082b08u64,
    0x1908080819082b2bu64,
    0x1908080819190819u64,
    0x1908080819191908u64,
    0x19080808192b0808u64,
    0x19080808192b1919u64,
    0x190808082b080819u64,
    0x190808082b081908u64,
    0x190808082b190808u64,
    0x1908081908080808u64,
    0x190808190808082bu64,
    0x1908081908081919u64,
    0x1908081908082b08u64,
    0x1908081908190819u64,
    0x1908081908191908u64,
    0x19080819082b0808u64,
    0x1908081919080819u64,
    0x1908081919081908u64,
    0x1908081919190808u64,
    0x190808192b080808u64,
    0x190808192b081919u64,
    0x190808192b2b082bu64,
    0x1908082b08080819u64,
    0x1908082b08081908u64,
    0x1908082b08190808u64,
    0x1908082b0819082bu64,
    0x1908082b082b2b19u64,
    0x1908082b19080808u64,
    0x1908190808080808u64,
    0x190819080808082bu64,
    0x1908190808081919u64,
    0x1908190808082b08u64,
    0x1908190808190819u64,
    0x1908190808191908u64,
    0x1908190808192b19u64,
    0x19081908082b0808u64,
    0x1908190819080819u64,
    0x1908190819081908u64,
    0x1908190819190808u64,
    0x190819082b080808u64,
    0x190819082b191908u64,
    0x1908191908080819u64,
    0x1908191908081908u64,
    0x1908191908190808u64,
    0x19081919082b1908u64,
    0x1908191919080808u64,
    0x190819192b192b2bu64,
    0x1908192b08080808u64,
    0x1908192b08082b2bu64,
    0x1908192b19081908u64,
    0x1908192b19190808u64,
    0x19082b0808080819u64,
    0x19082b0808081908u64,
    0x19082b0808190808u64,
    0x19082b0819080808u64,
    0x19082b0819081919u64,
    0x19082b0819191908u64,
    0x19082b08192b082bu64,
    0x19082b1908080808u64,
    0x19082b1908190819u64,
    0x19082b1919081908u64,
    0x19082b1919190808u64,
    0x19082b19192b2b19u64,
    0x19082b2b08081908u64,
    0x1919080808080808u64,
    0x191908080808082bu64,
    0x1919080808081919u64,
    0x1919080808082b08u64,
    0x1919080808190819u64,
    0x1919080808191908u64,
    0x19190808082b0808u64,
    0x19190808082b2b08u64,
    0x1919080819080819u64,
    0x1919080819081908u64,
    0x1919080819190808u64,
    0x191908082b080808u64,
    0x1919081908080819u64,
    0x1919081908081908u64,
    0x1919081908190808u64,
    0x1919081908191919u64,
    0x1919081919080808u64,
    0x191908191908082bu64,
    0x1919082b08080808u64,
    0x1919082b19081908u64,
    0x1919082b2b2b2b2bu64,
    0x1919190808080819u64,
    0x1919190808081908u64,
    0x1919190808190808u64,
    0x19191908082b0819u64,
    0x1919190819080808u64,
    0x19191908192b0808u64,
    0x191919082b080819u64,
    0x191919082b2b0819u64,
    0x1919191908080808u64,
    0x1919191908082b08u64,
    0x191919192b080808u64,
    0x191919192b082b08u64,
    0x1919192b082b0819u64,
    0x1919192b192b2b08u64,
    0x1919192b2b2b0819u64,
    0x19192b0808080808u64,
    0x19192b0808191908u64,
    0x19192b0819080819u64,
    0x19192b0819190808u64,
    0x19192b082b192b19u64,
    0x19192b1908192b2bu64,
    0x19192b1919080808u64,
    0x19192b191908082bu64,
    0x19192b2b2b081919u64,
    0x192b080808080819u64,
    0x192b080808081908u64,
    0x192b080808190808u64,
    0x192b080819080808u64,
    0x192b080819191908u64,
    0x192b0808192b082bu64,
    0x192b08082b08192bu64,
    0x192b08082b2b2b19u64,
    0x192b081908080808u64,
    0x192b082b082b1908u64,
    0x192b082b19082b2bu64,
    0x192b082b2b19082bu64,
    0x192b190808080808u64,
    0x192b19080819192bu64,
    0x192b191908190808u64,
    0x192b191919080808u64,
    0x192b191919081919u64,
    0x192b19192b2b1908u64,
    0x192b2b0808080819u64,
    0x192b2b08192b2b2bu64,
    0x192b2b19082b1919u64,
    0x192b2b2b0808192bu64,
    0x192b2b2b19191908u64,
    0x192b2b2b192b082bu64,
    0x2b08080808080808u64,
    0x2b0808080808082bu64,
    0x2b08080808081919u64,
    0x2b08080808082b08u64,
    0x2b08080808190819u64,
    0x2b08080808191908u64,
    0x2b080808082b0808u64,
    0x2b080808082b2b2bu64,
    0x2b08080819080819u64,
    0x2b08080819081908u64,
    0x2b08080819190808u64,
    0x2b0808082b080808u64,
    0x2b0808082b08082bu64,
    0x2b0808082b2b2b08u64,
    0x2b0808082b2b2b2bu64,
    0x2b08081908080819u64,
    0x2b08081908081908u64,
    0x2b0808190808192bu64,
    0x2b08081908190808u64,
    0x2b08081919080808u64,
    0x2b08081919190819u64,
    0x2b08081919192b19u64,
    0x2b08082b08080808u64,
    0x2b08082b082b0808u64,
    0x2b08082b2b080808u64,
    0x2b08082b2b08082bu64,
    0x2b08082b2b2b0808u64,
    0x2b08082b2b2b2b08u64,
    0x2b08190808080819u64,
    0x2b08190808081908u64,
    0x2b08190808190808u64,
    0x2b0819080819082bu64,
    0x2b08190808191919u64,
    0x2b08190819080808u64,
    0x2b081908192b0808u64,
    0x2b0819082b082b19u64,
    0x2b08191908080808u64,
    0x2b08191919081908u64,
    0x2b0819192b2b1919u64,
    0x2b08192b08192b08u64,
    0x2b08192b192b2b2bu64,
    0x2b082b0808080808u64,
    0x2b082b0808082b08u64,
    0x2b082b08082b1919u64,
    0x2b082b0819192b2bu64,
    0x2b082b082b080808u64,
    0x2b082b082b08082bu64,
    0x2b082b082b2b2b08u64,
    0x2b082b190808192bu64,
    0x2b082b2b082b082bu64,
    0x2b082b2b2b080808u64,
    0x2b082b2b2b082b08u64,
    0x2b082b2b2b19192bu64,
    0x2b082b2b2b2b2b08u64,
    0x2b19080808080819u64,
    0x2b19080808081908u64,
    0x2b19080808190808u64,
    0x2b19080819080808u64,
    0x2b1908081919192bu64,
    0x2b1908082b081908u64,
    0x2b19081908080808u64,
    0x2b190819082b082bu64,
    0x2b190819192b1908u64,
    0x2b19082b1919192bu64,
    0x2b19082b2b082b19u64,
    0x2b19190808080808u64,
    0x2b19190808081919u64,
    0x2b19190819081908u64,
    0x2b19190819190808u64,
    0x2b19190819192b08u64,
    0x2b191919082b2b19u64,
    0x2b1919192b190808u64,
    0x2b1919192b19082bu64,
    0x2b19192b19080819u64,
    0x2b192b0819190819u64,
    0x2b192b082b2b192bu64,
    0x2b192b1919082b19u64,
    0x2b192b2b08191919u64,
    0x2b192b2b192b0808u64,
    0x2b2b080808080808u64,
    0x2b2b08080808082bu64,
    0x2b2b080808082b08u64,
    0x2b2b080808082b2bu64,
    0x2b2b0808082b0808u64,
    0x2b2b0808082b2b2bu64,
    0x2b2b08082b2b0808u64,
    0x2b2b081919190819u64,
    0x2b2b081919192b19u64,
    0x2b2b08192b2b192bu64,
    0x2b2b082b08080808u64,
    0x2b2b082b0808082bu64,
    0x2b2b082b08082b08u64,
    0x2b2b082b082b2b2bu64,
    0x2b2b082b2b080808u64,
    0x2b2b082b2b2b0808u64,
    0x2b2b190819080808u64,
    0x2b2b19082b191919u64,
    0x2b2b192b192b1919u64,
    0x2b2b192b2b192b08u64,
    0x2b2b2b0808082b2bu64,
    0x2b2b2b08082b0808u64,
    0x2b2b2b08082b082bu64,
    0x2b2b2b08082b2b08u64,
    0x2b2b2b082b2b0808u64,
    0x2b2b2b082b2b2b08u64,
    0x2b2b2b1908081908u64,
    0x2b2b2b192b081908u64,
    0x2b2b2b192b08192bu64,
    0x2b2b2b2b082b2b08u64,
    0x2b2b2b2b082b2b2bu64,
    0x2b2b2b2b2b190819u64,
    0x2b2b2b2b2b2b2b2bu64,
];
static IQ2S_GRID: [u64; 1024] = [
    0x0808080808080808u64,
    0x080808080808082bu64,
    0x0808080808081919u64,
    0x0808080808082b08u64,
    0x0808080808082b2bu64,
    0x0808080808190819u64,
    0x0808080808191908u64,
    0x080808080819192bu64,
    0x0808080808192b19u64,
    0x08080808082b0808u64,
    0x08080808082b082bu64,
    0x08080808082b1919u64,
    0x08080808082b2b08u64,
    0x0808080819080819u64,
    0x0808080819081908u64,
    0x080808081908192bu64,
    0x0808080819082b19u64,
    0x0808080819190808u64,
    0x080808081919082bu64,
    0x0808080819191919u64,
    0x0808080819192b08u64,
    0x08080808192b0819u64,
    0x08080808192b1908u64,
    0x08080808192b192bu64,
    0x08080808192b2b19u64,
    0x080808082b080808u64,
    0x080808082b08082bu64,
    0x080808082b081919u64,
    0x080808082b082b08u64,
    0x080808082b190819u64,
    0x080808082b191908u64,
    0x080808082b2b0808u64,
    0x080808082b2b1919u64,
    0x080808082b2b2b2bu64,
    0x0808081908080819u64,
    0x0808081908081908u64,
    0x080808190808192bu64,
    0x0808081908082b19u64,
    0x0808081908190808u64,
    0x080808190819082bu64,
    0x0808081908191919u64,
    0x0808081908192b08u64,
    0x08080819082b0819u64,
    0x08080819082b1908u64,
    0x0808081919080808u64,
    0x080808191908082bu64,
    0x0808081919081919u64,
    0x0808081919082b08u64,
    0x0808081919190819u64,
    0x0808081919191908u64,
    0x080808191919192bu64,
    0x0808081919192b19u64,
    0x08080819192b0808u64,
    0x08080819192b1919u64,
    0x08080819192b2b08u64,
    0x080808192b080819u64,
    0x080808192b081908u64,
    0x080808192b190808u64,
    0x080808192b19082bu64,
    0x080808192b191919u64,
    0x080808192b2b0819u64,
    0x080808192b2b1908u64,
    0x0808082b08080808u64,
    0x0808082b0808082bu64,
    0x0808082b08081919u64,
    0x0808082b08082b08u64,
    0x0808082b08190819u64,
    0x0808082b08191908u64,
    0x0808082b082b0808u64,
    0x0808082b082b2b2bu64,
    0x0808082b19080819u64,
    0x0808082b19081908u64,
    0x0808082b1908192bu64,
    0x0808082b19082b19u64,
    0x0808082b19190808u64,
    0x0808082b19191919u64,
    0x0808082b2b080808u64,
    0x0808082b2b081919u64,
    0x0808082b2b082b2bu64,
    0x0808082b2b191908u64,
    0x0808082b2b2b082bu64,
    0x0808190808080819u64,
    0x0808190808081908u64,
    0x080819080808192bu64,
    0x0808190808082b19u64,
    0x0808190808190808u64,
    0x080819080819082bu64,
    0x0808190808191919u64,
    0x0808190808192b08u64,
    0x08081908082b0819u64,
    0x08081908082b1908u64,
    0x08081908082b192bu64,
    0x08081908082b2b19u64,
    0x0808190819080808u64,
    0x080819081908082bu64,
    0x0808190819081919u64,
    0x0808190819082b08u64,
    0x0808190819082b2bu64,
    0x0808190819190819u64,
    0x0808190819191908u64,
    0x080819081919192bu64,
    0x0808190819192b19u64,
    0x08081908192b0808u64,
    0x08081908192b082bu64,
    0x08081908192b1919u64,
    0x080819082b080819u64,
    0x080819082b081908u64,
    0x080819082b08192bu64,
    0x080819082b082b19u64,
    0x080819082b190808u64,
    0x080819082b191919u64,
    0x080819082b192b08u64,
    0x080819082b2b0819u64,
    0x080819082b2b1908u64,
    0x0808191908080808u64,
    0x080819190808082bu64,
    0x0808191908081919u64,
    0x0808191908082b08u64,
    0x0808191908082b2bu64,
    0x0808191908190819u64,
    0x0808191908191908u64,
    0x080819190819192bu64,
    0x0808191908192b19u64,
    0x08081919082b0808u64,
    0x08081919082b1919u64,
    0x08081919082b2b08u64,
    0x0808191919080819u64,
    0x0808191919081908u64,
    0x080819191908192bu64,
    0x0808191919082b19u64,
    0x0808191919190808u64,
    0x080819191919082bu64,
    0x0808191919191919u64,
    0x0808191919192b08u64,
    0x08081919192b0819u64,
    0x08081919192b1908u64,
    0x080819192b080808u64,
    0x080819192b08082bu64,
    0x080819192b081919u64,
    0x080819192b082b08u64,
    0x080819192b190819u64,
    0x080819192b191908u64,
    0x080819192b2b0808u64,
    0x0808192b08080819u64,
    0x0808192b08081908u64,
    0x0808192b0808192bu64,
    0x0808192b08082b19u64,
    0x0808192b08190808u64,
    0x0808192b08191919u64,
    0x0808192b19080808u64,
    0x0808192b19081919u64,
    0x0808192b19082b08u64,
    0x0808192b19190819u64,
    0x0808192b19191908u64,
    0x0808192b192b0808u64,
    0x0808192b2b080819u64,
    0x0808192b2b081908u64,
    0x0808192b2b190808u64,
    0x08082b0808080808u64,
    0x08082b080808082bu64,
    0x08082b0808081919u64,
    0x08082b0808082b08u64,
    0x08082b0808190819u64,
    0x08082b0808191908u64,
    0x08082b080819192bu64,
    0x08082b0808192b19u64,
    0x08082b08082b0808u64,
    0x08082b08082b1919u64,
    0x08082b08082b2b2bu64,
    0x08082b0819080819u64,
    0x08082b0819081908u64,
    0x08082b081908192bu64,
    0x08082b0819082b19u64,
    0x08082b0819190808u64,
    0x08082b081919082bu64,
    0x08082b0819191919u64,
    0x08082b0819192b08u64,
    0x08082b08192b0819u64,
    0x08082b08192b1908u64,
    0x08082b082b080808u64,
    0x08082b082b081919u64,
    0x08082b082b191908u64,
    0x08082b082b2b2b2bu64,
    0x08082b1908080819u64,
    0x08082b1908081908u64,
    0x08082b1908190808u64,
    0x08082b190819082bu64,
    0x08082b1908191919u64,
    0x08082b1908192b08u64,
    0x08082b19082b0819u64,
    0x08082b1919080808u64,
    0x08082b1919081919u64,
    0x08082b1919082b08u64,
    0x08082b1919190819u64,
    0x08082b1919191908u64,
    0x08082b19192b0808u64,
    0x08082b192b080819u64,
    0x08082b192b190808u64,
    0x08082b2b08080808u64,
    0x08082b2b08190819u64,
    0x08082b2b08191908u64,
    0x08082b2b082b082bu64,
    0x08082b2b082b2b08u64,
    0x08082b2b082b2b2bu64,
    0x08082b2b19190808u64,
    0x08082b2b2b192b19u64,
    0x0819080808080819u64,
    0x0819080808081908u64,
    0x081908080808192bu64,
    0x0819080808082b19u64,
    0x0819080808190808u64,
    0x081908080819082bu64,
    0x0819080808191919u64,
    0x0819080808192b08u64,
    0x08190808082b0819u64,
    0x08190808082b1908u64,
    0x08190808082b192bu64,
    0x0819080819080808u64,
    0x081908081908082bu64,
    0x0819080819081919u64,
    0x0819080819082b08u64,
    0x0819080819190819u64,
    0x0819080819191908u64,
    0x081908081919192bu64,
    0x0819080819192b19u64,
    0x08190808192b0808u64,
    0x08190808192b082bu64,
    0x08190808192b1919u64,
    0x08190808192b2b08u64,
    0x081908082b080819u64,
    0x081908082b081908u64,
    0x081908082b08192bu64,
    0x081908082b190808u64,
    0x081908082b191919u64,
    0x081908082b192b08u64,
    0x081908082b2b0819u64,
    0x081908082b2b1908u64,
    0x0819081908080808u64,
    0x081908190808082bu64,
    0x0819081908081919u64,
    0x0819081908082b08u64,
    0x0819081908082b2bu64,
    0x0819081908190819u64,
    0x0819081908191908u64,
    0x081908190819192bu64,
    0x0819081908192b19u64,
    0x08190819082b0808u64,
    0x08190819082b082bu64,
    0x08190819082b1919u64,
    0x08190819082b2b08u64,
    0x0819081919080819u64,
    0x0819081919081908u64,
    0x081908191908192bu64,
    0x0819081919082b19u64,
    0x0819081919190808u64,
    0x081908191919082bu64,
    0x0819081919191919u64,
    0x0819081919192b08u64,
    0x08190819192b0819u64,
    0x08190819192b1908u64,
    0x081908192b080808u64,
    0x081908192b08082bu64,
    0x081908192b081919u64,
    0x081908192b082b08u64,
    0x081908192b190819u64,
    0x081908192b191908u64,
    0x0819082b08080819u64,
    0x0819082b08081908u64,
    0x0819082b08082b19u64,
    0x0819082b08190808u64,
    0x0819082b08191919u64,
    0x0819082b082b0819u64,
    0x0819082b082b1908u64,
    0x0819082b19080808u64,
    0x0819082b19081919u64,
    0x0819082b19190819u64,
    0x0819082b19191908u64,
    0x0819082b2b080819u64,
    0x0819082b2b081908u64,
    0x0819082b2b190808u64,
    0x0819190808080808u64,
    0x081919080808082bu64,
    0x0819190808081919u64,
    0x0819190808082b08u64,
    0x0819190808190819u64,
    0x0819190808191908u64,
    0x081919080819192bu64,
    0x0819190808192b19u64,
    0x08191908082b0808u64,
    0x08191908082b1919u64,
    0x08191908082b2b08u64,
    0x0819190819080819u64,
    0x0819190819081908u64,
    0x081919081908192bu64,
    0x0819190819082b19u64,
    0x0819190819190808u64,
    0x081919081919082bu64,
    0x0819190819191919u64,
    0x0819190819192b08u64,
    0x08191908192b0819u64,
    0x08191908192b1908u64,
    0x081919082b080808u64,
    0x081919082b08082bu64,
    0x081919082b081919u64,
    0x081919082b082b08u64,
    0x081919082b190819u64,
    0x081919082b191908u64,
    0x081919082b2b0808u64,
    0x0819191908080819u64,
    0x0819191908081908u64,
    0x081919190808192bu64,
    0x0819191908082b19u64,
    0x0819191908190808u64,
    0x081919190819082bu64,
    0x0819191908191919u64,
    0x0819191908192b08u64,
    0x08191919082b0819u64,
    0x08191919082b1908u64,
    0x0819191919080808u64,
    0x081919191908082bu64,
    0x0819191919081919u64,
    0x0819191919082b08u64,
    0x0819191919190819u64,
    0x0819191919191908u64,
    0x08191919192b0808u64,
    0x081919192b080819u64,
    0x081919192b081908u64,
    0x081919192b190808u64,
    0x0819192b08080808u64,
    0x0819192b08081919u64,
    0x0819192b08082b08u64,
    0x0819192b08190819u64,
    0x0819192b08191908u64,
    0x0819192b082b0808u64,
    0x0819192b19080819u64,
    0x0819192b19081908u64,
    0x0819192b19190808u64,
    0x0819192b2b080808u64,
    0x0819192b2b2b2b2bu64,
    0x08192b0808080819u64,
    0x08192b0808081908u64,
    0x08192b080808192bu64,
    0x08192b0808082b19u64,
    0x08192b0808190808u64,
    0x08192b0808191919u64,
    0x08192b0808192b08u64,
    0x08192b08082b0819u64,
    0x08192b0819080808u64,
    0x08192b081908082bu64,
    0x08192b0819081919u64,
    0x08192b0819082b08u64,
    0x08192b0819190819u64,
    0x08192b0819191908u64,
    0x08192b08192b0808u64,
    0x08192b082b080819u64,
    0x08192b082b081908u64,
    0x08192b1908080808u64,
    0x08192b190808082bu64,
    0x08192b1908081919u64,
    0x08192b1908082b08u64,
    0x08192b1908190819u64,
    0x08192b1908191908u64,
    0x08192b19082b0808u64,
    0x08192b1919080819u64,
    0x08192b1919081908u64,
    0x08192b1919190808u64,
    0x08192b19192b2b19u64,
    0x08192b192b2b082bu64,
    0x08192b2b08081908u64,
    0x08192b2b08190808u64,
    0x08192b2b19080808u64,
    0x08192b2b1919192bu64,
    0x082b080808080808u64,
    0x082b08080808082bu64,
    0x082b080808081919u64,
    0x082b080808082b08u64,
    0x082b080808190819u64,
    0x082b080808191908u64,
    0x082b08080819192bu64,
    0x082b080808192b19u64,
    0x082b0808082b0808u64,
    0x082b0808082b1919u64,
    0x082b0808082b2b2bu64,
    0x082b080819080819u64,
    0x082b080819081908u64,
    0x082b080819190808u64,
    0x082b08081919082bu64,
    0x082b080819191919u64,
    0x082b0808192b1908u64,
    0x082b08082b080808u64,
    0x082b08082b082b2bu64,
    0x082b08082b191908u64,
    0x082b08082b2b2b2bu64,
    0x082b081908080819u64,
    0x082b081908081908u64,
    0x082b081908190808u64,
    0x082b08190819082bu64,
    0x082b081908191919u64,
    0x082b0819082b0819u64,
    0x082b081919080808u64,
    0x082b08191908082bu64,
    0x082b081919081919u64,
    0x082b081919190819u64,
    0x082b081919191908u64,
    0x082b0819192b0808u64,
    0x082b08192b080819u64,
    0x082b08192b081908u64,
    0x082b08192b190808u64,
    0x082b082b08080808u64,
    0x082b082b08082b2bu64,
    0x082b082b082b082bu64,
    0x082b082b082b2b08u64,
    0x082b082b082b2b2bu64,
    0x082b082b19081908u64,
    0x082b082b19190808u64,
    0x082b082b2b082b08u64,
    0x082b082b2b082b2bu64,
    0x082b082b2b2b2b08u64,
    0x082b190808080819u64,
    0x082b190808081908u64,
    0x082b19080808192bu64,
    0x082b190808082b19u64,
    0x082b190808190808u64,
    0x082b190808191919u64,
    0x082b190808192b08u64,
    0x082b1908082b0819u64,
    0x082b1908082b1908u64,
    0x082b190819080808u64,
    0x082b19081908082bu64,
    0x082b190819081919u64,
    0x082b190819082b08u64,
    0x082b190819190819u64,
    0x082b190819191908u64,
    0x082b1908192b0808u64,
    0x082b19082b080819u64,
    0x082b19082b081908u64,
    0x082b19082b190808u64,
    0x082b191908080808u64,
    0x082b191908081919u64,
    0x082b191908082b08u64,
    0x082b191908190819u64,
    0x082b191908191908u64,
    0x082b1919082b0808u64,
    0x082b191919080819u64,
    0x082b191919081908u64,
    0x082b191919190808u64,
    0x082b1919192b192bu64,
    0x082b19192b080808u64,
    0x082b192b08080819u64,
    0x082b192b08081908u64,
    0x082b192b08190808u64,
    0x082b192b19080808u64,
    0x082b192b19192b19u64,
    0x082b2b0808080808u64,
    0x082b2b0808081919u64,
    0x082b2b0808190819u64,
    0x082b2b0808191908u64,
    0x082b2b0819080819u64,
    0x082b2b0819081908u64,
    0x082b2b0819190808u64,
    0x082b2b082b082b2bu64,
    0x082b2b082b2b2b2bu64,
    0x082b2b1908080819u64,
    0x082b2b1908081908u64,
    0x082b2b1908190808u64,
    0x082b2b192b191919u64,
    0x082b2b2b08082b2bu64,
    0x082b2b2b082b082bu64,
    0x082b2b2b192b1908u64,
    0x082b2b2b2b082b08u64,
    0x082b2b2b2b082b2bu64,
    0x1908080808080819u64,
    0x1908080808081908u64,
    0x190808080808192bu64,
    0x1908080808082b19u64,
    0x1908080808190808u64,
    0x190808080819082bu64,
    0x1908080808191919u64,
    0x1908080808192b08u64,
    0x1908080808192b2bu64,
    0x19080808082b0819u64,
    0x19080808082b1908u64,
    0x19080808082b192bu64,
    0x1908080819080808u64,
    0x190808081908082bu64,
    0x1908080819081919u64,
    0x1908080819082b08u64,
    0x1908080819082b2bu64,
    0x1908080819190819u64,
    0x1908080819191908u64,
    0x190808081919192bu64,
    0x1908080819192b19u64,
    0x19080808192b0808u64,
    0x19080808192b082bu64,
    0x19080808192b1919u64,
    0x190808082b080819u64,
    0x190808082b081908u64,
    0x190808082b190808u64,
    0x190808082b191919u64,
    0x190808082b192b08u64,
    0x190808082b2b0819u64,
    0x190808082b2b1908u64,
    0x1908081908080808u64,
    0x190808190808082bu64,
    0x1908081908081919u64,
    0x1908081908082b08u64,
    0x1908081908190819u64,
    0x1908081908191908u64,
    0x190808190819192bu64,
    0x1908081908192b19u64,
    0x19080819082b0808u64,
    0x19080819082b082bu64,
    0x19080819082b1919u64,
    0x1908081919080819u64,
    0x1908081919081908u64,
    0x190808191908192bu64,
    0x1908081919082b19u64,
    0x1908081919190808u64,
    0x190808191919082bu64,
    0x1908081919191919u64,
    0x1908081919192b08u64,
    0x19080819192b0819u64,
    0x19080819192b1908u64,
    0x190808192b080808u64,
    0x190808192b08082bu64,
    0x190808192b081919u64,
    0x190808192b082b08u64,
    0x190808192b190819u64,
    0x190808192b191908u64,
    0x190808192b2b0808u64,
    0x1908082b08080819u64,
    0x1908082b08081908u64,
    0x1908082b08190808u64,
    0x1908082b0819082bu64,
    0x1908082b08191919u64,
    0x1908082b08192b08u64,
    0x1908082b082b1908u64,
    0x1908082b19080808u64,
    0x1908082b19081919u64,
    0x1908082b19082b08u64,
    0x1908082b19190819u64,
    0x1908082b19191908u64,
    0x1908082b192b0808u64,
    0x1908082b2b080819u64,
    0x1908082b2b081908u64,
    0x1908190808080808u64,
    0x190819080808082bu64,
    0x1908190808081919u64,
    0x1908190808082b08u64,
    0x1908190808082b2bu64,
    0x1908190808190819u64,
    0x1908190808191908u64,
    0x190819080819192bu64,
    0x1908190808192b19u64,
    0x19081908082b0808u64,
    0x19081908082b082bu64,
    0x19081908082b1919u64,
    0x19081908082b2b08u64,
    0x1908190819080819u64,
    0x1908190819081908u64,
    0x190819081908192bu64,
    0x1908190819082b19u64,
    0x1908190819190808u64,
    0x190819081919082bu64,
    0x1908190819191919u64,
    0x1908190819192b08u64,
    0x19081908192b0819u64,
    0x19081908192b1908u64,
    0x190819082b080808u64,
    0x190819082b08082bu64,
    0x190819082b081919u64,
    0x190819082b082b08u64,
    0x190819082b190819u64,
    0x190819082b191908u64,
    0x190819082b2b0808u64,
    0x1908191908080819u64,
    0x1908191908081908u64,
    0x190819190808192bu64,
    0x1908191908082b19u64,
    0x1908191908190808u64,
    0x190819190819082bu64,
    0x1908191908191919u64,
    0x1908191908192b08u64,
    0x19081919082b0819u64,
    0x19081919082b1908u64,
    0x1908191919080808u64,
    0x190819191908082bu64,
    0x1908191919081919u64,
    0x1908191919082b08u64,
    0x1908191919190819u64,
    0x1908191919191908u64,
    0x19081919192b0808u64,
    0x19081919192b2b2bu64,
    0x190819192b080819u64,
    0x190819192b081908u64,
    0x190819192b190808u64,
    0x1908192b08080808u64,
    0x1908192b0808082bu64,
    0x1908192b08081919u64,
    0x1908192b08082b08u64,
    0x1908192b08190819u64,
    0x1908192b08191908u64,
    0x1908192b082b0808u64,
    0x1908192b19080819u64,
    0x1908192b19081908u64,
    0x1908192b19190808u64,
    0x1908192b2b080808u64,
    0x1908192b2b2b1919u64,
    0x19082b0808080819u64,
    0x19082b0808081908u64,
    0x19082b0808082b19u64,
    0x19082b0808190808u64,
    0x19082b080819082bu64,
    0x19082b0808191919u64,
    0x19082b0808192b08u64,
    0x19082b08082b0819u64,
    0x19082b08082b1908u64,
    0x19082b0819080808u64,
    0x19082b081908082bu64,
    0x19082b0819081919u64,
    0x19082b0819082b08u64,
    0x19082b0819190819u64,
    0x19082b0819191908u64,
    0x19082b08192b0808u64,
    0x19082b082b081908u64,
    0x19082b082b190808u64,
    0x19082b1908080808u64,
    0x19082b190808082bu64,
    0x19082b1908081919u64,
    0x19082b1908082b08u64,
    0x19082b1908190819u64,
    0x19082b1908191908u64,
    0x19082b19082b0808u64,
    0x19082b1919080819u64,
    0x19082b1919081908u64,
    0x19082b1919190808u64,
    0x19082b192b080808u64,
    0x19082b192b19192bu64,
    0x19082b2b08080819u64,
    0x19082b2b08081908u64,
    0x19082b2b08190808u64,
    0x19082b2b19080808u64,
    0x1919080808080808u64,
    0x191908080808082bu64,
    0x1919080808081919u64,
    0x1919080808082b08u64,
    0x1919080808190819u64,
    0x1919080808191908u64,
    0x191908080819192bu64,
    0x1919080808192b19u64,
    0x19190808082b0808u64,
    0x19190808082b082bu64,
    0x19190808082b1919u64,
    0x19190808082b2b08u64,
    0x1919080819080819u64,
    0x1919080819081908u64,
    0x191908081908192bu64,
    0x1919080819082b19u64,
    0x1919080819190808u64,
    0x191908081919082bu64,
    0x1919080819191919u64,
    0x1919080819192b08u64,
    0x19190808192b0819u64,
    0x19190808192b1908u64,
    0x191908082b080808u64,
    0x191908082b08082bu64,
    0x191908082b081919u64,
    0x191908082b082b08u64,
    0x191908082b190819u64,
    0x191908082b191908u64,
    0x1919081908080819u64,
    0x1919081908081908u64,
    0x191908190808192bu64,
    0x1919081908082b19u64,
    0x1919081908190808u64,
    0x191908190819082bu64,
    0x1919081908191919u64,
    0x1919081908192b08u64,
    0x19190819082b0819u64,
    0x19190819082b1908u64,
    0x1919081919080808u64,
    0x191908191908082bu64,
    0x1919081919081919u64,
    0x1919081919082b08u64,
    0x1919081919190819u64,
    0x1919081919191908u64,
    0x19190819192b0808u64,
    0x191908192b080819u64,
    0x191908192b081908u64,
    0x191908192b190808u64,
    0x1919082b08080808u64,
    0x1919082b08081919u64,
    0x1919082b08082b08u64,
    0x1919082b08190819u64,
    0x1919082b08191908u64,
    0x1919082b082b0808u64,
    0x1919082b19080819u64,
    0x1919082b19081908u64,
    0x1919082b19190808u64,
    0x1919082b192b2b19u64,
    0x1919082b2b080808u64,
    0x1919190808080819u64,
    0x1919190808081908u64,
    0x191919080808192bu64,
    0x1919190808082b19u64,
    0x1919190808190808u64,
    0x191919080819082bu64,
    0x1919190808191919u64,
    0x1919190808192b08u64,
    0x19191908082b0819u64,
    0x19191908082b1908u64,
    0x1919190819080808u64,
    0x191919081908082bu64,
    0x1919190819081919u64,
    0x1919190819082b08u64,
    0x1919190819190819u64,
    0x1919190819191908u64,
    0x19191908192b0808u64,
    0x191919082b080819u64,
    0x191919082b081908u64,
    0x191919082b190808u64,
    0x1919191908080808u64,
    0x191919190808082bu64,
    0x1919191908081919u64,
    0x1919191908082b08u64,
    0x1919191908190819u64,
    0x1919191908191908u64,
    0x19191919082b0808u64,
    0x1919191919080819u64,
    0x1919191919081908u64,
    0x1919191919190808u64,
    0x191919192b080808u64,
    0x1919192b08080819u64,
    0x1919192b08081908u64,
    0x1919192b08190808u64,
    0x1919192b082b192bu64,
    0x1919192b19080808u64,
    0x19192b0808080808u64,
    0x19192b080808082bu64,
    0x19192b0808081919u64,
    0x19192b0808082b08u64,
    0x19192b0808190819u64,
    0x19192b0808191908u64,
    0x19192b08082b0808u64,
    0x19192b0819080819u64,
    0x19192b0819081908u64,
    0x19192b0819190808u64,
    0x19192b0819192b2bu64,
    0x19192b082b080808u64,
    0x19192b1908080819u64,
    0x19192b1908081908u64,
    0x19192b1908190808u64,
    0x19192b1919080808u64,
    0x19192b2b08080808u64,
    0x19192b2b08192b19u64,
    0x19192b2b2b081919u64,
    0x19192b2b2b2b2b08u64,
    0x192b080808080819u64,
    0x192b080808081908u64,
    0x192b08080808192bu64,
    0x192b080808190808u64,
    0x192b08080819082bu64,
    0x192b080808191919u64,
    0x192b080808192b08u64,
    0x192b0808082b0819u64,
    0x192b0808082b1908u64,
    0x192b080819080808u64,
    0x192b080819081919u64,
    0x192b080819082b08u64,
    0x192b080819190819u64,
    0x192b080819191908u64,
    0x192b0808192b0808u64,
    0x192b08082b081908u64,
    0x192b08082b190808u64,
    0x192b081908080808u64,
    0x192b08190808082bu64,
    0x192b081908081919u64,
    0x192b081908082b08u64,
    0x192b081908190819u64,
    0x192b081908191908u64,
    0x192b0819082b0808u64,
    0x192b081919080819u64,
    0x192b081919081908u64,
    0x192b081919190808u64,
    0x192b08192b080808u64,
    0x192b08192b192b19u64,
    0x192b082b08081908u64,
    0x192b082b08190808u64,
    0x192b082b19080808u64,
    0x192b082b1919192bu64,
    0x192b082b2b2b0819u64,
    0x192b190808080808u64,
    0x192b190808081919u64,
    0x192b190808082b08u64,
    0x192b190808190819u64,
    0x192b190808191908u64,
    0x192b1908082b0808u64,
    0x192b190819080819u64,
    0x192b190819081908u64,
    0x192b190819190808u64,
    0x192b19082b080808u64,
    0x192b191908080819u64,
    0x192b191908081908u64,
    0x192b191908190808u64,
    0x192b191919080808u64,
    0x192b191919082b2bu64,
    0x192b1919192b2b08u64,
    0x192b19192b19082bu64,
    0x192b192b08080808u64,
    0x192b192b2b191908u64,
    0x192b2b0808080819u64,
    0x192b2b0808081908u64,
    0x192b2b0808190808u64,
    0x192b2b08192b1919u64,
    0x192b2b082b192b08u64,
    0x192b2b1908080808u64,
    0x192b2b19082b2b2bu64,
    0x192b2b2b1908082bu64,
    0x192b2b2b2b2b0819u64,
    0x2b08080808080808u64,
    0x2b0808080808082bu64,
    0x2b08080808081919u64,
    0x2b08080808082b08u64,
    0x2b08080808190819u64,
    0x2b08080808191908u64,
    0x2b08080808192b19u64,
    0x2b080808082b0808u64,
    0x2b080808082b1919u64,
    0x2b08080819080819u64,
    0x2b08080819081908u64,
    0x2b08080819190808u64,
    0x2b0808081919082bu64,
    0x2b08080819191919u64,
    0x2b08080819192b08u64,
    0x2b080808192b0819u64,
    0x2b0808082b080808u64,
    0x2b0808082b081919u64,
    0x2b0808082b190819u64,
    0x2b0808082b191908u64,
    0x2b08081908080819u64,
    0x2b08081908081908u64,
    0x2b08081908082b19u64,
    0x2b08081908190808u64,
    0x2b0808190819082bu64,
    0x2b08081908191919u64,
    0x2b08081908192b08u64,
    0x2b080819082b0819u64,
    0x2b080819082b1908u64,
    0x2b08081919080808u64,
    0x2b0808191908082bu64,
    0x2b08081919081919u64,
    0x2b08081919082b08u64,
    0x2b08081919190819u64,
    0x2b08081919191908u64,
    0x2b0808192b080819u64,
    0x2b0808192b081908u64,
    0x2b0808192b190808u64,
    0x2b0808192b2b2b19u64,
    0x2b08082b08080808u64,
    0x2b08082b08081919u64,
    0x2b08082b08082b2bu64,
    0x2b08082b08190819u64,
    0x2b08082b08191908u64,
    0x2b08082b19080819u64,
    0x2b08082b19081908u64,
    0x2b08082b19190808u64,
    0x2b08190808080819u64,
    0x2b08190808081908u64,
    0x2b0819080808192bu64,
    0x2b08190808082b19u64,
    0x2b08190808190808u64,
    0x2b0819080819082bu64,
    0x2b08190808191919u64,
    0x2b08190808192b08u64,
    0x2b081908082b0819u64,
    0x2b08190819080808u64,
    0x2b0819081908082bu64,
    0x2b08190819081919u64,
    0x2b08190819082b08u64,
    0x2b08190819190819u64,
    0x2b08190819191908u64,
    0x2b081908192b0808u64,
    0x2b0819082b080819u64,
    0x2b0819082b081908u64,
    0x2b0819082b190808u64,
    0x2b08191908080808u64,
    0x2b0819190808082bu64,
    0x2b08191908081919u64,
    0x2b08191908082b08u64,
    0x2b08191908190819u64,
    0x2b08191908191908u64,
    0x2b081919082b0808u64,
    0x2b08191919080819u64,
    0x2b08191919081908u64,
    0x2b08191919190808u64,
    0x2b0819192b080808u64,
    0x2b0819192b082b2bu64,
    0x2b08192b08080819u64,
    0x2b08192b08081908u64,
    0x2b08192b08190808u64,
    0x2b08192b082b2b19u64,
    0x2b08192b19080808u64,
    0x2b082b0808080808u64,
    0x2b082b0808081919u64,
    0x2b082b0808190819u64,
    0x2b082b0808191908u64,
    0x2b082b0819080819u64,
    0x2b082b0819081908u64,
    0x2b082b0819190808u64,
    0x2b082b082b2b082bu64,
    0x2b082b1908080819u64,
    0x2b082b1908081908u64,
    0x2b082b1919080808u64,
    0x2b082b19192b1919u64,
    0x2b082b2b082b082bu64,
    0x2b082b2b19192b08u64,
    0x2b082b2b19192b2bu64,
    0x2b082b2b2b08082bu64,
    0x2b082b2b2b2b082bu64,
    0x2b19080808080819u64,
    0x2b19080808081908u64,
    0x2b19080808082b19u64,
    0x2b19080808190808u64,
    0x2b1908080819082bu64,
    0x2b19080808191919u64,
    0x2b19080808192b08u64,
    0x2b190808082b1908u64,
    0x2b19080819080808u64,
    0x2b1908081908082bu64,
    0x2b19080819081919u64,
    0x2b19080819082b08u64,
    0x2b19080819190819u64,
    0x2b19080819191908u64,
    0x2b190808192b0808u64,
    0x2b1908082b080819u64,
    0x2b1908082b081908u64,
    0x2b1908082b190808u64,
    0x2b19081908080808u64,
    0x2b19081908081919u64,
    0x2b19081908190819u64,
    0x2b19081908191908u64,
    0x2b19081919080819u64,
    0x2b19081919081908u64,
    0x2b19081919190808u64,
    0x2b19081919192b2bu64,
    0x2b19082b08080819u64,
    0x2b19082b08081908u64,
    0x2b19082b08190808u64,
    0x2b19082b19080808u64,
    0x2b19082b2b2b192bu64,
    0x2b19190808080808u64,
    0x2b1919080808082bu64,
    0x2b19190808081919u64,
    0x2b19190808082b08u64,
    0x2b19190808190819u64,
    0x2b19190808191908u64,
    0x2b191908082b0808u64,
    0x2b19190819080819u64,
    0x2b19190819081908u64,
    0x2b19190819190808u64,
    0x2b1919082b080808u64,
    0x2b1919082b19192bu64,
    0x2b19191908080819u64,
    0x2b19191908081908u64,
    0x2b19191908190808u64,
    0x2b19191919080808u64,
    0x2b1919192b192b08u64,
    0x2b1919192b2b0819u64,
    0x2b19192b08080808u64,
    0x2b19192b1908192bu64,
    0x2b19192b192b1908u64,
    0x2b192b0808080819u64,
    0x2b192b0808081908u64,
    0x2b192b0808190808u64,
    0x2b192b08082b192bu64,
    0x2b192b0819080808u64,
    0x2b192b082b2b2b19u64,
    0x2b192b1908080808u64,
    0x2b192b1919082b19u64,
    0x2b192b191919082bu64,
    0x2b192b2b2b190808u64,
    0x2b2b080808080808u64,
    0x2b2b080808081919u64,
    0x2b2b080808082b2bu64,
    0x2b2b080808191908u64,
    0x2b2b0808082b082bu64,
    0x2b2b0808082b2b2bu64,
    0x2b2b080819080819u64,
    0x2b2b080819081908u64,
    0x2b2b080819190808u64,
    0x2b2b08082b2b082bu64,
    0x2b2b08082b2b2b2bu64,
    0x2b2b081919080808u64,
    0x2b2b0819192b1919u64,
    0x2b2b082b0808082bu64,
    0x2b2b082b08082b2bu64,
    0x2b2b082b082b082bu64,
    0x2b2b082b082b2b08u64,
    0x2b2b082b082b2b2bu64,
    0x2b2b082b2b08082bu64,
    0x2b2b082b2b082b08u64,
    0x2b2b082b2b082b2bu64,
    0x2b2b082b2b2b2b08u64,
    0x2b2b190808080819u64,
    0x2b2b190808081908u64,
    0x2b2b190808190808u64,
    0x2b2b190819080808u64,
    0x2b2b19082b082b19u64,
    0x2b2b19082b2b1908u64,
    0x2b2b191908080808u64,
    0x2b2b191908192b19u64,
    0x2b2b192b19190819u64,
    0x2b2b2b0808082b2bu64,
    0x2b2b2b08082b2b08u64,
    0x2b2b2b082b2b082bu64,
    0x2b2b2b1919191908u64,
    0x2b2b2b192b08192bu64,
    0x2b2b2b2b08082b08u64,
    0x2b2b2b2b08082b2bu64,
    0x2b2b2b2b082b0808u64,
    0x2b2b2b2b082b082bu64,
    0x2b2b2b2b082b2b08u64,
    0x2b2b2b2b2b082b08u64,
    0x2b2b2b2b2b2b2b2bu64,
];
static IQ3XXS_GRID: [u32; 256] = [
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414, 0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c,
    0x040c041c, 0x040c0c04, 0x040c0c14, 0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404, 0x04140414, 0x04140424,
    0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e, 0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14,
    0x041c142c, 0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c, 0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c,
    0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34, 0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c, 0x0c041c04,
    0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c, 0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14,
    0x0c14140c, 0x0c141c04, 0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c, 0x0c24042c, 0x0c242c04, 0x0c2c1404,
    0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414, 0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c, 0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404,
    0x14140414, 0x14140c0c, 0x14140c3e, 0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24, 0x141c3e04, 0x141c3e24,
    0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24, 0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14,
    0x1c04140c, 0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c, 0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c,
    0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14, 0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414, 0x1c2c2c2c,
    0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e, 0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404,
    0x24141c3e, 0x24142404, 0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c, 0x242c241c, 0x242c3e04, 0x243e042c,
    0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c, 0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c, 0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424,
    0x34042434, 0x34043424, 0x340c140c, 0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14, 0x34341c1c, 0x343e041c,
    0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14, 0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404,
    0x3e1c0c2c, 0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
];
static IQ3S_GRID: [u32; 512] = [
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305, 0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b,
    0x01010707, 0x01010901, 0x01010905, 0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09, 0x01010f0f, 0x01030101,
    0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b, 0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03,
    0x01030d0b, 0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d, 0x01050503, 0x0105050b, 0x01050701, 0x01050709,
    0x01050905, 0x0105090b, 0x0105090f, 0x01050b03, 0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505, 0x01070703,
    0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03, 0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509,
    0x01090705, 0x01090901, 0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d, 0x010b0707, 0x010b0903, 0x010b090b,
    0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303, 0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105, 0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b,
    0x0301030f, 0x03010501, 0x03010505, 0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101, 0x03030103, 0x03030107,
    0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707, 0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305,
    0x0305030b, 0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01, 0x03050f05, 0x03070103, 0x03070109, 0x0307010f,
    0x03070301, 0x03070307, 0x03070503, 0x0307050f, 0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305, 0x03090309,
    0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103, 0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03,
    0x030d0501, 0x030d0509, 0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503, 0x030f070b, 0x030f0903, 0x030f0d05,
    0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b, 0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f, 0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105,
    0x05030301, 0x05030307, 0x0503030f, 0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109, 0x0505010f, 0x05050503,
    0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f, 0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505,
    0x05070509, 0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501, 0x05090507, 0x05090705, 0x0509070b, 0x05090903,
    0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303, 0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f, 0x050d0503,
    0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907, 0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f,
    0x07010505, 0x07010703, 0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03, 0x07030103, 0x07030107, 0x0703010b,
    0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01, 0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903, 0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107,
    0x07090303, 0x0709030d, 0x07090505, 0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b, 0x070b0705, 0x070b0909,
    0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107, 0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501,
    0x09010509, 0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303, 0x09030307, 0x09030505, 0x09030701, 0x0903070b,
    0x09030907, 0x09030b03, 0x09030b0b, 0x09050103, 0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05, 0x09050f01,
    0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b, 0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03,
    0x090b010b, 0x090b010f, 0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701, 0x090f0907, 0x090f0b03, 0x0b010105,
    0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909, 0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d, 0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f,
    0x0b070909, 0x0b070b03, 0x0b070d0b, 0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d, 0x0b0b0b03, 0x0b0b0b07,
    0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307, 0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f,
    0x0d030d09, 0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309, 0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907,
    0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709, 0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f, 0x0f010501,
    0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303, 0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301,
    0x0f05030d, 0x0f050503, 0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b, 0x0f090307, 0x0f090501, 0x0f090b01,
    0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
];
static KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
static IQ1S_GRID: [u64; 2048] = [
    0xffffffffffffffffu64,
    0xffffffffffffff01u64,
    0xffffffffffff0000u64,
    0xffffffffffff01ffu64,
    0xffffffffffff0101u64,
    0xffffffffff00ff00u64,
    0xffffffffff000000u64,
    0xffffffffff01ffffu64,
    0xffffffffff01ff01u64,
    0xffffffffff0101ffu64,
    0xffffffffff010101u64,
    0xffffffff00ff0000u64,
    0xffffffff0000ff00u64,
    0xffffffff000000ffu64,
    0xffffffff00000001u64,
    0xffffffff00010000u64,
    0xffffffff01ffffffu64,
    0xffffffff01ffff01u64,
    0xffffffff01ff01ffu64,
    0xffffffff01ff0101u64,
    0xffffffff01000000u64,
    0xffffffff0101ffffu64,
    0xffffffff0101ff01u64,
    0xffffffff010101ffu64,
    0xffffffff01010101u64,
    0xffffff00ffff00ffu64,
    0xffffff00ffff0000u64,
    0xffffff00ff00ff00u64,
    0xffffff00ff0000ffu64,
    0xffffff00ff000001u64,
    0xffffff00ff000100u64,
    0xffffff00ff000101u64,
    0xffffff00ff010000u64,
    0xffffff0000ffff00u64,
    0xffffff0000ff0001u64,
    0xffffff0000ff0100u64,
    0xffffff000000ff01u64,
    0xffffff0000000000u64,
    0xffffff0000000101u64,
    0xffffff000001ff00u64,
    0xffffff00000100ffu64,
    0xffffff0000010001u64,
    0xffffff00000101ffu64,
    0xffffff0001ff0000u64,
    0xffffff000100ff00u64,
    0xffffff00010000ffu64,
    0xffffff0001000001u64,
    0xffffff0001010000u64,
    0xffffff01ffffffffu64,
    0xffffff01ffffff01u64,
    0xffffff01ffff01ffu64,
    0xffffff01ffff0101u64,
    0xffffff01ff000000u64,
    0xffffff01ff01ffffu64,
    0xffffff01ff01ff01u64,
    0xffffff01ff0101ffu64,
    0xffffff01ff010101u64,
    0xffffff0100ff0000u64,
    0xffffff010000ff00u64,
    0xffffff0100000100u64,
    0xffffff01000100ffu64,
    0xffffff0100010100u64,
    0xffffff0101ffffffu64,
    0xffffff0101ffff01u64,
    0xffffff0101ff01ffu64,
    0xffffff0101ff0101u64,
    0xffffff010100ff00u64,
    0xffffff0101000000u64,
    0xffffff0101000100u64,
    0xffffff010101ffffu64,
    0xffffff010101ff01u64,
    0xffffff01010101ffu64,
    0xffffff0101010101u64,
    0xffff00ffff00ff00u64,
    0xffff00ffff0000ffu64,
    0xffff00ffff000001u64,
    0xffff00ffff010000u64,
    0xffff00ff00ffff00u64,
    0xffff00ff00ff0100u64,
    0xffff00ff00000000u64,
    0xffff00ff00000101u64,
    0xffff00ff000100ffu64,
    0xffff00ff00010000u64,
    0xffff00ff0100ff00u64,
    0xffff00ff01000100u64,
    0xffff00ff01010000u64,
    0xffff0000ffffff00u64,
    0xffff0000ffff00ffu64,
    0xffff0000ffff0000u64,
    0xffff0000ffff0001u64,
    0xffff0000ff000000u64,
    0xffff0000ff0001ffu64,
    0xffff0000ff000101u64,
    0xffff0000ff010100u64,
    0xffff000000ffffffu64,
    0xffff000000ff0000u64,
    0xffff000000ff0101u64,
    0xffff00000000ffffu64,
    0xffff00000000ff00u64,
    0xffff0000000000ffu64,
    0xffff000000000000u64,
    0xffff000000000001u64,
    0xffff000000000100u64,
    0xffff00000001ffffu64,
    0xffff00000001ff01u64,
    0xffff000000010000u64,
    0xffff0000000101ffu64,
    0xffff000000010101u64,
    0xffff000001ffff00u64,
    0xffff00000100ff00u64,
    0xffff000001000000u64,
    0xffff0000010001ffu64,
    0xffff000001000101u64,
    0xffff00000101ff00u64,
    0xffff0000010100ffu64,
    0xffff000001010000u64,
    0xffff000001010001u64,
    0xffff000001010100u64,
    0xffff0001ff0000ffu64,
    0xffff0001ff000100u64,
    0xffff000100ffff00u64,
    0xffff000100ff00ffu64,
    0xffff00010000ffffu64,
    0xffff00010000ff01u64,
    0xffff000100000000u64,
    0xffff0001000001ffu64,
    0xffff00010001ffffu64,
    0xffff00010001ff00u64,
    0xffff000100010001u64,
    0xffff000100010100u64,
    0xffff000101ff0000u64,
    0xffff00010100ff00u64,
    0xffff0001010000ffu64,
    0xffff000101000100u64,
    0xffff01ffffffffffu64,
    0xffff01ffffffff01u64,
    0xffff01ffffff01ffu64,
    0xffff01ffffff0101u64,
    0xffff01ffff000000u64,
    0xffff01ffff01ffffu64,
    0xffff01ffff01ff01u64,
    0xffff01ffff0101ffu64,
    0xffff01ffff010101u64,
    0xffff01ff00ff0000u64,
    0xffff01ff0000ff00u64,
    0xffff01ff00000001u64,
    0xffff01ff00010000u64,
    0xffff01ff01ffffffu64,
    0xffff01ff01ffff01u64,
    0xffff01ff01ff01ffu64,
    0xffff01ff01ff0101u64,
    0xffff01ff01000000u64,
    0xffff01ff0101ffffu64,
    0xffff01ff0101ff01u64,
    0xffff01ff010101ffu64,
    0xffff01ff01010101u64,
    0xffff0100ffff0000u64,
    0xffff0100ff00ff00u64,
    0xffff0100ff0000ffu64,
    0xffff0100ff000100u64,
    0xffff0100ff0100ffu64,
    0xffff0100ff010000u64,
    0xffff010000ffff00u64,
    0xffff01000000ffffu64,
    0xffff01000000ff00u64,
    0xffff010000000000u64,
    0xffff01000001ff00u64,
    0xffff0100000100ffu64,
    0xffff010000010100u64,
    0xffff01000100ff00u64,
    0xffff0100010000ffu64,
    0xffff010001000001u64,
    0xffff010001000100u64,
    0xffff010001010000u64,
    0xffff0101ffffffffu64,
    0xffff0101ffffff01u64,
    0xffff0101ffff01ffu64,
    0xffff0101ffff0101u64,
    0xffff0101ff000000u64,
    0xffff0101ff01ffffu64,
    0xffff0101ff01ff01u64,
    0xffff0101ff0101ffu64,
    0xffff0101ff010101u64,
    0xffff010100ff0000u64,
    0xffff01010000ff00u64,
    0xffff010100000100u64,
    0xffff01010001ff00u64,
    0xffff010100010000u64,
    0xffff010101ffffffu64,
    0xffff010101ffff01u64,
    0xffff010101ff0000u64,
    0xffff010101ff01ffu64,
    0xffff010101ff0101u64,
    0xffff010101000000u64,
    0xffff01010101ffffu64,
    0xffff01010101ff01u64,
    0xffff0101010101ffu64,
    0xffff010101010101u64,
    0xff00ffffff00ffffu64,
    0xff00ffffff00ff00u64,
    0xff00ffffff0000ffu64,
    0xff00ffffff000100u64,
    0xff00ffffff0100ffu64,
    0xff00ffffff010000u64,
    0xff00ffff00ffff00u64,
    0xff00ffff00ff00ffu64,
    0xff00ffff0000ffffu64,
    0xff00ffff00000000u64,
    0xff00ffff000001ffu64,
    0xff00ffff0001ff00u64,
    0xff00ffff000100ffu64,
    0xff00ffff00010000u64,
    0xff00ffff00010100u64,
    0xff00ffff0100ff00u64,
    0xff00ffff010000ffu64,
    0xff00ffff01000001u64,
    0xff00ffff0101ff00u64,
    0xff00ffff01010000u64,
    0xff00ff00ffffff00u64,
    0xff00ff00ffff00ffu64,
    0xff00ff00ffff0001u64,
    0xff00ff00ffff0100u64,
    0xff00ff00ff00ffffu64,
    0xff00ff00ff00ff01u64,
    0xff00ff00ff000000u64,
    0xff00ff00ff0001ffu64,
    0xff00ff00ff01ff00u64,
    0xff00ff00ff0100ffu64,
    0xff00ff00ff010100u64,
    0xff00ff0000ff0000u64,
    0xff00ff0000ff0101u64,
    0xff00ff000000ffffu64,
    0xff00ff000000ff00u64,
    0xff00ff000000ff01u64,
    0xff00ff00000000ffu64,
    0xff00ff0000000000u64,
    0xff00ff0000000001u64,
    0xff00ff0000000100u64,
    0xff00ff000001ffffu64,
    0xff00ff0000010000u64,
    0xff00ff0001ff00ffu64,
    0xff00ff000100ff01u64,
    0xff00ff0001000000u64,
    0xff00ff000101ff00u64,
    0xff00ff00010100ffu64,
    0xff00ff01ff00ff00u64,
    0xff00ff01ff0000ffu64,
    0xff00ff01ff000001u64,
    0xff00ff01ff010000u64,
    0xff00ff0100ffffffu64,
    0xff00ff0100ff0001u64,
    0xff00ff0100ff0100u64,
    0xff00ff010000ff01u64,
    0xff00ff0100000000u64,
    0xff00ff01000001ffu64,
    0xff00ff0100000101u64,
    0xff00ff01000100ffu64,
    0xff00ff0100010001u64,
    0xff00ff0101ff0000u64,
    0xff00ff010100ff00u64,
    0xff00ff01010000ffu64,
    0xff00ff0101000001u64,
    0xff00ff0101010000u64,
    0xff0000ffffffff00u64,
    0xff0000ffffff0001u64,
    0xff0000ffffff0100u64,
    0xff0000ffff0000ffu64,
    0xff0000ffff000000u64,
    0xff0000ffff0001ffu64,
    0xff0000ffff000100u64,
    0xff0000ffff01ff00u64,
    0xff0000ffff010001u64,
    0xff0000ff00ffff00u64,
    0xff0000ff00ff0000u64,
    0xff0000ff00ff0001u64,
    0xff0000ff00ff01ffu64,
    0xff0000ff00ff0101u64,
    0xff0000ff0000ff00u64,
    0xff0000ff000000ffu64,
    0xff0000ff00000000u64,
    0xff0000ff00000001u64,
    0xff0000ff00000100u64,
    0xff0000ff0001ff01u64,
    0xff0000ff00010000u64,
    0xff0000ff000101ffu64,
    0xff0000ff01ff00ffu64,
    0xff0000ff01ff0100u64,
    0xff0000ff0100ffffu64,
    0xff0000ff010000ffu64,
    0xff0000ff01000000u64,
    0xff0000ff010001ffu64,
    0xff0000ff01000100u64,
    0xff0000ff01000101u64,
    0xff0000ff0101ff00u64,
    0xff0000ff010100ffu64,
    0xff0000ff01010000u64,
    0xff0000ff01010100u64,
    0xff000000ffffff01u64,
    0xff000000ffff0000u64,
    0xff000000ffff0101u64,
    0xff000000ff00ff00u64,
    0xff000000ff0000ffu64,
    0xff000000ff000000u64,
    0xff000000ff000001u64,
    0xff000000ff000100u64,
    0xff000000ff01ffffu64,
    0xff000000ff01ff01u64,
    0xff000000ff010000u64,
    0xff000000ff0101ffu64,
    0xff000000ff010101u64,
    0xff00000000ffff00u64,
    0xff00000000ff00ffu64,
    0xff00000000ff0000u64,
    0xff00000000ff0001u64,
    0xff0000000000ff00u64,
    0xff0000000000ff01u64,
    0xff000000000000ffu64,
    0xff00000000000000u64,
    0xff00000000000001u64,
    0xff00000000000100u64,
    0xff00000000000101u64,
    0xff0000000001ff00u64,
    0xff000000000100ffu64,
    0xff00000000010000u64,
    0xff00000000010001u64,
    0xff00000000010100u64,
    0xff00000001ffffffu64,
    0xff00000001ffff01u64,
    0xff00000001ff00ffu64,
    0xff00000001ff0000u64,
    0xff00000001ff01ffu64,
    0xff00000001ff0101u64,
    0xff0000000100ffffu64,
    0xff0000000100ff00u64,
    0xff000000010000ffu64,
    0xff00000001000000u64,
    0xff00000001000001u64,
    0xff00000001000100u64,
    0xff00000001000101u64,
    0xff0000000101ffffu64,
    0xff0000000101ff01u64,
    0xff00000001010000u64,
    0xff000001ffffff00u64,
    0xff000001ffff00ffu64,
    0xff000001ffff0000u64,
    0xff000001ffff0001u64,
    0xff000001ff000000u64,
    0xff000001ff000001u64,
    0xff000001ff0001ffu64,
    0xff000001ff000101u64,
    0xff000001ff01ff00u64,
    0xff000001ff010001u64,
    0xff00000100ffffffu64,
    0xff00000100ffff01u64,
    0xff00000100ff00ffu64,
    0xff00000100ff0000u64,
    0xff00000100ff01ffu64,
    0xff00000100ff0101u64,
    0xff0000010000ff00u64,
    0xff00000100000000u64,
    0xff00000100000001u64,
    0xff000001000001ffu64,
    0xff00000100000100u64,
    0xff0000010001ff00u64,
    0xff000001000100ffu64,
    0xff00000100010000u64,
    0xff000001000101ffu64,
    0xff00000100010100u64,
    0xff00000100010101u64,
    0xff00000101ff0001u64,
    0xff00000101ff0101u64,
    0xff0000010100ff01u64,
    0xff00000101000000u64,
    0xff000001010100ffu64,
    0xff00000101010100u64,
    0xff0001ffff00ff00u64,
    0xff0001ffff000001u64,
    0xff0001ffff010000u64,
    0xff0001ff00ffff00u64,
    0xff0001ff00ff00ffu64,
    0xff0001ff00ff0001u64,
    0xff0001ff00ff0100u64,
    0xff0001ff0000ffffu64,
    0xff0001ff00000000u64,
    0xff0001ff000001ffu64,
    0xff0001ff00000101u64,
    0xff0001ff0001ffffu64,
    0xff0001ff0001ff00u64,
    0xff0001ff000100ffu64,
    0xff0001ff00010001u64,
    0xff0001ff00010100u64,
    0xff0001ff01ff0000u64,
    0xff0001ff0100ff00u64,
    0xff0001ff010000ffu64,
    0xff0001ff01010000u64,
    0xff000100ff00ffffu64,
    0xff000100ff00ff01u64,
    0xff000100ff000000u64,
    0xff000100ff000101u64,
    0xff000100ff01ff00u64,
    0xff000100ff010000u64,
    0xff00010000ffff01u64,
    0xff00010000ff00ffu64,
    0xff00010000ff0000u64,
    0xff00010000ff01ffu64,
    0xff0001000000ff00u64,
    0xff000100000000ffu64,
    0xff00010000000000u64,
    0xff00010000000001u64,
    0xff00010000000100u64,
    0xff00010000000101u64,
    0xff0001000001ffffu64,
    0xff00010000010000u64,
    0xff00010000010101u64,
    0xff00010001ff0100u64,
    0xff0001000100ff00u64,
    0xff0001000100ff01u64,
    0xff00010001000000u64,
    0xff000100010001ffu64,
    0xff0001000101ff00u64,
    0xff00010001010001u64,
    0xff00010001010100u64,
    0xff000101ffff0100u64,
    0xff000101ff000001u64,
    0xff000101ff0100ffu64,
    0xff000101ff010001u64,
    0xff00010100ff00ffu64,
    0xff00010100ff0001u64,
    0xff00010100ff0100u64,
    0xff0001010000ffffu64,
    0xff0001010000ff01u64,
    0xff00010100000000u64,
    0xff000101000001ffu64,
    0xff0001010001ff00u64,
    0xff00010100010001u64,
    0xff00010100010100u64,
    0xff00010101ff0000u64,
    0xff0001010100ff00u64,
    0xff00010101000001u64,
    0xff00010101000101u64,
    0xff01ffffffffffffu64,
    0xff01ffffffffff01u64,
    0xff01ffffffff01ffu64,
    0xff01ffffffff0101u64,
    0xff01ffffff000000u64,
    0xff01ffffff01ffffu64,
    0xff01ffffff01ff01u64,
    0xff01ffffff010000u64,
    0xff01ffffff0101ffu64,
    0xff01ffffff010101u64,
    0xff01ffff00ff0000u64,
    0xff01ffff0000ff00u64,
    0xff01ffff00000100u64,
    0xff01ffff0001ff00u64,
    0xff01ffff00010000u64,
    0xff01ffff01ffffffu64,
    0xff01ffff01ffff01u64,
    0xff01ffff01ff01ffu64,
    0xff01ffff01ff0101u64,
    0xff01ffff01000000u64,
    0xff01ffff0101ffffu64,
    0xff01ffff0101ff01u64,
    0xff01ffff01010000u64,
    0xff01ffff010101ffu64,
    0xff01ffff01010101u64,
    0xff01ff00ffff0000u64,
    0xff01ff00ff00ff00u64,
    0xff01ff00ff0000ffu64,
    0xff01ff00ff000100u64,
    0xff01ff00ff010000u64,
    0xff01ff0000ffff01u64,
    0xff01ff0000ff00ffu64,
    0xff01ff0000ff0100u64,
    0xff01ff0000000000u64,
    0xff01ff00000001ffu64,
    0xff01ff0000000101u64,
    0xff01ff000001ff00u64,
    0xff01ff00000100ffu64,
    0xff01ff0000010000u64,
    0xff01ff0000010001u64,
    0xff01ff0001ff0000u64,
    0xff01ff000100ffffu64,
    0xff01ff0001000001u64,
    0xff01ff0001000100u64,
    0xff01ff0001010000u64,
    0xff01ff01ffffff00u64,
    0xff01ff01ffff01ffu64,
    0xff01ff01ffff0101u64,
    0xff01ff01ff00ff00u64,
    0xff01ff01ff000000u64,
    0xff01ff01ff01ffffu64,
    0xff01ff01ff01ff01u64,
    0xff01ff01ff0101ffu64,
    0xff01ff01ff010101u64,
    0xff01ff0100ff0000u64,
    0xff01ff010000ff00u64,
    0xff01ff0100000001u64,
    0xff01ff0100000100u64,
    0xff01ff0100010000u64,
    0xff01ff0101ffff00u64,
    0xff01ff0101ff01ffu64,
    0xff01ff0101ff0101u64,
    0xff01ff010100ff00u64,
    0xff01ff0101000000u64,
    0xff01ff010101ffffu64,
    0xff01ff010101ff01u64,
    0xff01ff01010101ffu64,
    0xff01ff0101010101u64,
    0xff0100ffffff0000u64,
    0xff0100ffff0000ffu64,
    0xff0100ffff000001u64,
    0xff0100ffff000100u64,
    0xff0100ffff010000u64,
    0xff0100ff00ff00ffu64,
    0xff0100ff00ff0000u64,
    0xff0100ff00ff0001u64,
    0xff0100ff00ff0100u64,
    0xff0100ff0000ff01u64,
    0xff0100ff00000000u64,
    0xff0100ff000001ffu64,
    0xff0100ff00000101u64,
    0xff0100ff00010001u64,
    0xff0100ff01ff0000u64,
    0xff0100ff0100ff00u64,
    0xff0100ff010000ffu64,
    0xff0100ff01000100u64,
    0xff0100ff0101ff00u64,
    0xff0100ff01010000u64,
    0xff010000ffff0100u64,
    0xff010000ff000000u64,
    0xff010000ff01ff00u64,
    0xff010000ff010100u64,
    0xff01000000ffffffu64,
    0xff01000000ff0000u64,
    0xff01000000ff01ffu64,
    0xff0100000000ff00u64,
    0xff010000000000ffu64,
    0xff01000000000000u64,
    0xff01000000000100u64,
    0xff0100000001ff01u64,
    0xff01000000010000u64,
    0xff010000000101ffu64,
    0xff01000001ff0100u64,
    0xff0100000100ffffu64,
    0xff010000010000ffu64,
    0xff01000001000000u64,
    0xff010000010001ffu64,
    0xff01000001000101u64,
    0xff0100000101ff00u64,
    0xff010000010100ffu64,
    0xff01000001010001u64,
    0xff01000001010100u64,
    0xff010001ffff0000u64,
    0xff010001ff00ffffu64,
    0xff010001ff00ff01u64,
    0xff010001ff000100u64,
    0xff010001ff010000u64,
    0xff01000100ffff00u64,
    0xff01000100ff0100u64,
    0xff01000100000000u64,
    0xff0100010001ffffu64,
    0xff0100010001ff00u64,
    0xff01000100010100u64,
    0xff01000101ff00ffu64,
    0xff01000101ff0001u64,
    0xff0100010100ffffu64,
    0xff01000101000101u64,
    0xff0101ffffffffffu64,
    0xff0101ffffffff01u64,
    0xff0101ffffff01ffu64,
    0xff0101ffffff0101u64,
    0xff0101ffff000000u64,
    0xff0101ffff01ffffu64,
    0xff0101ffff01ff01u64,
    0xff0101ffff0101ffu64,
    0xff0101ffff010101u64,
    0xff0101ff00ff0000u64,
    0xff0101ff0000ff00u64,
    0xff0101ff000000ffu64,
    0xff0101ff00010000u64,
    0xff0101ff01ffffffu64,
    0xff0101ff01ffff01u64,
    0xff0101ff01ff01ffu64,
    0xff0101ff01ff0101u64,
    0xff0101ff0101ffffu64,
    0xff0101ff0101ff01u64,
    0xff0101ff010101ffu64,
    0xff0101ff01010101u64,
    0xff010100ffff0100u64,
    0xff010100ff00ff00u64,
    0xff010100ff0000ffu64,
    0xff010100ff000100u64,
    0xff010100ff010000u64,
    0xff01010000ff0001u64,
    0xff01010000ff0100u64,
    0xff0101000000ff01u64,
    0xff01010000000000u64,
    0xff0101000001ff00u64,
    0xff010100000100ffu64,
    0xff01010000010001u64,
    0xff01010000010100u64,
    0xff01010001ff0000u64,
    0xff0101000100ffffu64,
    0xff01010001000001u64,
    0xff01010001000100u64,
    0xff010100010100ffu64,
    0xff01010001010000u64,
    0xff010101ffffffffu64,
    0xff010101ffffff01u64,
    0xff010101ffff01ffu64,
    0xff010101ffff0101u64,
    0xff010101ff01ffffu64,
    0xff010101ff01ff01u64,
    0xff010101ff0101ffu64,
    0xff010101ff010101u64,
    0xff01010100ff0000u64,
    0xff0101010000ff00u64,
    0xff01010100000001u64,
    0xff01010100000100u64,
    0xff01010100010000u64,
    0xff01010101ffffffu64,
    0xff01010101ffff01u64,
    0xff01010101ff01ffu64,
    0xff01010101ff0101u64,
    0xff01010101000000u64,
    0xff0101010101ffffu64,
    0xff0101010101ff01u64,
    0xff010101010101ffu64,
    0xff01010101010101u64,
    0x00ffffffffff0000u64,
    0x00ffffffff00ff00u64,
    0x00ffffffff000001u64,
    0x00ffffffff010000u64,
    0x00ffffff00ff0100u64,
    0x00ffffff0000ff01u64,
    0x00ffffff00000000u64,
    0x00ffffff000001ffu64,
    0x00ffffff00000101u64,
    0x00ffffff0001ff00u64,
    0x00ffffff000100ffu64,
    0x00ffffff00010001u64,
    0x00ffffff010000ffu64,
    0x00ffffff01000100u64,
    0x00ffffff0101ff00u64,
    0x00ffffff01010001u64,
    0x00ffff00ffffffffu64,
    0x00ffff00ffffff00u64,
    0x00ffff00ffff00ffu64,
    0x00ffff00ffff0001u64,
    0x00ffff00ffff0100u64,
    0x00ffff00ff00ff01u64,
    0x00ffff00ff000000u64,
    0x00ffff00ff000001u64,
    0x00ffff00ff0001ffu64,
    0x00ffff00ff000101u64,
    0x00ffff00ff01ff00u64,
    0x00ffff00ff010001u64,
    0x00ffff00ff010100u64,
    0x00ffff0000ff0000u64,
    0x00ffff0000ff01ffu64,
    0x00ffff0000ff0101u64,
    0x00ffff000000ff00u64,
    0x00ffff00000000ffu64,
    0x00ffff0000000000u64,
    0x00ffff0000000001u64,
    0x00ffff0000000100u64,
    0x00ffff0000000101u64,
    0x00ffff0000010000u64,
    0x00ffff00000101ffu64,
    0x00ffff0000010101u64,
    0x00ffff0001ffff00u64,
    0x00ffff0001ff00ffu64,
    0x00ffff0001ff0001u64,
    0x00ffff000100ffffu64,
    0x00ffff000100ff01u64,
    0x00ffff0001000000u64,
    0x00ffff000101ffffu64,
    0x00ffff000101ff00u64,
    0x00ffff000101ff01u64,
    0x00ffff01ffff0000u64,
    0x00ffff01ff00ff00u64,
    0x00ffff01ff0000ffu64,
    0x00ffff01ff000001u64,
    0x00ffff01ff010000u64,
    0x00ffff0100ffff00u64,
    0x00ffff010000ff01u64,
    0x00ffff0100000000u64,
    0x00ffff0100000101u64,
    0x00ffff01000100ffu64,
    0x00ffff0100010100u64,
    0x00ffff0101ff0100u64,
    0x00ffff01010000ffu64,
    0x00ffff0101010000u64,
    0x00ff00ffffffff00u64,
    0x00ff00ffff000000u64,
    0x00ff00ffff000100u64,
    0x00ff00ffff010100u64,
    0x00ff00ff00ff0000u64,
    0x00ff00ff00ff01ffu64,
    0x00ff00ff00ff0101u64,
    0x00ff00ff0000ff00u64,
    0x00ff00ff000000ffu64,
    0x00ff00ff00000000u64,
    0x00ff00ff00000001u64,
    0x00ff00ff0001ff00u64,
    0x00ff00ff0001ff01u64,
    0x00ff00ff00010000u64,
    0x00ff00ff000101ffu64,
    0x00ff00ff00010101u64,
    0x00ff00ff01ffff00u64,
    0x00ff00ff01ff0001u64,
    0x00ff00ff01ff0100u64,
    0x00ff00ff0100ffffu64,
    0x00ff00ff0100ff01u64,
    0x00ff00ff01000000u64,
    0x00ff00ff0101ffffu64,
    0x00ff00ff0101ff00u64,
    0x00ff00ff01010100u64,
    0x00ff0000ffffff00u64,
    0x00ff0000ffffff01u64,
    0x00ff0000ffff0000u64,
    0x00ff0000ffff0101u64,
    0x00ff0000ff00ff00u64,
    0x00ff0000ff0000ffu64,
    0x00ff0000ff000000u64,
    0x00ff0000ff000001u64,
    0x00ff0000ff000100u64,
    0x00ff0000ff01ffffu64,
    0x00ff0000ff010000u64,
    0x00ff0000ff010101u64,
    0x00ff000000ffff00u64,
    0x00ff000000ff00ffu64,
    0x00ff000000ff0000u64,
    0x00ff000000ff0001u64,
    0x00ff000000ff0100u64,
    0x00ff00000000ffffu64,
    0x00ff00000000ff00u64,
    0x00ff0000000000ffu64,
    0x00ff000000000000u64,
    0x00ff000000000001u64,
    0x00ff0000000001ffu64,
    0x00ff000000000100u64,
    0x00ff00000001ff00u64,
    0x00ff0000000100ffu64,
    0x00ff000000010000u64,
    0x00ff000000010001u64,
    0x00ff000000010100u64,
    0x00ff000001ffff01u64,
    0x00ff000001ff00ffu64,
    0x00ff000001ff0000u64,
    0x00ff000001ff01ffu64,
    0x00ff00000100ff00u64,
    0x00ff0000010000ffu64,
    0x00ff000001000000u64,
    0x00ff000001000001u64,
    0x00ff000001000100u64,
    0x00ff000001000101u64,
    0x00ff000001010000u64,
    0x00ff0000010101ffu64,
    0x00ff000001010101u64,
    0x00ff0001ffffff00u64,
    0x00ff0001ffff0000u64,
    0x00ff0001ffff0100u64,
    0x00ff0001ff0000ffu64,
    0x00ff0001ff000000u64,
    0x00ff0001ff0001ffu64,
    0x00ff0001ff000101u64,
    0x00ff0001ff01ff00u64,
    0x00ff0001ff0100ffu64,
    0x00ff0001ff010100u64,
    0x00ff000100ffffffu64,
    0x00ff000100ffff01u64,
    0x00ff000100ff0000u64,
    0x00ff000100ff01ffu64,
    0x00ff00010000ffffu64,
    0x00ff00010000ff00u64,
    0x00ff00010000ff01u64,
    0x00ff000100000000u64,
    0x00ff000100000001u64,
    0x00ff000100000100u64,
    0x00ff00010001ff01u64,
    0x00ff000100010000u64,
    0x00ff0001000101ffu64,
    0x00ff000101ffff00u64,
    0x00ff000101ff0000u64,
    0x00ff000101ff0101u64,
    0x00ff0001010000ffu64,
    0x00ff000101000000u64,
    0x00ff00010101ff00u64,
    0x00ff0001010100ffu64,
    0x00ff000101010001u64,
    0x00ff01ffffff0000u64,
    0x00ff01ffff00ff00u64,
    0x00ff01ffff000000u64,
    0x00ff01ffff000101u64,
    0x00ff01ffff010000u64,
    0x00ff01ff00ffff01u64,
    0x00ff01ff00ff0100u64,
    0x00ff01ff0000ffffu64,
    0x00ff01ff00000000u64,
    0x00ff01ff000001ffu64,
    0x00ff01ff0001ff00u64,
    0x00ff01ff000100ffu64,
    0x00ff01ff00010001u64,
    0x00ff01ff00010100u64,
    0x00ff01ff01ff0000u64,
    0x00ff01ff0100ff00u64,
    0x00ff01ff010000ffu64,
    0x00ff01ff01000001u64,
    0x00ff01ff01000100u64,
    0x00ff01ff01010000u64,
    0x00ff0100ffffff00u64,
    0x00ff0100ffff0000u64,
    0x00ff0100ffff0001u64,
    0x00ff0100ffff0101u64,
    0x00ff0100ff00ffffu64,
    0x00ff0100ff0000ffu64,
    0x00ff0100ff000000u64,
    0x00ff0100ff0001ffu64,
    0x00ff0100ff01ff00u64,
    0x00ff0100ff0100ffu64,
    0x00ff0100ff010001u64,
    0x00ff010000ffffffu64,
    0x00ff010000ff0000u64,
    0x00ff010000ff0101u64,
    0x00ff01000000ff00u64,
    0x00ff01000000ff01u64,
    0x00ff0100000000ffu64,
    0x00ff010000000000u64,
    0x00ff010000000001u64,
    0x00ff010000000100u64,
    0x00ff01000001ffffu64,
    0x00ff01000001ff01u64,
    0x00ff010000010000u64,
    0x00ff010000010001u64,
    0x00ff010000010101u64,
    0x00ff010001ff0001u64,
    0x00ff010001ff0100u64,
    0x00ff01000100ff01u64,
    0x00ff010001000000u64,
    0x00ff010001000001u64,
    0x00ff0100010001ffu64,
    0x00ff01000101ff00u64,
    0x00ff0100010100ffu64,
    0x00ff010001010001u64,
    0x00ff010001010100u64,
    0x00ff0101ff000001u64,
    0x00ff010100ff00ffu64,
    0x00ff010100ff0001u64,
    0x00ff010100ff0100u64,
    0x00ff010100000000u64,
    0x00ff0101000001ffu64,
    0x00ff010100000101u64,
    0x00ff0101000100ffu64,
    0x00ff010100010100u64,
    0x00ff0101010000ffu64,
    0x00ff010101010000u64,
    0x0000ffffffffff00u64,
    0x0000ffffffff00ffu64,
    0x0000ffffffff0000u64,
    0x0000ffffffff0001u64,
    0x0000ffffffff0100u64,
    0x0000ffffff00ff01u64,
    0x0000ffffff000000u64,
    0x0000ffffff000101u64,
    0x0000ffffff01ff00u64,
    0x0000ffffff0100ffu64,
    0x0000ffffff010100u64,
    0x0000ffff00ffffffu64,
    0x0000ffff00ff0000u64,
    0x0000ffff00ff01ffu64,
    0x0000ffff0000ff00u64,
    0x0000ffff000000ffu64,
    0x0000ffff00000000u64,
    0x0000ffff00000001u64,
    0x0000ffff00000100u64,
    0x0000ffff00010000u64,
    0x0000ffff000101ffu64,
    0x0000ffff01ff0001u64,
    0x0000ffff01ff0100u64,
    0x0000ffff01000000u64,
    0x0000ffff010001ffu64,
    0x0000ffff0101ffffu64,
    0x0000ffff0101ff00u64,
    0x0000ffff01010001u64,
    0x0000ffff01010100u64,
    0x0000ff00ffff0000u64,
    0x0000ff00ffff01ffu64,
    0x0000ff00ffff0100u64,
    0x0000ff00ffff0101u64,
    0x0000ff00ff00ff00u64,
    0x0000ff00ff0000ffu64,
    0x0000ff00ff000000u64,
    0x0000ff00ff000001u64,
    0x0000ff00ff0001ffu64,
    0x0000ff00ff000100u64,
    0x0000ff00ff01ffffu64,
    0x0000ff00ff010000u64,
    0x0000ff00ff010001u64,
    0x0000ff00ff0101ffu64,
    0x0000ff00ff010101u64,
    0x0000ff0000ffff00u64,
    0x0000ff0000ff00ffu64,
    0x0000ff0000ff0000u64,
    0x0000ff0000ff0001u64,
    0x0000ff0000ff0100u64,
    0x0000ff000000ffffu64,
    0x0000ff000000ff00u64,
    0x0000ff000000ff01u64,
    0x0000ff00000000ffu64,
    0x0000ff0000000000u64,
    0x0000ff0000000001u64,
    0x0000ff00000001ffu64,
    0x0000ff0000000100u64,
    0x0000ff0000000101u64,
    0x0000ff000001ff00u64,
    0x0000ff00000100ffu64,
    0x0000ff0000010000u64,
    0x0000ff0000010001u64,
    0x0000ff0000010100u64,
    0x0000ff0001ffff01u64,
    0x0000ff0001ff0000u64,
    0x0000ff000100ff00u64,
    0x0000ff00010000ffu64,
    0x0000ff0001000000u64,
    0x0000ff0001000001u64,
    0x0000ff0001000100u64,
    0x0000ff000101ffffu64,
    0x0000ff0001010000u64,
    0x0000ff0001010101u64,
    0x0000ff01ffffff00u64,
    0x0000ff01ffff0001u64,
    0x0000ff01ff00ff01u64,
    0x0000ff01ff000000u64,
    0x0000ff01ff000101u64,
    0x0000ff01ff01ff00u64,
    0x0000ff01ff0100ffu64,
    0x0000ff0100ffff01u64,
    0x0000ff0100ff0000u64,
    0x0000ff0100ff0101u64,
    0x0000ff010000ff00u64,
    0x0000ff01000000ffu64,
    0x0000ff0100000000u64,
    0x0000ff0100000001u64,
    0x0000ff0100000100u64,
    0x0000ff010001ff01u64,
    0x0000ff0100010000u64,
    0x0000ff0101ff0000u64,
    0x0000ff010100ffffu64,
    0x0000ff010100ff01u64,
    0x0000ff0101000000u64,
    0x0000ff0101000100u64,
    0x0000ff0101000101u64,
    0x0000ff01010100ffu64,
    0x000000ffffff00ffu64,
    0x000000ffffff0000u64,
    0x000000ffff00ff00u64,
    0x000000ffff0000ffu64,
    0x000000ffff000000u64,
    0x000000ffff000001u64,
    0x000000ffff0001ffu64,
    0x000000ffff000100u64,
    0x000000ffff01ff00u64,
    0x000000ffff010000u64,
    0x000000ffff0101ffu64,
    0x000000ffff010101u64,
    0x000000ff00ffff00u64,
    0x000000ff00ff00ffu64,
    0x000000ff00ff0000u64,
    0x000000ff00ff0001u64,
    0x000000ff00ff0100u64,
    0x000000ff00ff0101u64,
    0x000000ff0000ffffu64,
    0x000000ff0000ff00u64,
    0x000000ff000000ffu64,
    0x000000ff00000000u64,
    0x000000ff00000001u64,
    0x000000ff000001ffu64,
    0x000000ff00000100u64,
    0x000000ff00000101u64,
    0x000000ff0001ff00u64,
    0x000000ff0001ff01u64,
    0x000000ff000100ffu64,
    0x000000ff00010000u64,
    0x000000ff00010001u64,
    0x000000ff00010100u64,
    0x000000ff01ffffffu64,
    0x000000ff01ff01ffu64,
    0x000000ff01ff0101u64,
    0x000000ff0100ff00u64,
    0x000000ff010000ffu64,
    0x000000ff01000000u64,
    0x000000ff01000001u64,
    0x000000ff01000100u64,
    0x000000ff0101ff00u64,
    0x000000ff010100ffu64,
    0x000000ff01010000u64,
    0x000000ff01010101u64,
    0x00000000ffffff00u64,
    0x00000000ffffff01u64,
    0x00000000ffff00ffu64,
    0x00000000ffff0000u64,
    0x00000000ffff0001u64,
    0x00000000ffff0100u64,
    0x00000000ff00ffffu64,
    0x00000000ff00ff00u64,
    0x00000000ff00ff01u64,
    0x00000000ff0000ffu64,
    0x00000000ff000000u64,
    0x00000000ff000001u64,
    0x00000000ff000100u64,
    0x00000000ff000101u64,
    0x00000000ff01ff00u64,
    0x00000000ff0100ffu64,
    0x00000000ff010000u64,
    0x00000000ff010001u64,
    0x00000000ff010100u64,
    0x0000000000ffffffu64,
    0x0000000000ffff00u64,
    0x0000000000ffff01u64,
    0x0000000000ff00ffu64,
    0x0000000000ff0000u64,
    0x0000000000ff0001u64,
    0x0000000000ff01ffu64,
    0x0000000000ff0100u64,
    0x000000000000ffffu64,
    0x000000000000ff00u64,
    0x000000000000ff01u64,
    0x00000000000000ffu64,
    0x0000000000000000u64,
    0x0000000000000001u64,
    0x00000000000001ffu64,
    0x0000000000000100u64,
    0x0000000000000101u64,
    0x000000000001ffffu64,
    0x000000000001ff00u64,
    0x00000000000100ffu64,
    0x0000000000010000u64,
    0x0000000000010001u64,
    0x00000000000101ffu64,
    0x0000000000010100u64,
    0x0000000000010101u64,
    0x0000000001ffff00u64,
    0x0000000001ff00ffu64,
    0x0000000001ff0000u64,
    0x0000000001ff0100u64,
    0x0000000001ff0101u64,
    0x000000000100ffffu64,
    0x000000000100ff00u64,
    0x00000000010000ffu64,
    0x0000000001000000u64,
    0x0000000001000001u64,
    0x00000000010001ffu64,
    0x0000000001000100u64,
    0x000000000101ff00u64,
    0x00000000010100ffu64,
    0x0000000001010000u64,
    0x0000000001010001u64,
    0x0000000001010100u64,
    0x00000001ffffffffu64,
    0x00000001ffffff00u64,
    0x00000001ffffff01u64,
    0x00000001ffff00ffu64,
    0x00000001ffff0001u64,
    0x00000001ffff01ffu64,
    0x00000001ffff0100u64,
    0x00000001ff00ff00u64,
    0x00000001ff0000ffu64,
    0x00000001ff000000u64,
    0x00000001ff0001ffu64,
    0x00000001ff000100u64,
    0x00000001ff01ffffu64,
    0x00000001ff01ff00u64,
    0x00000001ff01ff01u64,
    0x00000001ff0100ffu64,
    0x00000001ff010000u64,
    0x00000001ff010001u64,
    0x00000001ff0101ffu64,
    0x00000001ff010100u64,
    0x0000000100ffff00u64,
    0x0000000100ff0000u64,
    0x0000000100ff0001u64,
    0x0000000100ff01ffu64,
    0x0000000100ff0100u64,
    0x0000000100ff0101u64,
    0x000000010000ffffu64,
    0x000000010000ff00u64,
    0x000000010000ff01u64,
    0x00000001000000ffu64,
    0x0000000100000000u64,
    0x0000000100000001u64,
    0x00000001000001ffu64,
    0x0000000100000100u64,
    0x0000000100000101u64,
    0x000000010001ff00u64,
    0x00000001000100ffu64,
    0x0000000100010000u64,
    0x0000000100010100u64,
    0x0000000101ffff01u64,
    0x0000000101ff0000u64,
    0x0000000101ff0001u64,
    0x0000000101ff01ffu64,
    0x0000000101ff0100u64,
    0x0000000101ff0101u64,
    0x000000010100ff00u64,
    0x0000000101000000u64,
    0x0000000101000101u64,
    0x000000010101ff01u64,
    0x0000000101010000u64,
    0x0000000101010001u64,
    0x00000001010101ffu64,
    0x0000000101010100u64,
    0x000001ffffff00ffu64,
    0x000001ffffff0000u64,
    0x000001ffffff0001u64,
    0x000001ffffff0100u64,
    0x000001ffff00ffffu64,
    0x000001ffff000000u64,
    0x000001ffff0001ffu64,
    0x000001ffff01ff00u64,
    0x000001ffff010101u64,
    0x000001ff00ff0000u64,
    0x000001ff00ff01ffu64,
    0x000001ff00ff0101u64,
    0x000001ff0000ff00u64,
    0x000001ff000000ffu64,
    0x000001ff00000000u64,
    0x000001ff00000001u64,
    0x000001ff000001ffu64,
    0x000001ff00000100u64,
    0x000001ff0001ffffu64,
    0x000001ff0001ff01u64,
    0x000001ff000100ffu64,
    0x000001ff00010000u64,
    0x000001ff01ffff01u64,
    0x000001ff01ff0100u64,
    0x000001ff0100ffffu64,
    0x000001ff0100ff01u64,
    0x000001ff01000000u64,
    0x000001ff010001ffu64,
    0x000001ff0101ff00u64,
    0x000001ff01010100u64,
    0x00000100ffffff00u64,
    0x00000100ffffff01u64,
    0x00000100ffff0000u64,
    0x00000100ffff0101u64,
    0x00000100ff00ff00u64,
    0x00000100ff0000ffu64,
    0x00000100ff000000u64,
    0x00000100ff000001u64,
    0x00000100ff000100u64,
    0x00000100ff010000u64,
    0x0000010000ffff00u64,
    0x0000010000ff00ffu64,
    0x0000010000ff0000u64,
    0x0000010000ff0001u64,
    0x0000010000ff0100u64,
    0x000001000000ffffu64,
    0x000001000000ff00u64,
    0x000001000000ff01u64,
    0x00000100000000ffu64,
    0x0000010000000000u64,
    0x0000010000000001u64,
    0x00000100000001ffu64,
    0x0000010000000100u64,
    0x0000010000000101u64,
    0x000001000001ff00u64,
    0x00000100000100ffu64,
    0x0000010000010000u64,
    0x0000010000010001u64,
    0x0000010000010100u64,
    0x0000010001ffff00u64,
    0x0000010001ff0000u64,
    0x0000010001ff0100u64,
    0x000001000100ff00u64,
    0x00000100010000ffu64,
    0x0000010001000000u64,
    0x0000010001000001u64,
    0x00000100010001ffu64,
    0x0000010001000100u64,
    0x0000010001010000u64,
    0x00000101ffff00ffu64,
    0x00000101ffff01ffu64,
    0x00000101ff000000u64,
    0x00000101ff000101u64,
    0x00000101ff01ffffu64,
    0x00000101ff010000u64,
    0x00000101ff010001u64,
    0x00000101ff010100u64,
    0x0000010100ff0000u64,
    0x0000010100ff01ffu64,
    0x0000010100ff0100u64,
    0x000001010000ff00u64,
    0x0000010100000000u64,
    0x0000010100000001u64,
    0x00000101000001ffu64,
    0x0000010100000100u64,
    0x000001010001ff01u64,
    0x0000010100010000u64,
    0x00000101000101ffu64,
    0x0000010100010101u64,
    0x0000010101ffff00u64,
    0x0000010101ff0101u64,
    0x000001010100ff01u64,
    0x0000010101000000u64,
    0x0000010101000001u64,
    0x00000101010001ffu64,
    0x0000010101000101u64,
    0x000001010101ff00u64,
    0x0001ffffffff0000u64,
    0x0001ffffff0000ffu64,
    0x0001ffffff000001u64,
    0x0001ffffff000100u64,
    0x0001ffffff010000u64,
    0x0001ffff00ff00ffu64,
    0x0001ffff0000ffffu64,
    0x0001ffff00000000u64,
    0x0001ffff00000001u64,
    0x0001ffff000001ffu64,
    0x0001ffff00000101u64,
    0x0001ffff0001ff00u64,
    0x0001ffff000100ffu64,
    0x0001ffff00010001u64,
    0x0001ffff00010100u64,
    0x0001ffff01ffff00u64,
    0x0001ffff01000001u64,
    0x0001ffff01010000u64,
    0x0001ff00ffffff00u64,
    0x0001ff00ffff00ffu64,
    0x0001ff00ffff0001u64,
    0x0001ff00ffff0100u64,
    0x0001ff00ff00ff01u64,
    0x0001ff00ff000000u64,
    0x0001ff00ff01ff00u64,
    0x0001ff00ff01ff01u64,
    0x0001ff00ff010001u64,
    0x0001ff00ff010100u64,
    0x0001ff0000ff0000u64,
    0x0001ff0000ff0100u64,
    0x0001ff000000ff00u64,
    0x0001ff0000000000u64,
    0x0001ff0000000001u64,
    0x0001ff0000000100u64,
    0x0001ff0000010000u64,
    0x0001ff0000010001u64,
    0x0001ff0000010101u64,
    0x0001ff0001ff00ffu64,
    0x0001ff0001ff0101u64,
    0x0001ff000100ff01u64,
    0x0001ff0001000000u64,
    0x0001ff000101ff00u64,
    0x0001ff0001010001u64,
    0x0001ff0001010100u64,
    0x0001ff01ff00ff00u64,
    0x0001ff01ff000001u64,
    0x0001ff01ff000100u64,
    0x0001ff0100ffffffu64,
    0x0001ff0100ffff00u64,
    0x0001ff0100ff0001u64,
    0x0001ff0100000000u64,
    0x0001ff0100000001u64,
    0x0001ff01000001ffu64,
    0x0001ff010001ffffu64,
    0x0001ff0101ff0000u64,
    0x0001ff010100ff00u64,
    0x0001ff0101000001u64,
    0x0001ff0101010000u64,
    0x000100ffff00ff00u64,
    0x000100ffff00ff01u64,
    0x000100ffff000000u64,
    0x000100ffff000001u64,
    0x000100ffff000101u64,
    0x000100ffff01ff00u64,
    0x000100ffff010001u64,
    0x000100ffff010100u64,
    0x000100ff00ffffffu64,
    0x000100ff00ffff01u64,
    0x000100ff00ff0000u64,
    0x000100ff00ff01ffu64,
    0x000100ff00ff0101u64,
    0x000100ff0000ff00u64,
    0x000100ff000000ffu64,
    0x000100ff00000000u64,
    0x000100ff00000001u64,
    0x000100ff00000100u64,
    0x000100ff00000101u64,
    0x000100ff0001ffffu64,
    0x000100ff0001ff01u64,
    0x000100ff00010000u64,
    0x000100ff01ff00ffu64,
    0x000100ff01ff0000u64,
    0x000100ff01ff0100u64,
    0x000100ff0100ffffu64,
    0x000100ff0100ff01u64,
    0x000100ff010000ffu64,
    0x000100ff01000000u64,
    0x000100ff01000001u64,
    0x000100ff010001ffu64,
    0x000100ff01000101u64,
    0x000100ff0101ff00u64,
    0x000100ff010100ffu64,
    0x000100ff01010100u64,
    0x00010000ffff0000u64,
    0x00010000ffff01ffu64,
    0x00010000ffff0101u64,
    0x00010000ff00ff00u64,
    0x00010000ff000000u64,
    0x00010000ff000001u64,
    0x00010000ff000100u64,
    0x0001000000ff00ffu64,
    0x0001000000ff0000u64,
    0x0001000000ff0001u64,
    0x0001000000ff0100u64,
    0x000100000000ffffu64,
    0x000100000000ff00u64,
    0x00010000000000ffu64,
    0x0001000000000000u64,
    0x0001000000000001u64,
    0x0001000000000100u64,
    0x000100000001ff00u64,
    0x00010000000100ffu64,
    0x0001000000010000u64,
    0x0001000000010001u64,
    0x0001000000010100u64,
    0x0001000001ff0001u64,
    0x0001000001ff0100u64,
    0x0001000001ff0101u64,
    0x000100000100ff00u64,
    0x0001000001000000u64,
    0x0001000001000001u64,
    0x0001000001000100u64,
    0x0001000001000101u64,
    0x000100000101ff01u64,
    0x0001000001010000u64,
    0x0001000001010001u64,
    0x00010000010101ffu64,
    0x00010001ffffff01u64,
    0x00010001ffff0100u64,
    0x00010001ff000000u64,
    0x00010001ff01ffffu64,
    0x00010001ff010001u64,
    0x00010001ff0101ffu64,
    0x00010001ff010100u64,
    0x0001000100ffffffu64,
    0x0001000100ff0000u64,
    0x0001000100ff01ffu64,
    0x0001000100ff0101u64,
    0x000100010000ff00u64,
    0x00010001000000ffu64,
    0x0001000100000000u64,
    0x0001000100000001u64,
    0x00010001000001ffu64,
    0x0001000100000101u64,
    0x000100010001ffffu64,
    0x0001000100010000u64,
    0x00010001000101ffu64,
    0x0001000101ffffffu64,
    0x0001000101ffff01u64,
    0x0001000101ff0000u64,
    0x0001000101ff0101u64,
    0x00010001010000ffu64,
    0x0001000101000001u64,
    0x00010001010001ffu64,
    0x0001000101000100u64,
    0x000100010101ffffu64,
    0x00010001010100ffu64,
    0x0001000101010001u64,
    0x0001000101010101u64,
    0x000101ffff000001u64,
    0x000101ffff000100u64,
    0x000101ffff010000u64,
    0x000101ff00ffff00u64,
    0x000101ff0000ff01u64,
    0x000101ff00000000u64,
    0x000101ff00000101u64,
    0x000101ff0001ff00u64,
    0x000101ff00010100u64,
    0x000101ff01ff0000u64,
    0x000101ff0100ff00u64,
    0x000101ff010001ffu64,
    0x000101ff01010001u64,
    0x00010100ffffff00u64,
    0x00010100ffff00ffu64,
    0x00010100ff00ffffu64,
    0x00010100ff000000u64,
    0x00010100ff01ff00u64,
    0x00010100ff0100ffu64,
    0x00010100ff010001u64,
    0x00010100ff010100u64,
    0x0001010000ffffffu64,
    0x0001010000ffff00u64,
    0x0001010000ff0000u64,
    0x0001010000ff0001u64,
    0x0001010000ff01ffu64,
    0x000101000000ff00u64,
    0x00010100000000ffu64,
    0x0001010000000000u64,
    0x0001010000000001u64,
    0x0001010000000100u64,
    0x000101000001ffffu64,
    0x0001010000010000u64,
    0x0001010000010101u64,
    0x0001010001ffff01u64,
    0x0001010001ff00ffu64,
    0x0001010001ff0101u64,
    0x0001010001000000u64,
    0x000101000101ff00u64,
    0x00010100010100ffu64,
    0x0001010001010000u64,
    0x0001010001010100u64,
    0x00010101ff00ff00u64,
    0x00010101ff000001u64,
    0x00010101ff0001ffu64,
    0x0001010100ffff00u64,
    0x0001010100ff00ffu64,
    0x0001010100ff0100u64,
    0x000101010000ffffu64,
    0x0001010100000000u64,
    0x00010101000001ffu64,
    0x0001010100000101u64,
    0x00010101000100ffu64,
    0x0001010100010000u64,
    0x0001010100010100u64,
    0x0001010101ff0001u64,
    0x00010101010000ffu64,
    0x00010101010001ffu64,
    0x0001010101000101u64,
    0x0001010101010001u64,
    0x01ffffffffffffffu64,
    0x01ffffffffffff01u64,
    0x01ffffffffff01ffu64,
    0x01ffffffffff0101u64,
    0x01ffffffff01ffffu64,
    0x01ffffffff01ff01u64,
    0x01ffffffff0101ffu64,
    0x01ffffffff010101u64,
    0x01ffffff00ff0000u64,
    0x01ffffff0000ffffu64,
    0x01ffffff0000ff00u64,
    0x01ffffff000000ffu64,
    0x01ffffff00000001u64,
    0x01ffffff00000100u64,
    0x01ffffff00010000u64,
    0x01ffffff01ffffffu64,
    0x01ffffff01ffff01u64,
    0x01ffffff01ff01ffu64,
    0x01ffffff01ff0101u64,
    0x01ffffff01000000u64,
    0x01ffffff0101ffffu64,
    0x01ffffff0101ff01u64,
    0x01ffffff010101ffu64,
    0x01ffffff01010101u64,
    0x01ffff00ffff0000u64,
    0x01ffff00ff00ff00u64,
    0x01ffff00ff0000ffu64,
    0x01ffff00ff000001u64,
    0x01ffff00ff000100u64,
    0x01ffff00ff010000u64,
    0x01ffff0000ffff00u64,
    0x01ffff0000ff00ffu64,
    0x01ffff0000ff0100u64,
    0x01ffff000000ffffu64,
    0x01ffff000000ff01u64,
    0x01ffff0000000000u64,
    0x01ffff0000000001u64,
    0x01ffff00000001ffu64,
    0x01ffff0000000100u64,
    0x01ffff00000100ffu64,
    0x01ffff0000010001u64,
    0x01ffff0000010100u64,
    0x01ffff0001ff0000u64,
    0x01ffff0001ff0100u64,
    0x01ffff00010000ffu64,
    0x01ffff0001000001u64,
    0x01ffff0001000100u64,
    0x01ffff0001010000u64,
    0x01ffff01ffffffffu64,
    0x01ffff01ffffff01u64,
    0x01ffff01ffff01ffu64,
    0x01ffff01ffff0101u64,
    0x01ffff01ff000000u64,
    0x01ffff01ff01ffffu64,
    0x01ffff01ff01ff01u64,
    0x01ffff01ff0101ffu64,
    0x01ffff01ff010101u64,
    0x01ffff010000ff00u64,
    0x01ffff01000000ffu64,
    0x01ffff0100000100u64,
    0x01ffff0100010000u64,
    0x01ffff0101ffffffu64,
    0x01ffff0101ffff01u64,
    0x01ffff0101ff01ffu64,
    0x01ffff0101ff0101u64,
    0x01ffff0101000000u64,
    0x01ffff010101ffffu64,
    0x01ffff010101ff01u64,
    0x01ffff01010101ffu64,
    0x01ffff0101010101u64,
    0x01ff00ffff0000ffu64,
    0x01ff00ffff000100u64,
    0x01ff00ff00ffff00u64,
    0x01ff00ff00ff00ffu64,
    0x01ff00ff0000ff00u64,
    0x01ff00ff00000000u64,
    0x01ff00ff00000101u64,
    0x01ff00ff0001ff00u64,
    0x01ff00ff000100ffu64,
    0x01ff00ff00010100u64,
    0x01ff00ff010000ffu64,
    0x01ff00ff01000100u64,
    0x01ff0000ffffff00u64,
    0x01ff0000ffff0100u64,
    0x01ff0000ff00ff01u64,
    0x01ff0000ff000000u64,
    0x01ff0000ff000101u64,
    0x01ff0000ff010001u64,
    0x01ff0000ff010100u64,
    0x01ff000000ffffffu64,
    0x01ff000000ffff00u64,
    0x01ff000000ff0000u64,
    0x01ff000000ff01ffu64,
    0x01ff00000000ff00u64,
    0x01ff0000000000ffu64,
    0x01ff000000000000u64,
    0x01ff000000000001u64,
    0x01ff000000000100u64,
    0x01ff000000000101u64,
    0x01ff000000010000u64,
    0x01ff000000010001u64,
    0x01ff0000000101ffu64,
    0x01ff000000010101u64,
    0x01ff000001ffff00u64,
    0x01ff000001ff00ffu64,
    0x01ff000001ff0001u64,
    0x01ff000001ff0100u64,
    0x01ff00000100ffffu64,
    0x01ff00000100ff01u64,
    0x01ff000001000000u64,
    0x01ff0000010001ffu64,
    0x01ff000001010001u64,
    0x01ff0001ff00ff00u64,
    0x01ff0001ff000001u64,
    0x01ff0001ff000100u64,
    0x01ff0001ff010000u64,
    0x01ff000100ffff00u64,
    0x01ff000100ff00ffu64,
    0x01ff000100ff0100u64,
    0x01ff000100ff0101u64,
    0x01ff00010000ffffu64,
    0x01ff000100000000u64,
    0x01ff000100000100u64,
    0x01ff000100000101u64,
    0x01ff00010001ff00u64,
    0x01ff000100010001u64,
    0x01ff000100010101u64,
    0x01ff000101ff0000u64,
    0x01ff00010100ff00u64,
    0x01ff000101000101u64,
    0x01ff0001010100ffu64,
    0x01ff01ffffffffffu64,
    0x01ff01ffffffff01u64,
    0x01ff01ffffff01ffu64,
    0x01ff01ffffff0101u64,
    0x01ff01ffff000000u64,
    0x01ff01ffff01ffffu64,
    0x01ff01ffff01ff01u64,
    0x01ff01ffff0101ffu64,
    0x01ff01ffff010101u64,
    0x01ff01ff00ffff00u64,
    0x01ff01ff00ff0000u64,
    0x01ff01ff0000ff00u64,
    0x01ff01ff000000ffu64,
    0x01ff01ff00000100u64,
    0x01ff01ff00010000u64,
    0x01ff01ff00010100u64,
    0x01ff01ff01ffffffu64,
    0x01ff01ff01ffff01u64,
    0x01ff01ff01ff01ffu64,
    0x01ff01ff01ff0101u64,
    0x01ff01ff01000000u64,
    0x01ff01ff0101ffffu64,
    0x01ff01ff0101ff01u64,
    0x01ff01ff010101ffu64,
    0x01ff01ff01010101u64,
    0x01ff0100ffff0000u64,
    0x01ff0100ffff0001u64,
    0x01ff0100ff00ff00u64,
    0x01ff0100ff0000ffu64,
    0x01ff0100ff000001u64,
    0x01ff0100ff010000u64,
    0x01ff010000ffff00u64,
    0x01ff010000ff00ffu64,
    0x01ff010000ff0001u64,
    0x01ff010000ff0100u64,
    0x01ff01000000ffffu64,
    0x01ff01000000ff01u64,
    0x01ff010000000000u64,
    0x01ff010000000101u64,
    0x01ff01000001ff00u64,
    0x01ff0100000100ffu64,
    0x01ff010001ff0000u64,
    0x01ff010001000001u64,
    0x01ff010001000100u64,
    0x01ff010001010000u64,
    0x01ff0101ffffffffu64,
    0x01ff0101ffffff01u64,
    0x01ff0101ffff01ffu64,
    0x01ff0101ffff0101u64,
    0x01ff0101ff000000u64,
    0x01ff0101ff01ffffu64,
    0x01ff0101ff01ff01u64,
    0x01ff0101ff0101ffu64,
    0x01ff0101ff010101u64,
    0x01ff010100ff0000u64,
    0x01ff01010000ff00u64,
    0x01ff0101000000ffu64,
    0x01ff010100000001u64,
    0x01ff010101ffffffu64,
    0x01ff010101ffff01u64,
    0x01ff010101ff01ffu64,
    0x01ff010101ff0101u64,
    0x01ff010101000000u64,
    0x01ff01010101ffffu64,
    0x01ff01010101ff01u64,
    0x01ff0101010101ffu64,
    0x01ff010101010101u64,
    0x0100ffffffff0000u64,
    0x0100ffffff00ff00u64,
    0x0100ffffff000001u64,
    0x0100ffffff0001ffu64,
    0x0100ffffff000100u64,
    0x0100ffffff010000u64,
    0x0100ffff00ffff00u64,
    0x0100ffff00ff0001u64,
    0x0100ffff00ff0100u64,
    0x0100ffff00000000u64,
    0x0100ffff000001ffu64,
    0x0100ffff00000101u64,
    0x0100ffff00010100u64,
    0x0100ffff00010101u64,
    0x0100ffff01ff0000u64,
    0x0100ffff0100ff00u64,
    0x0100ffff010000ffu64,
    0x0100ffff01000001u64,
    0x0100ffff01000100u64,
    0x0100ffff01010000u64,
    0x0100ff00ffffff00u64,
    0x0100ff00ffff00ffu64,
    0x0100ff00ffff0001u64,
    0x0100ff00ffff0100u64,
    0x0100ff00ff00ffffu64,
    0x0100ff00ff000000u64,
    0x0100ff00ff0001ffu64,
    0x0100ff00ff000101u64,
    0x0100ff00ff01ff00u64,
    0x0100ff00ff0100ffu64,
    0x0100ff00ff010001u64,
    0x0100ff00ff010100u64,
    0x0100ff0000ffffffu64,
    0x0100ff0000ff0000u64,
    0x0100ff000000ffffu64,
    0x0100ff000000ff00u64,
    0x0100ff00000000ffu64,
    0x0100ff0000000000u64,
    0x0100ff0000000001u64,
    0x0100ff0000000100u64,
    0x0100ff000001ff01u64,
    0x0100ff0000010000u64,
    0x0100ff0001ff00ffu64,
    0x0100ff0001ff0001u64,
    0x0100ff000100ff01u64,
    0x0100ff0001000000u64,
    0x0100ff00010001ffu64,
    0x0100ff000101ff00u64,
    0x0100ff00010100ffu64,
    0x0100ff0001010001u64,
    0x0100ff0001010100u64,
    0x0100ff01ffff0000u64,
    0x0100ff01ff00ff00u64,
    0x0100ff01ff0000ffu64,
    0x0100ff01ff000100u64,
    0x0100ff01ff010000u64,
    0x0100ff0100ff00ffu64,
    0x0100ff0100ff0001u64,
    0x0100ff0100ff0100u64,
    0x0100ff010000ffffu64,
    0x0100ff010000ff01u64,
    0x0100ff0100000000u64,
    0x0100ff01000001ffu64,
    0x0100ff0100010001u64,
    0x0100ff0100010100u64,
    0x0100ff0101ff0000u64,
    0x0100ff01010000ffu64,
    0x0100ff0101000001u64,
    0x0100ff0101010100u64,
    0x010000ffffffff00u64,
    0x010000ffffff00ffu64,
    0x010000ffffff0001u64,
    0x010000ffff00ffffu64,
    0x010000ffff000000u64,
    0x010000ffff0001ffu64,
    0x010000ffff010001u64,
    0x010000ff00ffffffu64,
    0x010000ff00ff0101u64,
    0x010000ff0000ff00u64,
    0x010000ff000000ffu64,
    0x010000ff00000000u64,
    0x010000ff00000001u64,
    0x010000ff000001ffu64,
    0x010000ff00000100u64,
    0x010000ff0001ffffu64,
    0x010000ff0001ff00u64,
    0x010000ff0001ff01u64,
    0x010000ff00010000u64,
    0x010000ff01ff00ffu64,
    0x010000ff01ff0001u64,
    0x010000ff0100ff01u64,
    0x010000ff010000ffu64,
    0x010000ff01000000u64,
    0x010000ff010001ffu64,
    0x010000ff0101ff00u64,
    0x010000ff01010100u64,
    0x01000000ffffffffu64,
    0x01000000ffff0000u64,
    0x01000000ffff01ffu64,
    0x01000000ffff0101u64,
    0x01000000ff00ffffu64,
    0x01000000ff00ff00u64,
    0x01000000ff0000ffu64,
    0x01000000ff000000u64,
    0x01000000ff000001u64,
    0x01000000ff000100u64,
    0x01000000ff01ff00u64,
    0x01000000ff010000u64,
    0x01000000ff010100u64,
    0x01000000ff010101u64,
    0x0100000000ffff00u64,
    0x0100000000ff00ffu64,
    0x0100000000ff0000u64,
    0x0100000000ff0001u64,
    0x0100000000ff0100u64,
    0x010000000000ffffu64,
    0x010000000000ff00u64,
    0x010000000000ff01u64,
    0x01000000000000ffu64,
    0x0100000000000000u64,
    0x0100000000000001u64,
    0x01000000000001ffu64,
    0x0100000000000100u64,
    0x0100000000000101u64,
    0x010000000001ff00u64,
    0x01000000000100ffu64,
    0x0100000000010000u64,
    0x0100000000010001u64,
    0x0100000000010100u64,
    0x0100000001ffff00u64,
    0x0100000001ff0000u64,
    0x0100000001ff01ffu64,
    0x010000000100ff00u64,
    0x010000000100ff01u64,
    0x01000000010000ffu64,
    0x0100000001000000u64,
    0x0100000001000001u64,
    0x0100000001000100u64,
    0x0100000001000101u64,
    0x010000000101ffffu64,
    0x010000000101ff01u64,
    0x0100000001010000u64,
    0x01000000010101ffu64,
    0x0100000001010101u64,
    0x01000001ffffff00u64,
    0x01000001ffff00ffu64,
    0x01000001ff00ffffu64,
    0x01000001ff000000u64,
    0x01000001ff000100u64,
    0x01000001ff01ffffu64,
    0x01000001ff010001u64,
    0x01000001ff010100u64,
    0x0100000100ff0000u64,
    0x0100000100ff01ffu64,
    0x0100000100ff0100u64,
    0x010000010000ff00u64,
    0x010000010000ff01u64,
    0x0100000100000000u64,
    0x0100000100000001u64,
    0x0100000100000100u64,
    0x0100000100010000u64,
    0x01000001000101ffu64,
    0x0100000101ffff01u64,
    0x0100000101ff00ffu64,
    0x0100000101ff0100u64,
    0x0100000101ff0101u64,
    0x010000010100ff01u64,
    0x01000001010000ffu64,
    0x0100000101000000u64,
    0x01000001010100ffu64,
    0x0100000101010001u64,
    0x0100000101010100u64,
    0x010001ffffff0000u64,
    0x010001ffff000001u64,
    0x010001ffff000100u64,
    0x010001ffff010000u64,
    0x010001ff00ffff00u64,
    0x010001ff00ff0001u64,
    0x010001ff0000ffffu64,
    0x010001ff0000ff01u64,
    0x010001ff00000000u64,
    0x010001ff00000001u64,
    0x010001ff00000101u64,
    0x010001ff000100ffu64,
    0x010001ff00010000u64,
    0x010001ff01ff0000u64,
    0x010001ff0100ff00u64,
    0x010001ff01000001u64,
    0x010001ff01000100u64,
    0x010001ff01010000u64,
    0x01000100ffff00ffu64,
    0x01000100ffff0001u64,
    0x01000100ffff0100u64,
    0x01000100ff00ffffu64,
    0x01000100ff00ff01u64,
    0x01000100ff000000u64,
    0x01000100ff0001ffu64,
    0x01000100ff000101u64,
    0x01000100ff01ffffu64,
    0x01000100ff01ff00u64,
    0x01000100ff0100ffu64,
    0x01000100ff010001u64,
    0x0100010000ffffffu64,
    0x0100010000ffff01u64,
    0x0100010000ff0000u64,
    0x0100010000ff01ffu64,
    0x0100010000ff0101u64,
    0x010001000000ff00u64,
    0x01000100000000ffu64,
    0x0100010000000000u64,
    0x0100010000000001u64,
    0x0100010000000100u64,
    0x010001000001ff01u64,
    0x0100010000010000u64,
    0x0100010000010001u64,
    0x0100010000010101u64,
    0x0100010001ffff00u64,
    0x0100010001ff00ffu64,
    0x010001000100ffffu64,
    0x010001000100ff01u64,
    0x0100010001000000u64,
    0x0100010001000101u64,
    0x010001000101ff00u64,
    0x0100010001010001u64,
    0x01000101ffff0000u64,
    0x01000101ff000000u64,
    0x01000101ff010000u64,
    0x0100010100ff00ffu64,
    0x0100010100ff0001u64,
    0x0100010100ff0100u64,
    0x010001010000ffffu64,
    0x0100010100000000u64,
    0x01000101000001ffu64,
    0x010001010001ff00u64,
    0x0100010101ff0000u64,
    0x010001010100ff00u64,
    0x01000101010000ffu64,
    0x0100010101000000u64,
    0x0100010101000001u64,
    0x0101ffffffffffffu64,
    0x0101ffffffffff01u64,
    0x0101ffffffff01ffu64,
    0x0101ffffffff0101u64,
    0x0101ffffff000000u64,
    0x0101ffffff01ffffu64,
    0x0101ffffff01ff01u64,
    0x0101ffffff0101ffu64,
    0x0101ffffff010101u64,
    0x0101ffff00ff0000u64,
    0x0101ffff0000ff00u64,
    0x0101ffff000000ffu64,
    0x0101ffff00000001u64,
    0x0101ffff00000100u64,
    0x0101ffff01ffffffu64,
    0x0101ffff01ffff01u64,
    0x0101ffff01ff01ffu64,
    0x0101ffff01ff0101u64,
    0x0101ffff01000000u64,
    0x0101ffff0101ffffu64,
    0x0101ffff0101ff01u64,
    0x0101ffff010101ffu64,
    0x0101ffff01010101u64,
    0x0101ff00ffff0000u64,
    0x0101ff00ffff0100u64,
    0x0101ff00ff00ff00u64,
    0x0101ff00ff0000ffu64,
    0x0101ff00ff000001u64,
    0x0101ff00ff000100u64,
    0x0101ff00ff000101u64,
    0x0101ff0000ff0001u64,
    0x0101ff0000ff0100u64,
    0x0101ff000000ff00u64,
    0x0101ff0000000000u64,
    0x0101ff00000001ffu64,
    0x0101ff0000000101u64,
    0x0101ff000001ff00u64,
    0x0101ff00000100ffu64,
    0x0101ff0001ff0000u64,
    0x0101ff000100ffffu64,
    0x0101ff000100ff01u64,
    0x0101ff0001000001u64,
    0x0101ff0001000100u64,
    0x0101ff01ffffff01u64,
    0x0101ff01ffff01ffu64,
    0x0101ff01ffff0101u64,
    0x0101ff01ff00ffffu64,
    0x0101ff01ff000100u64,
    0x0101ff01ff01ff01u64,
    0x0101ff01ff0101ffu64,
    0x0101ff01ff010101u64,
    0x0101ff0100ff0000u64,
    0x0101ff010000ff00u64,
    0x0101ff0100000001u64,
    0x0101ff0100000100u64,
    0x0101ff0100010000u64,
    0x0101ff0101ffffffu64,
    0x0101ff0101ffff01u64,
    0x0101ff0101ff01ffu64,
    0x0101ff0101ff0101u64,
    0x0101ff0101000000u64,
    0x0101ff010101ffffu64,
    0x0101ff010101ff01u64,
    0x0101ff01010101ffu64,
    0x0101ff0101010101u64,
    0x010100ffff000100u64,
    0x010100ffff010000u64,
    0x010100ff00ffff00u64,
    0x010100ff00ff00ffu64,
    0x010100ff0000ffffu64,
    0x010100ff000000ffu64,
    0x010100ff00000000u64,
    0x010100ff000001ffu64,
    0x010100ff00000101u64,
    0x010100ff0001ff00u64,
    0x010100ff00010000u64,
    0x010100ff00010001u64,
    0x010100ff000101ffu64,
    0x010100ff00010100u64,
    0x010100ff01ff0000u64,
    0x01010000ffff0001u64,
    0x01010000ffff0100u64,
    0x01010000ff00ffffu64,
    0x01010000ff00ff01u64,
    0x01010000ff000000u64,
    0x01010000ff0001ffu64,
    0x01010000ff010001u64,
    0x01010000ff010100u64,
    0x0101000000ffff01u64,
    0x0101000000ff0000u64,
    0x010100000000ff00u64,
    0x01010000000000ffu64,
    0x0101000000000000u64,
    0x0101000000000001u64,
    0x0101000000000100u64,
    0x0101000000010000u64,
    0x0101000000010101u64,
    0x0101000001ffff00u64,
    0x0101000001ff00ffu64,
    0x0101000001ff0000u64,
    0x0101000001ff0001u64,
    0x0101000001ff0100u64,
    0x010100000100ff01u64,
    0x0101000001000000u64,
    0x01010000010001ffu64,
    0x01010001ffff0000u64,
    0x01010001ff00ff00u64,
    0x01010001ff000001u64,
    0x01010001ff000101u64,
    0x01010001ff01ff00u64,
    0x01010001ff010000u64,
    0x0101000100ff00ffu64,
    0x0101000100ff0001u64,
    0x0101000100ff0101u64,
    0x010100010000ff01u64,
    0x0101000100000000u64,
    0x0101000100000001u64,
    0x01010001000001ffu64,
    0x010100010001ffffu64,
    0x010100010001ff01u64,
    0x0101000101ff0001u64,
    0x010100010100ffffu64,
    0x0101000101000000u64,
    0x0101000101000001u64,
    0x0101000101000100u64,
    0x010100010101ff00u64,
    0x01010001010100ffu64,
    0x0101000101010001u64,
    0x010101ffffffffffu64,
    0x010101ffffffff01u64,
    0x010101ffffff01ffu64,
    0x010101ffffff0101u64,
    0x010101ffff01ffffu64,
    0x010101ffff01ff01u64,
    0x010101ffff0101ffu64,
    0x010101ffff010101u64,
    0x010101ff0000ff00u64,
    0x010101ff000000ffu64,
    0x010101ff00000001u64,
    0x010101ff00000100u64,
    0x010101ff01ffffffu64,
    0x010101ff01ffff01u64,
    0x010101ff01ff01ffu64,
    0x010101ff01ff0101u64,
    0x010101ff01000000u64,
    0x010101ff0101ffffu64,
    0x010101ff0101ff01u64,
    0x010101ff010101ffu64,
    0x010101ff01010101u64,
    0x01010100ffff0000u64,
    0x01010100ff0000ffu64,
    0x01010100ff000100u64,
    0x01010100ff01ff00u64,
    0x01010100ff010000u64,
    0x0101010000ffff00u64,
    0x010101000000ffffu64,
    0x0101010000000000u64,
    0x0101010000000101u64,
    0x010101000001ff00u64,
    0x0101010000010001u64,
    0x0101010000010100u64,
    0x010101000100ffffu64,
    0x0101010001000001u64,
    0x01010101ffffffffu64,
    0x01010101ffffff01u64,
    0x01010101ffff01ffu64,
    0x01010101ffff0101u64,
    0x01010101ff01ffffu64,
    0x01010101ff01ff01u64,
    0x01010101ff0101ffu64,
    0x01010101ff010101u64,
    0x010101010000ff00u64,
    0x01010101000000ffu64,
    0x0101010100000001u64,
    0x0101010101ffffffu64,
    0x0101010101ffff01u64,
    0x0101010101ff01ffu64,
    0x0101010101ff0101u64,
    0x0101010101000000u64,
    0x010101010101ffffu64,
    0x010101010101ff01u64,
    0x01010101010101ffu64,
    0x0101010101010101u64,
];

#[cfg(test)]
mod tests {
    use super::*;

    enum Val {
        U32(u32),
        Str(&'static str),
        StrArray(Vec<&'static str>),
    }

    fn u32le(v: &mut Vec<u8>, x: u32) {
        v.extend_from_slice(&x.to_le_bytes());
    }

    fn u64le(v: &mut Vec<u8>, x: u64) {
        v.extend_from_slice(&x.to_le_bytes());
    }

    fn i64le(v: &mut Vec<u8>, x: i64) {
        v.extend_from_slice(&x.to_le_bytes());
    }

    fn str(v: &mut Vec<u8>, s: &str) {
        u64le(v, s.len() as u64);
        v.extend_from_slice(s.as_bytes());
    }

    /// 小さな GGUF v3 をバイト列で組み立てる
    fn build(vals: &[(&str, Val)], tens: &[(&str, u32, &[usize], Vec<u8>)], align: usize) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"GGUF");
        u32le(&mut v, 3);
        i64le(&mut v, tens.len() as i64);
        i64le(&mut v, vals.len() as i64);
        for (k, val) in vals {
            str(&mut v, k);
            match val {
                Val::U32(x) => {
                    u32le(&mut v, 4);
                    u32le(&mut v, *x);
                }
                Val::Str(s) => {
                    u32le(&mut v, 8);
                    str(&mut v, s);
                }
                Val::StrArray(a) => {
                    u32le(&mut v, 9);
                    u32le(&mut v, 8);
                    u64le(&mut v, a.len() as u64);
                    for s in a {
                        str(&mut v, s);
                    }
                }
            }
        }
        let mut off_at = Vec::new();
        for (name, ty, dims, _) in tens {
            str(&mut v, name);
            u32le(&mut v, dims.len() as u32);
            for d in *dims {
                i64le(&mut v, *d as i64);
            }
            u32le(&mut v, *ty);
            off_at.push(v.len());
            u64le(&mut v, 0);
        }
        let data_at = v.len().div_ceil(align) * align;
        v.resize(data_at, 0);
        for (at, (_, _, _, data)) in off_at.into_iter().zip(tens) {
            let off = v.len() - data_at;
            v[at..at + 8].copy_from_slice(&(off as u64).to_le_bytes());
            v.extend_from_slice(data);
            let pad = (align - (v.len() - data_at) % align) % align;
            v.resize(v.len() + pad, 0);
        }
        v
    }

    fn gguf(v: Vec<u8>) -> Gguf {
        let b: &'static [u8] = Box::leak(v.into_boxed_slice());
        Gguf::from_bytes(b, "test").unwrap()
    }

    #[test]
    fn parses_header_metadata_and_shape() {
        let data = (0..6u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let g = gguf(build(
            &[
                ("general.alignment", Val::U32(16)),
                ("tokenizer.chat_template", Val::Str("chat {input}")),
                ("tokenizer.ggml.tokens", Val::StrArray(vec!["<pad>", "a"])),
            ],
            &[("t", 0, &[2, 3], data)],
            16,
        ));
        assert_eq!(g.metadata("tokenizer.chat_template"), Some("chat {input}"));
        assert_eq!(g.metadata("general.alignment"), None); // 数値は metadata に出さない
        assert_eq!(g.metadata("nope"), None);
        assert_eq!(g.metadata_array("tokenizer.ggml.tokens").unwrap(), &["<pad>".to_owned(), "a".to_owned()]);
        // ggml の [2,3] は展開すると [3,2] の行優先バイト列になる
        let f = crate::model::cast::<f32>(g.tensor("t", "F32", &[3, 2]));
        assert_eq!(f, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn dequantizes_q8_0() {
        let q = |j: usize| [1i8, -1, 0, 2][j % 4];
        let mut b = vec![0u8; 34];
        b[..2].copy_from_slice(&0x4000u16.to_le_bytes()); // d = 2.0
        for (j, x) in (0..32).map(q).enumerate() {
            b[2 + j] = x as u8;
        }
        let g = gguf(build(&[], &[("q", 8, &[32], b)], 32));
        let f = crate::model::cast::<f32>(g.tensor("q", "F32", &[32]));
        for j in 0..32 {
            assert_eq!(f[j], q(j) as f32 * 2.0, "{j}");
        }
        let bf = crate::model::cast::<u16>(g.tensor("q", "BF16", &[32]));
        assert_eq!(bf[0], to_bf16(2.0));
        assert_eq!(bf[1], to_bf16(-2.0));
    }

    #[test]
    fn dequantizes_q2_0() {
        let mut b = vec![0u8; 18];
        b[..2].copy_from_slice(&0x4000u16.to_le_bytes()); // d = 2.0
        b[2..].fill(0b11_10_01_00); // q = 0,1,2,3 が繰り返し
        let g = gguf(build(&[], &[("q", 42, &[64], b)], 32));
        let f = crate::model::cast::<f32>(g.tensor("q", "F32", &[64]));
        for j in 0..64 {
            assert_eq!(f[j], [-2.0, 0.0, 2.0, 4.0][j % 4], "{j}");
        }
    }

    #[test]
    fn dequantizes_iq4_nl() {
        let mut b = vec![0u8; 18];
        b[..2].copy_from_slice(&0x4000u16.to_le_bytes()); // d = 2.0
        b[2] = 0x01; // 下位 4bit = 1 (-104)、上位 4bit = 0 (-127)
        let g = gguf(build(&[], &[("q", 20, &[32], b)], 32));
        let f = crate::model::cast::<f32>(g.tensor("q", "F32", &[32]));
        assert_eq!(f[0], -208.0);
        assert_eq!(f[16], -254.0);
        assert_eq!(f[1], -254.0);
        assert_eq!(f[31], -254.0);
    }

    #[test]
    fn rejects_wrong_shape() {
        let b = vec![0u8; 18];
        let g = gguf(build(&[], &[("q", 20, &[32], b)], 32));
        let r = std::panic::catch_unwind(|| g.tensor("q", "F32", &[16]));
        assert!(r.is_err());
    }

    const GG_IQ2XXS: usize = 0;
    const GG_KSIGNS_P: usize = 1024;
    const GG_IQ2XS: usize = 1536;
    const GG_IQ2S: usize = 3584;
    const GG_IQ1S: usize = 7680;
    const GG_KSIGNS: usize = 15872;
    const GG_IQ3XXS: usize = 16000;
    const GG_IQ3S: usize = 17024;
    const GG_IQ4NL: usize = 19072;

    fn tab_u32(tab: &[u8], off: usize, idx: usize) -> u32 {
        u32::from_le_bytes(tab[off + idx * 4..][..4].try_into().unwrap())
    }

    fn tab_iq1(tab: &[u8], idx: usize) -> [i8; 8] {
        let p = tab_u32(tab, GG_IQ1S, idx);
        std::array::from_fn(|j| [-1i8, 0, 1][((p >> (4 * j)) & 3) as usize])
    }

    fn tab_iq2(tab: &[u8], off: usize, idx: usize) -> [u8; 8] {
        let p = tab_u32(tab, off, idx);
        std::array::from_fn(|j| [8u8, 25, 43][((p >> (4 * j)) & 3) as usize])
    }

    /// CUDA の lane_dequant8 と同じ並び。レーン i (0..31) が 256 要素中 [8i, 8i+8) を返す。
    fn lane8(ty: u32, p: &[u8], tab: &[u8], i: usize) -> [f32; 8] {
        let u16at = |o: usize| u16::from_le_bytes([p[o], p[o + 1]]);
        let u32at = |o: usize| u32::from_le_bytes(p[o..][..4].try_into().unwrap());
        let sign = |s: u8, j: usize| if s & (1 << j) != 0 { -1.0 } else { 1.0 };
        let sign_p = |sidx: usize, j: usize| if (tab_u32(tab, GG_KSIGNS_P, sidx) >> (4 * j + 2)) & 1 != 0 { -1.0 } else { 1.0 };
        match ty {
            19 => {
                let d = f16(u16at(0));
                let qh = u16at(34 + 2 * (i / 4));
                let dl = d * (2.0 * ((qh >> 12) & 7) as f32 + 1.0);
                let delta = if qh & 0x8000 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
                let idx = p[2 + 4 * (i / 4) + i % 4] as usize | ((((qh >> (3 * (i % 4))) & 7) as usize) << 8);
                let g = tab_iq1(tab, idx);
                std::array::from_fn(|j| dl * (g[j] as f32 + delta))
            }
            29 => {
                let s = |k: usize| u16::from_le_bytes([p[48 + 2 * k], p[49 + 2 * k]]);
                let bits = (s(0) >> 12) | ((s(1) >> 8) & 0x00f0) | ((s(2) >> 4) & 0x0f00) | (s(3) & 0xf000);
                let d = f16(bits);
                let (ib, l) = (i / 4, i % 4);
                let v = s(ib / 2);
                let dl = d * (2.0 * ((v >> (6 * (ib % 2) + 3 * (l / 2))) & 7) as f32 + 1.0);
                let (q0, q1) = (p[32 + 2 * ib], p[33 + 2 * ib]);
                let idx = match l {
                    0 => p[4 * ib] as usize | ((q0 as usize) << 8 & 0x700),
                    1 => p[4 * ib + 1] as usize | ((q0 as usize) << 4 & 0x700),
                    2 => p[4 * ib + 2] as usize | ((q1 as usize) << 8 & 0x700),
                    _ => p[4 * ib + 3] as usize | ((q1 as usize) << 4 & 0x700),
                };
                let delta = match l {
                    0 => {
                        if q0 & 0x08 != 0 {
                            -IQ1S_DELTA
                        } else {
                            IQ1S_DELTA
                        }
                    }
                    1 => {
                        if q0 & 0x80 != 0 {
                            -IQ1S_DELTA
                        } else {
                            IQ1S_DELTA
                        }
                    }
                    2 => {
                        if q1 & 0x08 != 0 {
                            -IQ1S_DELTA
                        } else {
                            IQ1S_DELTA
                        }
                    }
                    _ => {
                        if q1 & 0x80 != 0 {
                            -IQ1S_DELTA
                        } else {
                            IQ1S_DELTA
                        }
                    }
                };
                let g = tab_iq1(tab, idx);
                std::array::from_fn(|j| dl * (g[j] as f32 + delta))
            }
            16 => {
                let d = f16(u16at(0));
                let (ib, l) = (i / 4, i % 4);
                let (a0, a1) = (u32at(2 + 8 * ib), u32at(6 + 8 * ib));
                let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                let aux: Vec<u8> = a0.to_le_bytes().into_iter().chain(a1.to_le_bytes()).collect();
                let g = tab_iq2(tab, GG_IQ2XXS, aux[l] as usize);
                let sidx = ((a1 >> (7 * l)) & 127) as usize;
                std::array::from_fn(|j| db * g[j] as f32 * sign_p(sidx, j))
            }
            17 => {
                let d = f16(u16at(0));
                let (ib, l) = (i / 4, i % 4);
                let sc = p[66 + ib];
                let db = d * (0.5 + (if l < 2 { sc & 0xf } else { sc >> 4 }) as f32) * 0.25;
                let v = u16at(2 + 2 * (4 * ib + l));
                let g = tab_iq2(tab, GG_IQ2XS, (v & 511) as usize);
                let sidx = (v >> 9) as usize;
                std::array::from_fn(|j| db * g[j] as f32 * sign_p(sidx, j))
            }
            22 => {
                let d = f16(u16at(0));
                let (ib, l) = (i / 4, i % 4);
                let sc = p[74 + ib];
                let db = d * (0.5 + (if l < 2 { sc & 0xf } else { sc >> 4 }) as f32) * 0.25;
                let idx = p[2 + 4 * ib + l] as usize | ((p[66 + ib] as usize) << (8 - 2 * l) & 0x300);
                let g = tab_iq2(tab, GG_IQ2S, idx);
                let s = p[2 + 32 + 4 * ib + l];
                std::array::from_fn(|j| db * g[j] as f32 * sign(s, j))
            }
            18 => {
                let d = f16(u16at(0));
                let (sub, l) = (i / 4, i % 4);
                let a = u32at(66 + 4 * sub);
                let db = d * (0.5 + (a >> 28) as f32) * 0.5;
                let g1 = tab_u32(tab, GG_IQ3XXS, p[2 + 8 * sub + 2 * l] as usize).to_le_bytes();
                let g2 = tab_u32(tab, GG_IQ3XXS, p[2 + 8 * sub + 2 * l + 1] as usize).to_le_bytes();
                let s = tab[GG_KSIGNS + ((a >> (7 * l)) & 127) as usize];
                std::array::from_fn(|j| {
                    let (g, k) = if j < 4 { (g1[j], j) } else { (g2[j - 4], j) };
                    db * g as f32 * sign(s, k)
                })
            }
            21 => {
                let d = f16(u16at(0));
                let (sub, l) = (i / 4, i % 4);
                let h = p[66 + sub] as usize;
                let at = 8 * sub + 2 * l;
                let i1 = p[2 + at] as usize | ((h << (8 - 2 * l)) & 256);
                let i2 = p[2 + at + 1] as usize | ((h << (7 - 2 * l)) & 256);
                let g1 = tab_u32(tab, GG_IQ3S, i1).to_le_bytes();
                let g2 = tab_u32(tab, GG_IQ3S, i2).to_le_bytes();
                let s = p[74 + 4 * sub + l];
                let db = d * (1.0 + 2.0 * ((p[106 + sub / 2] >> (4 * (sub % 2))) & 0xf) as f32);
                std::array::from_fn(|j| {
                    let (g, k) = if j < 4 { (g1[j], j) } else { (g2[j - 4], j) };
                    db * g as f32 * sign(s, k)
                })
            }
            42 => {
                let (blk, j) = (i / 8, (i % 8) * 8);
                let d = f16(u16at(blk * 18));
                std::array::from_fn(|k| {
                    let b = p[blk * 18 + 2 + (j + k) / 4];
                    ((b >> (2 * ((j + k) % 4))) & 3) as f32 - 1.0
                })
                .map(|v| v * d)
            }
            20 => {
                let (blk, q) = (i / 4, i % 4);
                let d = f16(u16at(blk * 18));
                let kv = &tab[GG_IQ4NL..];
                std::array::from_fn(|k| {
                    let b = p[blk * 18 + 2 + (q % 2) * 8 + k];
                    let v = if q < 2 { b & 0xf } else { b >> 4 };
                    d * (kv[v as usize] as i8) as f32
                })
            }
            _ => panic!("未対応 {ty}"),
        }
    }

    /// CUDA の gg_row と同じ順で内積を取る (FF=1152 の端数も読む)
    fn row_dot(ty: u32, raw: &[u8], tab: &[u8], x: &[f32]) -> f32 {
        let (blk, gb) = layout(ty).unwrap();
        let per = gb * (256 / blk);
        let groups = x.len() / 256;
        let mut acc = 0.0;
        let add = |g: usize, lim: usize, acc: &mut f32| {
            for i in 0..32 {
                if i * 8 >= lim {
                    continue;
                }
                let v = lane8(ty, &raw[g * per..], tab, i);
                for (j, w) in v.into_iter().enumerate() {
                    if i * 8 + j < lim {
                        *acc += w * x[g * 256 + i * 8 + j];
                    }
                }
            }
        };
        for g in 0..groups {
            add(g, 256, &mut acc);
        }
        let tail = x.len() - groups * 256;
        if tail > 0 && matches!(ty, 42 | 20) {
            add(groups, tail, &mut acc);
        }
        acc
    }

    /// CUDA と同じ 256 要素グループ分割で、各行の全要素が decode_row と一致することを確かめる
    #[test]
    fn gpu_lane_dequant_matches_cpu() {
        let tab = gpu_tables();
        let mut seed = 0x1234_5678u64;
        let mut rand = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u8
        };
        for ty in [19u32, 29, 16, 17, 22, 18, 21, 42, 20] {
            let (_, gb) = layout(ty).unwrap();
            for n in [256usize, 1152] {
                let row_bytes = n / layout(ty).unwrap().0 * gb;
                let raw: Vec<u8> = (0..row_bytes).map(|_| rand()).collect();
                let mut want = vec![0f32; n];
                decode_row(ty, &raw, &mut want, "test");
                for (g, chunk) in raw.chunks(gb * (256 / layout(ty).unwrap().0)).enumerate() {
                    let lim = (n - g * 256).min(256);
                    for i in 0..32 {
                        if i * 8 >= lim {
                            continue;
                        }
                        let got = lane8(ty, chunk, &tab, i);
                        for (j, v) in got.into_iter().enumerate() {
                            assert_eq!(v, want[g * 256 + i * 8 + j], "ty {ty} n {n} g {g} i {i} j {j}");
                        }
                    }
                }
            }
        }
    }

    /// CUDA の gg_group_bytes (gpu.cu) を写したもの。ここが layout とズレると GPU dequant が
    /// ブロック境界を読み違えて NaN になる (IQ1_M を 50 バイトとしたときに実際に発生)。
    fn cuda_group_bytes(ty: u32) -> usize {
        match ty {
            19 => 50,
            29 => 56, // IQ1_M: qs[32] + qh[16] + scales[8]
            16 => 66,
            17 => 74,
            22 => 82,
            18 => 98,
            21 => 110,
            42 => 72,
            _ => 144, // IQ4_NL
        }
    }

    #[test]
    fn cuda_group_bytes_match_layout() {
        for ty in [19u32, 29, 16, 17, 22, 18, 21, 42, 20] {
            let (blk, bytes) = layout(ty).unwrap();
            assert_eq!(cuda_group_bytes(ty), bytes * (QK_K / blk), "ty {ty}: CUDA と layout のブロックサイズが違う");
        }
    }

    /// gpu.cu の gg_neg4 を写したもの: 符号のビット s が立つバイトを負にする
    fn neg4(g: u32, s: u32) -> u32 {
        let b = ((s & 15).wrapping_mul(0x0101_0101) & 0x0804_0201).wrapping_add(0x7f7f_7f7f);
        let one = (b >> 7) & 0x0101_0101;
        (g ^ one.wrapping_mul(0xff)).wrapping_add(one)
    }

    #[test]
    fn neg4_negates_flagged_bytes() {
        let g = [8u8, 25, 43, 127];
        for s in 0..16u32 {
            let got = neg4(u32::from_le_bytes(g), s).to_le_bytes();
            for j in 0..4 {
                let want = if s >> j & 1 == 1 { -(g[j] as i8) } else { g[j] as i8 };
                assert_eq!(got[j] as i8, want, "s {s:04b} j {j}");
            }
        }
    }

    /// down の行 (FF=1152) の端数 128 要素を含めて、GPU と同じ内積が CPU の展開と一致する
    #[test]
    fn gpu_row_dot_matches_cpu() {
        let tab = gpu_tables();
        let mut seed = 0x9abc_def0u64;
        let mut rand = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u8
        };
        let n = FF;
        let x: Vec<f32> = (0..n).map(|_| rand() as f32 / 64.0 - 2.0).collect();
        for ty in [42u32, 20, 21, 29] {
            let (blk, gb) = layout(ty).unwrap();
            let mut raw: Vec<u8> = (0..n / blk * gb).map(|_| rand()).collect();
            // f16 の d を 2.0 に固定して、無限大や NaN が出ないようにする
            for b in raw.chunks_mut(gb) {
                b[..2].copy_from_slice(&0x4000u16.to_le_bytes());
            }
            let mut w = vec![0f32; n];
            decode_row(ty, &raw, &mut w, "test");
            let got = row_dot(ty, &raw, &tab, &x);
            // 256 要素のブロックの形式 (IQ3_S) は CPU も端数を読まないので、こちらも同じ範囲だけ見る
            let lim = if matches!(ty, 42 | 20) { n } else { n / 256 * 256 };
            let want: f32 = w[..lim].iter().zip(&x[..lim]).map(|(a, b)| a * b).sum();
            assert!((got - want).abs() <= want.abs().max(1.0) * 1e-4, "ty {ty}: {got} != {want}");
        }
    }

    #[test]
    fn repack_planar_matches_decode() {
        let mut seed = 0x1357_2468u64;
        let mut rand = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u8
        };
        let (exps, rows, cols) = (2usize, 4usize, 128usize);
        for ty in [20u32] {
            let blk_elems = 32;
            let nb = cols / blk_elems;
            let row_bytes = nb * 18;
            let exp_bytes = rows * row_bytes;
            let mut raw: Vec<u8> = (0..exps * exp_bytes).map(|_| rand()).collect();
            for b in raw.chunks_mut(18) {
                b[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // f16 1.0
            }
            let planar = repack_planar(&raw, ty, rows, cols);
            for e in 0..exps {
                let w_exp = &planar[e * exp_bytes..];
                let (qs_plane, d_plane) = w_exp.split_at(rows * nb * 16);
                for r in 0..rows {
                    let mut want = vec![0f32; cols];
                    decode_row(ty, &raw[e * exp_bytes + r * row_bytes..][..row_bytes], &mut want, "planar_test");
                    let qs = &qs_plane[r * nb * 16..];
                    let ds = &d_plane[r * nb * 2..];
                    for k in (0..cols).step_by(8) {
                        let d = f16(u16::from_le_bytes([ds[(k / blk_elems) * 2], ds[(k / blk_elems) * 2 + 1]]));
                        let w = u32::from_le_bytes(qs[(k / 8) * 4..][..4].try_into().unwrap());
                        let got: [i8; 8] = core::array::from_fn(|j| KVALUES_IQ4NL[((w >> (4 * j)) & 15) as usize]);
                        for j in 0..8 {
                            assert_eq!(got[j] as f32 * d, want[k + j], "ty {ty} e {e} r {r} k {k} j {j}");
                        }
                    }
                }
            }
        }
    }
}

//! GPU (CUDA) 版の順伝播。計算の順序は model.rs の CPU 版と同じ。
//! 20〜23層の MXFP8 expert は VRAM に載らないので CPU で計算する。GGUF の expert は量子化したまま VRAM に載せ、カーネルが直接 dequant する。埋め込み表も CPU に置く。
//! 生成 (forward) は1トークンずつで、カーネル列を CUDA Graph に記録して再生する。
//! prefill は最大 TMAX トークンをまとめて処理し、重みを読む回数をトークン数で割る。

use crate::model::{self, BLOCK, CORE, D, EXTENT, FF, GLOBAL_LAYERS, Layer, MXFP8_FROM, Model, N_EXP, N_LAYER, N_SLOT, PASSES, TOP_K, VOCAB, W};
use cudarc::driver::{CudaContext, CudaEvent, CudaFunction, CudaGraph, CudaModule, CudaStream, result, sys};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

/// global 層の KV キャッシュを VRAM に置ける文脈の長さ。KV は bf16 で、8192 トークンで global 層 268 MB、SWA 層のリング 250 MB。
/// 文脈長 (Gpu::new の ctx) がこれより長いと、global 層の KV を GPU から直接読める主記憶 (ページ固定) に置く。
/// 1 位置あたり 8 スロット x (K + V) x 2 KB = 32 KB で、256K トークンなら 8.6 GB。
/// ponytail: 主記憶の KV は bf16 のまま。8 ビットにすれば量も生成時の読み出しも半分になる
pub const VRAM_CTX: usize = 8192;

/// prefill で一度に処理するトークン数の上限
pub const TMAX: usize = 1536;
/// 複数ストリーム時の prefill チャンク上限 (SWA リングの VRAM を抑えつつ、他ストリームの待ち時間を短くする)
const PREFILL_MULTI: usize = 512;

/// 単一ストリーム時の SWA 層の KV リングバッファの行数。バッチの全トークンを書いてから注意を計算するので、窓幅に TMAX を足す
const RING: usize = EXTENT + TMAX;
/// gemm_sk_i8 で、expert 1つの割り当てを分けるブロックの数 (gpu.cu の SKI と同じ)
const SKI: usize = 4;
/// gemm_sk_grouped で、expert 1つの割り当てを分けるブロックの数 (gpu.cu の SKP と同じ)
const SKP: usize = 8;

/// 投機的デコードで一度に検証するトークン数の上限
pub const SPEC_T: usize = 8;

/// 下書きモデルが読む層出力のスロット (層の適用の 4, 22, 40 番目)
const TAP_SLOTS: [usize; 3] = [4, 28, 46];

type P = u64; // デバイスのポインタ

trait Arg {
    fn bits(self) -> u64;
}
impl Arg for u64 {
    fn bits(self) -> u64 {
        self
    }
}
impl Arg for i32 {
    fn bits(self) -> u64 {
        self as u32 as u64
    }
}
impl Arg for f32 {
    fn bits(self) -> u64 {
        self.to_bits() as u64
    }
}

trait Grid {
    fn dims(self) -> (u32, u32);
}
impl Grid for usize {
    fn dims(self) -> (u32, u32) {
        (self as u32, 1)
    }
}
impl Grid for i32 {
    fn dims(self) -> (u32, u32) {
        (self as u32, 1)
    }
}
impl Grid for (usize, usize) {
    fn dims(self) -> (u32, u32) {
        (self.0 as u32, self.1 as u32)
    }
}

macro_rules! k {
    ($g:expr, $name:expr, $grid:expr, $block:expr, $smem:expr; $($a:expr),* $(,)?) => {
        $g.launch($name, Grid::dims($grid), $block as u32, $smem as u32, &[$(Arg::bits($a)),*])
    };
}

struct GCtrl {
    down: M,
    gf: M, // [gain; forget] を縦に並べた [2D, RANK]。GGUF なら Q8
}

struct GLayer {
    global: bool,
    norms: P, // [3][D]。SWA は attn_norm 1本
    attn_query: P,
    mlp_query: P,
    msg_query: P,
    wq: M,    // [wq; wr; gate_attn; sink] (通常) または [wq; gate_attn] (Q8、wq_bf != 0 のとき)
    wq_bf: P, // global 層で wq/gate_attn が Q8、wr/sink が BF16 のときの [wr; sink] (408 行 BF16)。0 なら未使用
    wk: M,    // [wk; k_dyn]
    wv: M,    // [wv; v_dyn]
    wo: M,
    q_clip: P,
    rel_clip: P,
    rel_proj: P,
    k_conv: P,
    v_conv: P,
    attn_conv: P,
    mlp_conv: P,
    mlp_norm: P,
    router: P,
    router_bias: P,
    ctrl: Vec<GCtrl>,
    experts: GExperts,
}

/// 主記憶に写した文脈。tokens の続きから生成を再開できる
#[derive(Clone, Default)]
pub struct KvSnap {
    pub tokens: Vec<u32>,
    pub head: bool,                 // tools と system までの記録。会話が変わっても使うので、続きの記録に置き換えない
    pub has_draft: bool,            // fixed の末尾に下書きモデルの文脈が含まれているか
    pub(crate) fixed: Vec<u8>,      // SWA 層のリング、畳み込みの状態、QSA の k_tail、(has_draft なら) 下書きモデルの文脈
    pub(crate) rows: Vec<Vec<u8>>,  // global 層の K, V (1 位置 kv_bytes バイト)
    pub(crate) qsa_k: Vec<Vec<u8>>, // QSA 有効時の圧縮キー k_comp (1 ブロック 256 バイト、層ごと)
}

impl KvSnap {
    pub fn bytes(&self) -> usize {
        self.fixed.len() + self.rows.iter().map(Vec::len).sum::<usize>() + self.qsa_k.iter().map(Vec::len).sum::<usize>()
    }

    /// 増分保存のベースとして、global KV (`rows`)・QSA 圧縮キー (`qsa_k`)・トークン列だけを複製する。
    /// `fixed` は直後の `save_kv_stream` で全上書きされるため複製しない
    pub fn clone_prefix_base(&self) -> Self {
        Self { tokens: self.tokens.clone(), head: false, has_draft: false, fixed: Vec::new(), rows: self.rows.clone(), qsa_k: self.qsa_k.clone() }
    }
}

/// リングバッファ (行数 `ring`、1 行 `row_bytes` バイト) に位置 0..n を `pos % ring` で書いたとき、
/// 直近 `win` 位置 (最大 `n.min(win)` 行) が入っている VRAM の連続区間 (最大 2 つ) を追加する
pub(crate) fn ring_regions(base: P, ring: usize, win: usize, n: usize, row_bytes: usize, out: &mut Vec<(P, usize)>) {
    let keep = n.min(win).min(ring);
    if keep == 0 {
        return;
    }
    if keep == ring {
        out.push((base, ring * row_bytes));
        return;
    }
    let lo = n - keep;
    let start = lo % ring;
    let first = keep.min(ring - start);
    out.push((base + (start * row_bytes) as u64, first * row_bytes));
    let second = keep - first;
    if second > 0 {
        out.push((base, second * row_bytes));
    }
}

/// 本体の行列。q8 なら [行ごとの f32 スケール; int8 [rows][cols]] (SQ 形式の Q8_ROW)、そうでなければ BF16
#[derive(Clone, Copy)]
struct M {
    p: P,
    q8: bool,
}

/// Q8 の行列のバイト列を作る。Q8_ROW でない部分 (sink や k_dyn など) は行ごとに量子化する。
/// 64 行より大きい部分が Q8_ROW でなければ (精度のために BF16 で置かれた行列) None を返し、BF16 のままにする
fn q8_mat(parts: &[(Option<&'static [u8]>, W)], cols: usize) -> Option<Vec<u8>> {
    if parts.iter().any(|&(q, w)| q.is_none() && w.len() / cols > 64) {
        return None;
    }
    let (mut sc, mut q) = (vec![], vec![]);
    for &(raw, w) in parts {
        let rows = w.len() / cols;
        match raw {
            Some(r) => {
                sc.extend_from_slice(&r[..rows * 4]);
                q.extend_from_slice(&r[rows * 4..rows * 4 + rows * cols]);
            }
            None => {
                let b = q8_bf16(&[w], cols);
                sc.extend_from_slice(&b[..rows * 4]);
                q.extend_from_slice(&b[rows * 4..]);
            }
        }
    }
    sc.extend(q);
    Some(sc)
}

/// BF16 の行列を行ごとに Q8 にする (並びは q8_mat と同じ)
fn q8_bf16(parts: &[W], cols: usize) -> Vec<u8> {
    let (mut sc, mut q) = (vec![], vec![]);
    for row in parts.iter().flat_map(|w| w.chunks(cols)) {
        let f = model::bf_vec(row);
        let s = f.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
        sc.extend_from_slice(&s.to_le_bytes());
        q.extend(f.iter().map(|&x| if s > 0.0 { (x / s).round() as i8 as u8 } else { 0 }));
    }
    sc.extend(q);
    sc
}

#[derive(Clone, Copy)]
enum GExperts {
    Fp4([P; 6]),                                                      // w13, s13, a13, w2, s2, a2
    Sk { tab: P, ixd: P, tq: bool, sf4_ids: P, n_sf4: usize }, // SQ 形式。tab は行列ごとの SkMat、ixd は活性の逆スケール [128][FF]。sf4_ids は SF4 expert の番号表
    Gg { w13: P, w2: P, ty13: u32, ty2: u32, row13: i32, row2: i32 }, // GGUF。量子化バイト列を GPU で直接読む
    Host,                                                      // MXFP8 など。CPU と分担する
}

struct GSlot {
    kc: P,
    vc: P,
    host: Option<[usize; 2]>, // KV が主記憶にあれば、その K と V の主記憶側のアドレス
    hist: [P; 4],             // k, v, attn 出力, mlp 出力
    seq: [P; 4],              // 検証のバッチの [直前の入力3つ; 入力 SPEC_T 個]。外れた下書きを捨てるとき hist を戻す
}

/// prefill の QSA スコアリングを一度に処理するグループ数 (16 トークン x 16 = 256 トークン単位)。
/// 1M 文脈でもスコア作業領域を 16.8 MB に抑える
const QSA_G_WAVE: usize = 16;

struct GQsaLayer {
    wq: P,       // [512, D] FP16
    wk: P,       // [128, D] FP16
    q_norm_w: P, // [128] F32
    k_norm_w: P, // [128] F32
    w_head: P,   // [4] F32
    k_comp: P,   // [n_streams][max_blocks][128] FP16
    k_tail: P,   // [n_streams][4][D] F32
    k_seq: P,    // [3 + SPEC_T][D] F32 (投機的デコードの rewind 用)
}

struct GQsa {
    layers: Vec<GQsaLayer>,
    slot_fidx: [Option<usize>; N_SLOT],
    rewind_tabs: Vec<P>, // ストリームごとの qsa_rewind 用 (k_seq, k_tail) 表
    max_blocks: usize,
    k_blocks: usize,
    sink_blocks: usize,
    local_blocks: usize,
    rope_theta: f32,
    s_qidx: P,   // [SPEC_T][512] F32
    s_scores: P, // [s_g][max_blocks] F32
    s_sel: P,    // [SPEC_T][k_blocks] i32
    b_kmean: P,  // [TMAX / 4 + 1][D] F32
    b_kraw: P,   // [TMAX / 4 + 1][128] F32
    b_qraw: P,   // [TMAX][512] F32
    b_qidx: P,   // [TMAX][512] F32
    b_scores: P, // [QSA_G_WAVE][max_blocks] F32
    b_sel: P,    // [TMAX.div_ceil(16)][k_blocks] i32
    h_sel_local: P,
    h_blk_pos: P,
}

// cap トークン分の作業領域。並びは gpu.cu の先頭に書いたとおり [種類][T][要素]。
// 生成と検証 (T <= SPEC_T) 用の小さい組と、prefill 用の大きい組がある。大きい組は expert の枠と同じ場所に置き、prefill の間は枠を空にする
struct Bufs {
    cap: usize,
    x: P,
    pos: P,    // i32。バッチの先頭トークンの位置。カーネルはここから読む
    blocks: P, // [8][T][D]
    prelude: P,
    bank: P, // [2][T][D]
    msgs: P, // [4][T][D]。T <= SPEC_T なら、ループの 12 層分を周の始めにまとめて作るので [12][4][T][D]
    inp: P,  // [3][T][D]
    qx: P,
    kx: P,
    vx: P,
    kp: P,
    vp: P,
    o: P,
    a: P,
    h: P,
    y: P,
    cat: P,
    g: P,
    gf: P,
    rl: P,
    ids: P,
    wts: P,
    act: P, // [T*8][FF]
    gu: P,  // [T*8][2FF]
    yd: P,  // [T*8][D]
    order: P,
    off: P,
    part: P, // [24][NSPLIT][HD + 2]。生成時の注意の部分結果
    logits: P,
    taps: P,       // [4][cap][D]。下書きモデルが読む、スロット 4, 28, 46 の層出力と最後の正規化の出力
    amax: P,       // [SPEC_T] i32。検証のバッチの各行の、最大の logits の位置
    logits_all: P, // [SPEC_T][201024]
    acc: P,        // [cap][24][HD + 2]。主記憶の KV の塊ごとに足し込む注意の途中結果
    done: P,       // u32 [SPEC_T * 24 + 1]。最後に終わったブロックを決める数 (attn_part のヘッドごと、router_topk)。使い終わると 0 に戻る
    best: P,       // u64 [SPEC_T]。行ごとの最大の logits の (値, 位置) を並べたもの (softcap か mv_iq4xs が書く)
    route: P,      // 生成の 20〜23層で、GPU で計算する枠 (CPU との受け渡しの route を写したもの、u32 x 12)
    rms: P,        // (T <= SPEC_T) RMS の逆数 [種類][T]: [0..3] 注意の入力、[3] FFN の入力、[4..52] ループ 12 層のメッセージ
    ctrl_ss: P,    // (T <= SPEC_T、Q8 の control) ctrl_up_q8 のブロックごとの二乗和 [36][3 * SPEC_T]
    ctrl_done: P,  // u32。ctrl_up_q8 の終わったブロックの数。使い終わると 0 に戻る
    relb: P,       // (prefill) [T][24][EXTENT]。相対位置のバイアス
    q8: P,         // (prefill の Q8 の行列積と GGUF の生成の expert) int8 に量子化した活性 [T][cols] と、64 要素ごとのスケール (f32)
    aq: P,         // (SQ 形式の prefill) int8 にした down の入力 [T*8][FF] と、32 要素ごとのスケール (f32)
}

const QX: usize = 3072 + 384 + 3072 + 24;
/// (T <= SPEC_T) attn_part がキーの範囲を分ける数 (gpu.cu の NSPLIT と同じ)
const NSPLIT: usize = 16;

impl Bufs {
    /// t トークン分をとる。alloc(バイト数) が場所を返す。acc は主記憶の KV 用の途中結果をとるか
    /// sq (SQ 形式) の prefill では、gate/up の出力 (gu) は使わず、act は f16 なので半分でよい。relb は QSA 疎注意のときのみ必要
    fn new(t: usize, acc: bool, sq: bool, gg: bool, qsa: bool, mut alloc: impl FnMut(usize) -> P) -> Self {
        let sqp = sq && t > SPEC_T;
        let mut fz = |n: usize| alloc(n * 4);
        Bufs {
            cap: t,
            x: fz(t * D),
            pos: fz(2 * SPEC_T), // [0..SPEC_T]: 位置、[SPEC_T..2*SPEC_T]: 複数ストリーム時のストリーム番号
            blocks: fz(8 * t * D),
            prelude: fz(t * D),
            bank: fz(2 * t * D),
            msgs: fz(if t <= SPEC_T { (CORE.1 - CORE.0) * 4 * t * D } else { 4 * t * D }),
            inp: fz(3 * t * D),
            qx: fz(t * QX),
            kx: fz(t * (1024 + 32)),
            vx: fz(t * (1024 + 32)),
            kp: fz(t * 1024),
            vp: fz(t * 1024),
            o: fz(t * 3072),
            a: fz(t * D),
            h: fz(t * D),
            y: fz(t * D),
            cat: fz(t * 2 * D),
            g: fz(t * 64 * 3), // T <= SPEC_T では control 3つ分 [j][T][64]
            gf: fz(t * 2 * D),
            rl: fz(t * 128),
            ids: fz(t * TOP_K),
            wts: fz(t * TOP_K),
            act: fz(if sqp { t * TOP_K * FF / 2 } else { t * TOP_K * FF }),
            gu: if sqp { 0 } else { fz(t * TOP_K * 2 * FF) },
            yd: fz(t * TOP_K * D),
            order: fz(t * TOP_K),
            off: fz(2 * N_EXP + 2), // moe_sort の off と、使われた expert の数と番号
            logits: fz(201024),
            part: fz(SPEC_T * 24 * NSPLIT * 130),
            taps: fz(4 * t * D),
            amax: fz(SPEC_T),
            logits_all: fz(SPEC_T * 201024),
            acc: if acc { fz(t * 24 * 130) } else { 0 },
            done: fz(SPEC_T * 24 + 1),
            best: fz(2 * SPEC_T),
            route: fz(16),
            rms: fz(64 * SPEC_T),
            ctrl_ss: fz(D / 64 * 3 * SPEC_T),
            ctrl_done: fz(1),
            relb: if t > SPEC_T && qsa { fz(t * 24 * EXTENT) } else { 0 },
            q8: fz(t * (2 * D) / 4 + t * (2 * D) / 64), // control の down (列 2D) が最大
            aq: if sqp || gg { fz(t * TOP_K * FF / 4 + t * TOP_K * FF / 32) } else { 0 },
        }
    }
}

pub struct Gpu {
    cpu: &'static Model,
    _ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    _module: Arc<CudaModule>,
    f: HashMap<&'static str, CudaFunction>,
    layers: Vec<GLayer>,
    slots: Vec<GSlot>,
    unembed: P,
    unembed_s6: P,    // (SQ 形式) 出力層の S6_K を並べ直したもの。0 なら unembed (BF16) を使う
    unembed_iq4xs: P, // (GGUF) 出力層の IQ4_XS。0 でなければ unembed (BF16) の代わりに使う
    norm: P,
    output_query: P,
    msg_queries: P, // ループの 12 層の msg_query を並べたもの [12][4][D]
    rot: [P; 4],    // トレリスの expert の入力側の回転 (D の符号, D の q, FF の符号, FF の q)。tq.rs の Rot
    gg_tab: P,      // GGUF の格子表。gpu.cu の GG_* オフセットで参照する
    small: Bufs,
    big: Bufs, // expert の枠と同じ場所
    n_streams: usize,
    ring: usize,               // SWA 層の KV リングバッファの行数
    prefill_chunk: usize,      // prefill 1 チャンクの上限 (1 ストリーム時は TMAX、複数時は PREFILL_MULTI)
    pos: Vec<usize>,           // ストリームごとの位置 [n_streams]
    kv_pin: usize,             // KV を主記憶へ写すときに経由するページ固定メモリ (PIN バイト、前後半分をダブルバッファで使う)
    kv_events: [CudaEvent; 2], // KV のバッチ転送でダブルバッファの完了を待つイベント
    kv_bytes: usize,           // global 層の KV の 1 位置のバイト数 (K か V の片方)。bf16 なら 2048、FP8 なら 1024
    ctx: usize,
    // T トークン分の GPU の処理を、CPU で MoE を計算する所で区切って記録した CUDA Graph。(T, mode, stream_key) ごと
    graphs: RefCell<HashMap<(usize, u8, u8), (Vec<CudaGraph>, Vec<usize>)>>,
    recording: RefCell<Vec<CudaGraph>>,
    rewind_tabs: Vec<P>, // ストリームごとの、conv_rewind に渡す (seq, hist, ch) の表
    capturing: Cell<bool>,
    stamps: RefCell<Vec<&'static str>>, // (OCTO_STAMP) 時刻を書いた順のカーネル名
    stamp_buf: P,
    // prefill で、20〜23層の MXFP8 expert の一部を PCIe で送って GPU で計算するための送信用ストリームと置き場
    copy: Arc<CudaStream>,
    staging: [P; 2],
    up_done: [CudaEvent; 2],
    comp_done: [CudaEvent; 2],
    xc: RefCell<XCache>,
    fill_done: CudaEvent, // 枠への転送の終わり
    // 生成の 20〜23層の MoE で CPU と受け渡す、GPU から直接読み書きできる主記憶 (GPU 側, 主記憶側のアドレス)。層ごとに HX バイト
    hx: (P, usize),
    // 生成の入力 (x, 位置) と結果 (旗, 最大の位置, logits) を受け渡す主記憶。HIO_* の並び。転送エンジンを使わないので、枠への大きい転送の後ろで待たされない
    hio: (P, usize),
    vhio: (P, usize),
    // 生成で、主記憶の KV への注意を CPU と受け渡す主記憶 (GPU 側, 主記憶側のアドレス)。スロットごとに ha_stride バイト。KV が VRAM に載るなら使わない
    ha: (P, usize),
    ha_stride: usize,
    qsa: Option<GQsa>,
    host_seq: RefCell<Vec<HostEv>>, // 1トークンのグラフが CPU を待つ順番
    moe_seq: RefCell<Vec<usize>>,   // グラフを切った順番の MoE の層番号 (GPU カーネルの無い形式だけ)
    token_done: CudaEvent,          // 生成の1トークン分の CUDA Graph の終わり
}

/// 生成のグラフが CPU に頼む処理
#[derive(Clone, Copy)]
enum HostEv {
    Attn(usize),      // スロット番号
    Moe(usize, bool), // (層番号, GGUF なら true。false なら 20 層からの番号)
}

/// prefill で1回に PCIe で送る MXFP8 expert の数。置き場は2つあり、片方を送るあいだにもう片方で計算する
const GROUP: usize = 8;
// MXFP8 の expert 1個あたりのバイト数
const W13: usize = 2 * FF * D;
const S13: usize = W13 / 32;
const W2: usize = D * FF;
const S2: usize = W2 / 32;
/// expert 1個分の枠 [w13 | s13 | w2 | s2] のバイト数
const XSLOT: usize = W13 + S13 + W2 + S2;
/// 枠の使用回数を、1トークンごとにこの割合に減らす。直近によく選ばれた expert を残す
const XDECAY: f32 = 0.95;
/// 1層の計算のあとに入れ替える枠の数の上限 (1つ 8.2 MB を PCIe で送る)
const XFILLS: usize = 2;
/// 枠を確保したあとに残す VRAM。Windows (WDDM) は VRAM が足りなくなると主記憶へ退避させ、何倍も遅くなる
const VRAM_MARGIN: usize = 150 << 20;
/// KV を GPU に置くか決めるときに見込む余裕。CUDA の確保の丸めやカーネルの読み込みで
/// malloc の合計 (up.total) より消費が増えるので、この分を残してから KV を置く
const KV_HEADROOM: usize = 1 << 30;

// CPU との受け渡しの場所の並び (層ごと、バイト)。h と y は f32 x D、route は [n u32, 枠の番号 u64 (+8), 重み f32 x 8 (+16)]、旗は u32
const HX: usize = 20480;
const HX_H: usize = 0;
const HX_Y: usize = 4 * D;
const HX_ROUTE: usize = 8 * D;
const HX_FH: usize = 8 * D + 128; // h を書いた (GPU が立てる)
const HX_FR: usize = 8 * D + 192; // route を書いた (CPU が立てる)
const HX_FY: usize = 8 * D + 256; // y を書いた (CPU が立てる)
// 主記憶の KV への注意の受け渡し。[q 3072, r 384, sink 24] の f32、結果 [3072] の f32、旗、QSA 選択ブロック
const HA: usize = 32768;
const HA_Q: usize = 0;
const HA_O: usize = 16384;
const HA_FQ: usize = 28672; // q, r, sink (と QSA sel) を書いた (GPU が立てる)
const HA_FO: usize = 28736; // 結果を書いた (CPU が立てる)
const HA_NSEL: usize = 28800; // QSA 選択ブロック数 (i32、0 なら密注意)
const HA_SEL: usize = 32768; // QSA 選択ブロック配列 ([k_blocks] i32)
// 生成の入出力の受け渡しの場所の並び (バイト)
const HIO_X: usize = 0;
const HIO_POS: usize = 4 * D;
const HIO_DONE: usize = 4 * D + 64; // トークンの計算が終わった (GPU が立てる)
const HIO_BEST: usize = 4 * D + 128;
const HIO_LOGITS: usize = 16384;
// verify の入出力 (バイト)。CPU が書く X, POS と GPU が書く RES, DONE は別のキャッシュライン
const VHIO_X: usize = 0; // [SPEC_T][D] f32
const VHIO_POS: usize = 4 * SPEC_T * D; // i32 (64B)
const VHIO_RES: usize = VHIO_POS + 64; // u32 [2 * SPEC_T] (64B)
const VHIO_DONE: usize = VHIO_RES + 64; // u32
const VHIO_SIZE: usize = VHIO_DONE + 64;

#[derive(Clone, Copy, PartialEq)]
enum Io {
    Dev,
    Hio,
    Vhio,
}

/// Strata 0.2.23 (MIT) の `ink_expert_policy.hpp` / `adapt_coverage_rules.hpp` に基づく
/// 適応型 expert VRAM 配置ポリシー (`OCTO_ADAPT_FETCH=2` / `1` で有効化、既定 off)
#[derive(Clone, Copy, Debug, PartialEq)]
struct AdaptCfg {
    every: usize,
    decay: f32,
    min_gain: f32,
    usage_floor: f32,
    swaps_cap: usize,
    pin_target: usize,
}

impl AdaptCfg {
    fn from_slots(n_slots: usize, reserved: usize, mode: u8) -> Option<Self> {
        if mode == 0 {
            return None;
        }
        let total = 4 * N_EXP; // 20〜23層の合計 512 expert
        let coverage = n_slots as f64 / total as f64;
        // CUDA の mid-coverage 規則 (15%〜65%: RTX 5060 Ti 16 GB の ~121/512 = 23.6% が該当)
        let mid = (0.15..=0.65).contains(&coverage);
        let (every, decay, base_cap) = if mid { (2, 0.92, 16) } else { (4, 0.70, 8) };
        let swaps_cap = if coverage < 0.125 {
            base_cap.min(4)
        } else if coverage < 0.25 {
            base_cap.min(8)
        } else {
            base_cap
        };
        let movable = n_slots.saturating_sub(reserved);
        let pin_target = if movable == 0 { 0 } else { ((movable as f64 * 0.25) as usize).max(1) };
        Some(Self { every, decay, min_gain: 1.5, usage_floor: 2.0, swaps_cap, pin_target })
    }
}

/// 生成で、20〜23層 (MXFP8) のよく選ばれる expert を VRAM に置いておく枠。選ばれた expert が枠にあれば GPU で、なければ CPU で計算する。
/// 枠 j は base + j * XSLOT。先頭の 2 * GROUP 枠は prefill の置き場 (staging) と同じ場所なので、prefill で使ったら空にする
struct XCache {
    base: P,
    reserved: usize,                    // 先頭のこの数の枠は、prefill の置き場と作業領域を兼ねる
    owner: Vec<Option<(usize, usize)>>, // 枠 → (層 - 20, expert)
    pinned: Vec<bool>,                  // ADAPT_FETCH 有効時、初期ウォーム枠の上位 25% を固定する
    pinned_count: usize,
    step: usize,
    adapt: Option<AdaptCfg>,
    slot: [[Option<usize>; N_EXP]; 4],
    cnt: [[f32; N_EXP]; 4],              // 選ばれた回数 (XDECAY または adapt.decay で減らす)
    pending: Vec<(usize, usize, usize)>, // このトークンで入れ替えると決めた (層 - 20, expert, 枠)。23層のあとにまとめて送る
    ready: Vec<bool>,                    // 枠の中身が届いているか。入れ替えると決めた枠は、転送が終わるまで使わない
    issued: Vec<usize>,                  // 転送を出したが、届いたのをまだ確かめていない枠
}

impl XCache {
    fn new(base: P, reserved: usize, n_slots: usize, adapt_mode: u8) -> Self {
        Self {
            base,
            reserved,
            owner: vec![None; n_slots],
            pinned: vec![false; n_slots],
            pinned_count: 0,
            step: 0,
            adapt: AdaptCfg::from_slots(n_slots, reserved, adapt_mode),
            slot: [[None; N_EXP]; 4],
            cnt: [[0.0; N_EXP]; 4],
            pending: vec![],
            ready: vec![false; n_slots],
            issued: vec![],
        }
    }

    /// 1 層分の CPU ミス `on_cpu` から VRAM 枠への昇格を計画する
    fn plan_layer(&mut self, li: usize, mut on_cpu: Vec<usize>) {
        on_cpu.sort_by(|&a, &c| self.cnt[li][c].total_cmp(&self.cnt[li][a]));
        if let Some(cfg) = self.adapt {
            let on_round = self.step.is_multiple_of(cfg.every);
            for &ex in &on_cpu {
                if self.slot[li][ex].is_some() {
                    continue;
                }
                // 空き枠は reserved 以降の永続枠を優先して即時充填する
                let empty = (self.reserved..self.owner.len()).chain(0..self.reserved.min(self.owner.len())).find(|&s| self.owner[s].is_none());
                if let Some(s) = empty {
                    self.owner[s] = Some((li, ex));
                    self.slot[li][ex] = Some(s);
                    self.ready[s] = false;
                    if s >= self.reserved && self.pinned_count < cfg.pin_target {
                        self.pinned[s] = true;
                        self.pinned_count += 1;
                    }
                    self.pending.push((li, ex, s));
                    continue;
                }
                if !on_round || self.pending.len() >= cfg.swaps_cap || self.cnt[li][ex] < cfg.usage_floor {
                    break;
                }
                let Some(victim) = (0..self.owner.len()).filter(|&s| !self.pinned[s]).min_by(|&a, &c| {
                    let sa = self.owner[a].map_or(-1.0, |(l2, e2)| self.cnt[l2][e2]);
                    let sc = self.owner[c].map_or(-1.0, |(l2, e2)| self.cnt[l2][e2]);
                    sa.total_cmp(&sc)
                }) else {
                    break;
                };
                let v_score = self.owner[victim].map_or(-1.0, |(l2, e2)| self.cnt[l2][e2]);
                if self.cnt[li][ex] <= v_score + cfg.min_gain {
                    break;
                }
                if let Some((l2, e2)) = self.owner[victim] {
                    self.slot[l2][e2] = None;
                }
                self.owner[victim] = Some((li, ex));
                self.slot[li][ex] = Some(victim);
                self.ready[victim] = false;
                self.pending.push((li, ex, victim));
            }
            if li == N_LAYER - MXFP8_FROM - 1 && on_round {
                self.cnt.iter_mut().flatten().for_each(|c| *c *= cfg.decay);
            }
            return;
        }
        for &ex in on_cpu.iter().take(XFILLS) {
            let score = |xc: &XCache, s: usize| xc.owner[s].map_or(-1.0, |(l2, e2)| xc.cnt[l2][e2]);
            let victim = (0..self.owner.len()).min_by(|&a, &c| score(self, a).total_cmp(&score(self, c))).unwrap();
            if score(self, victim) >= self.cnt[li][ex] {
                break;
            }
            if let Some((l2, e2)) = self.owner[victim] {
                self.slot[l2][e2] = None;
            }
            self.owner[victim] = Some((li, ex));
            self.slot[li][ex] = Some(victim);
            self.ready[victim] = false;
            self.pending.push((li, ex, victim));
        }
    }
}

/// GPU と CPU の分担を釣り合わせるための見積もり (秒)。expert 8個 (66 MB) を PCIe で送る時間と、CPU で割り当て1つを計算する時間。
/// 実測: PCIe 4.0 x8 で 14.3 GB/s、CPU は 512 トークンの1層 (4096 割り当て) で約 130 ms。別の機械では測り直す
const GPU_PER_GROUP: f64 = 4.6e-3;
const CPU_PER_ASSIGN: f64 = 32e-6;

const KERNELS: &[&str] = &[
    "moe_tqb",
    "rot_tq",
    "mv_bf16",
    "gemm_bf16",
    "gemm_bf16_wr",
    "gemm_f16",
    "rmsnorm",
    "mix",
    "mix_p",
    "norm2",
    "control",
    "conv",
    "conv_batch",
    "qkv_post",
    "attn_part",
    "attn_part_batch",
    "attn_part_qsa",
    "attn_part_batch_qsa",
    "attn_tc",
    "attn_tc_qsa",
    "attn_fa",
    "attn_fa_qsa",
    "rel_table",
    "add",
    "softcap",
    "topk",
    "moe_up_nvfp4",
    "moe_down_nvfp4",
    "moe_sort",
    "gemm_nvfp4_grouped",
    "situ_rows",
    "moe_sum",
    "gemm_mxfp8_grouped",
    "situ_sel",
    "conv_rewind",
    "argmax_rows",
    "quant_rows_bf16",
    "quant_cols_f32",
    "mv_fp8",
    "tapmix",
    "dr_ctx_store",
    "dr_qk",
    "dr_attn",
    "dr_attn2",
    "dr_fin",
    "silu_mul",
    "tapcat",
    "dconv",
    "sel_top1",
    "sel_top2",
    "sel_walk",
    "concat_frnn",
    "add_bias_rows",
    "fold_mv",
    "fold_fin",
    "markov_raw",
    "markov_step",
    "mv_bf16_t",
    "attn_blk",
    "attn_fin",
    "moe_up_mx",
    "moe_down_mx",
    "ctrl_down",
    "ctrl_up",
    "ctrl_down_t",
    "ctrl_up_t",
    "ctrl_down_q8",
    "ctrl_up_q8",
    "ctrl_down_q8_t",
    "ctrl_up_q8_t",
    "ctrl_norm_t",
    "conv_mix",
    "mv3_bf16",
    "mv3_bf16_t",
    "qkv_conv_post",
    "qkv_conv_post_t",
    "qkv_conv_post_batch",
    "router_topk",
    "router_topk_t",
    "stamp",
    "to_host",
    "wait_host",
    "add_host",
    "from_host",
    "done_host",
    "from_host_n",
    "done_host_u32",
    "attn_to_host",
    "attn_to_host_qsa",
    "attn_from_host",
    "moe_up_mx_g",
    "moe_down_mx_g",
    "gemm_sk_grouped",
    "situ_sk",
    "f16_perm",
    "moe_skb",
    "quant_sk_x",
    "moe_sk_up_t1",
    "moe_sk_down_t1",
    "moe_sk_up_t",
    "moe_sk_down_t",
    "mv_q8",
    "mv3_q8",
    "mv3_q8_bf16",
    "mv_q8_t",
    "mv3_q8_t",
    "mv3_q8_bf16_t",
    "quant_q8",
    "gemm_q8i",
    "gemm_q8i_qx",
    "gemm_q8i2",
    "gemm_q8i2_qx",
    "mv_s6",
    "mv_s6_sel",
    "s6_to_bf16",
    "mv_iq4xs",
    "iq4xs_to_bf16",
    "dconv_add_rms",
    "gemm_sk_i8",
    "moe_up_gg_19",
    "moe_up_gg_29",
    "moe_up_gg_16",
    "moe_up_gg_17",
    "moe_up_gg_22",
    "moe_up_gg_18",
    "moe_up_gg_21",
    "moe_up_gg_42",
    "moe_up_gg_20",
    "moe_down_gg_19",
    "moe_down_gg_29",
    "moe_down_gg_16",
    "moe_down_gg_17",
    "moe_down_gg_22",
    "moe_down_gg_18",
    "moe_down_gg_21",
    "moe_down_gg_42",
    "moe_down_gg_20",
    "moe_up_gg_sorted_19",
    "moe_up_gg_sorted_29",
    "moe_up_gg_sorted_16",
    "moe_up_gg_sorted_17",
    "moe_up_gg_sorted_22",
    "moe_up_gg_sorted_18",
    "moe_up_gg_sorted_21",
    "moe_up_gg_sorted_42",
    "moe_up_gg_sorted_20",
    "moe_down_gg_sorted_19",
    "moe_down_gg_sorted_29",
    "moe_down_gg_sorted_16",
    "moe_down_gg_sorted_17",
    "moe_down_gg_sorted_22",
    "moe_down_gg_sorted_18",
    "moe_down_gg_sorted_21",
    "moe_down_gg_sorted_42",
    "moe_down_gg_sorted_20",
    "situ_q8_32",
    "moe_gg_gemm_i8",
    "qsa_k_proj_small",
    "qsa_k_commit_small",
    "qsa_k_update_small",
    "qsa_k_proj_batch",
    "qsa_k_commit_batch",
    "qsa_k_update_batch",
    "qsa_rewind",
    "qsa_mean4",
    "qsa_k_norm_rope",
    "qsa_q_raw_small",
    "qsa_q_norm_small",
    "qsa_q_proj_small",
    "qsa_q_norm_rope",
    "qsa_score_groups",
    "qsa_score_batch",
    "qsa_select_topk",
    "qsa_select_topk_batch",
];

fn as_bytes<T>(v: &[T]) -> &[u8] {
    // SAFETY: u16/f32/u8 の配列をバイト列として読むだけ
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

fn f4(n: usize) -> u64 {
    (n * 4) as u64
}

impl Gpu {
    /// n_ctx は文脈長の上限。VRAM に余裕があれば、VRAM_CTX より長くても global 層の KV を GPU に置く
    pub fn new(cpu: Model, n_ctx: usize) -> Self {
        Self::new_streams(cpu, n_ctx, 1)
    }

    /// 最大 req_streams 本 (1..=SPEC_T) の文脈を VRAM に同時に保持できる GPU インスタンスを作る。
    /// VRAM が足りないときは自動でストリーム数を下げ、1 本でも足りなければ global 層の KV を主記憶に置く
    pub fn new_streams(mut cpu: Model, n_ctx: usize, req_streams: usize) -> Self {
        let req_streams = req_streams.clamp(1, SPEC_T);
        let ctx = CudaContext::new(0).expect("GPU を開けない");
        ctx.bind_to_thread().unwrap();
        // 20〜23層の MXFP8 expert (4.2 GB) をページ固定メモリに写す。prefill で PCIe から非同期に送るため。
        // CPU の計算もこちらを読むので、mmap した元のページは OS が追い出せる
        for l in cpu.layers.iter_mut().filter(|l| l.experts.mx) {
            let e = &mut l.experts;
            (e.w13, e.s13, e.w2, e.s2) = (pin(e.w13), pin(e.s13), pin(e.w2), pin(e.s2));
        }
        let cpu: &'static Model = Box::leak(Box::new(cpu));
        // 既定のストリームは CUDA Graph に記録できない
        let stream = ctx.new_stream().unwrap();
        // KVQ はカーネルに焼き込まれる。まず希望の形式で読み込んでおき、VRAM の空きを正確に測れるようにする
        let want_kvq = kv_format(n_ctx * req_streams, false);
        let ptx = compile_ptx_with_opts(include_str!("gpu.cu").replace("CTRL_SCALE", &std::env::var("CS").unwrap_or("1.0f".into())), cuda_opts(want_kvq))
            .unwrap_or_else(|e| panic!("CUDA カーネルのコンパイルに失敗: {e}"));
        let mut module = ctx.load_module(ptx).unwrap();
        let mut f = KERNELS.iter().map(|&n| (n, module.load_function(n).unwrap())).collect();

        let mut up = Uploader::new(&stream);
        let f32s = |v: &[f32], up: &mut Uploader| up.bytes(as_bytes(v));
        let bfs = |parts: &[W], up: &mut Uploader| up.bytes(as_bytes(&parts.concat()));
        let flat = |c: &[[f32; 4]]| c.iter().flatten().copied().collect::<Vec<f32>>();
        let mat = |parts: &[(Option<&'static [u8]>, W)], cols: usize, up: &mut Uploader| match q8_mat(parts, cols) {
            Some(b) => M { p: up.bytes(&b), q8: true },
            None => M { p: bfs(&parts.iter().map(|p| p.1).collect::<Vec<W>>(), up), q8: false },
        };
        // GGUF の格子表は全層で共用する (33,936 バイト)
        let gg_tab = if cpu.layers.iter().any(|l| l.experts.gg.is_some()) { up.bytes(&crate::gguf::gpu_tables()) } else { 0 };
        // OCTO_GG_CPU=1 で GGUF の MoE を CPU に戻す (GPU dequant の切り分け用)
        let gg_cpu = std::env::var_os("OCTO_GG_CPU").is_some();
        if std::env::var_os("OCTO_GPU_DUMP").is_some() {
            eprintln!("[gpu_dump] OCTO_GPU_DUMP を見つけた (OCTO_GG_CPU={gg_cpu})");
            if !gg_cpu {
                // 通常 (CUDA Graph) では h のダンプは host_layer (CPU MoE) の中でしか呼ばれない。
                // GPU dequant 経路で見るときは OCTO_TRACE=1 でグラフを切ると layer() から出る
                eprintln!("[gpu_dump] 通常は OCTO_GG_CPU=1、GPU dequant 経路は OCTO_TRACE=1 を付けてください");
            }
        }
        let layers = cpu
            .layers
            .iter()
            .map(|l: &Layer| {
                let norms: Vec<f32> = if l.global { l.norms.iter().flat_map(|&w| model::bf_vec(w)).collect() } else { model::bf_vec(l.norms[0]) };
                let wk: Vec<_> = [Some((l.q8[3], l.wk)), l.k_dyn.map(|w| (None, w))].into_iter().flatten().collect();
                let wv: Vec<_> = [Some((l.q8[4], l.wv)), l.v_dyn.map(|w| (None, w))].into_iter().flatten().collect();
                let e = &l.experts;
                let (wq, wq_bf) = if l.q8[0].is_some() && l.q8[2].is_some() && l.q8[1].is_none() {
                    // SQ-10 の global 層: wq と gate_attn は Q8_ROW のまま保持し、wr と sink だけ BF16 のまま置く
                    let q = M { p: up.bytes(&q8_mat(&[(l.q8[0], l.wq), (l.q8[2], l.gate_attn)], D).unwrap()), q8: true };
                    let bf = bfs(&[l.wr, l.sink], &mut up);
                    (q, bf)
                } else {
                    (mat(&[(l.q8[0], l.wq), (l.q8[1], l.wr), (l.q8[2], l.gate_attn), (None, l.sink)], D, &mut up), 0)
                };
                GLayer {
                    global: l.global,
                    norms: f32s(&norms, &mut up),
                    attn_query: l.attn_query.map_or(0, |q| f32s(q, &mut up)),
                    mlp_query: f32s(l.mlp_query, &mut up),
                    msg_query: l.msg_query.as_ref().map_or(0, |q| f32s(q, &mut up)),
                    wq,
                    wq_bf,
                    wk: mat(&wk, D, &mut up),
                    wv: mat(&wv, D, &mut up),
                    wo: mat(&[(l.q8[5], l.wo)], 3072, &mut up),
                    q_clip: f32s(&model::bf_vec(l.q_clip), &mut up),
                    rel_clip: f32s(&model::bf_vec(l.rel_clip), &mut up),
                    rel_proj: f32s(&model::bf_vec(l.rel_proj), &mut up),
                    k_conv: f32s(&flat(&l.k_conv), &mut up),
                    v_conv: f32s(&flat(&l.v_conv), &mut up),
                    attn_conv: f32s(&flat(&l.attn_conv), &mut up),
                    mlp_conv: f32s(&flat(&l.mlp_conv), &mut up),
                    mlp_norm: f32s(&model::bf_vec(l.mlp_norm), &mut up),
                    router: up.bytes(as_bytes(l.router)),
                    router_bias: f32s(l.router_bias, &mut up),
                    // GGUF と SQ-10 では control の重みも Q8 にする (ctrl_up_q8 で rmsnorm まで融合する)
                    ctrl: l
                        .ctrl
                        .iter()
                        .flatten()
                        .map(|c| {
                            let mut m = |parts: &[W], cols: usize| match gg_tab != 0 || cpu.unembed_s6.is_some() {
                                true => M { p: up.bytes(&q8_bf16(parts, cols)), q8: true },
                                false => M { p: bfs(parts, &mut up), q8: false },
                            };
                            GCtrl { down: m(&[c.down], 2 * D), gf: m(&[c.gain, c.forget], 64) }
                        })
                        .collect(),
                    experts: if let Some(sk) = &e.sk {
                        let mats = |ex: usize| e.tq.and_then(|(t, il)| Some([t.mat(il, ex, 0)?, t.mat(il, ex, 1)?]));
                        let trellis: Vec<bool> = (0..N_EXP).map(|ex| mats(ex).is_some()).collect();
                        let mut im = sk.image(&trellis);
                        // トレリスの expert のビット列とスケールを image の後ろに足す
                        for ex in (0..N_EXP).filter(|&ex| trellis[ex]) {
                            for (m, mat) in mats(ex).unwrap().into_iter().enumerate() {
                                let (code, bits, scale) = mat.gpu();
                                let mut put = |b: &[u8]| {
                                    im.bytes.resize(im.bytes.len().next_multiple_of(16), 0);
                                    im.bytes.extend_from_slice(b);
                                    (im.bytes.len() - b.len()) as u64
                                };
                                let (bo, so) = (put(as_bytes(bits)), put(as_bytes(scale)));
                                im.tab[ex * 2 + m] = [bo, so, code as u64 | (1f32.to_bits() as u64) << 32];
                            }
                        }
                        let base = up.bytes(&im.bytes);
                        let tab: Vec<[u64; 3]> = im.tab.iter().map(|m| [base + m[0], base + m[1], m[2]]).collect();
                        let sf4: Vec<i32> = (0..N_EXP)
                            .filter(|&ex| !trellis[ex] && ((im.tab[ex * 2][2] & 0xff) == 15 || (im.tab[ex * 2 + 1][2] & 0xff) == 15))
                            .map(|ex| ex as i32)
                            .collect();
                        let n_sf4 = sf4.len();
                        let sf4_ids = if n_sf4 > 0 { up.bytes(as_bytes(&sf4)) } else { 0 };
                        GExperts::Sk { tab: up.bytes(as_bytes(&tab)), ixd: f32s(&im.ixd, &mut up), tq: trellis.contains(&true), sf4_ids, n_sf4 }
                    } else if let Some(gg) = &e.gg {
                        let (r13, t13, n13) = gg.raw13();
                        let (r2, t2, n2) = gg.raw2();
                        if !gg_cpu && crate::gguf::gpu_supported(t13) && crate::gguf::gpu_supported(t2) {
                            // 量子化バイト列を VRAM に常駐させ、カーネルが直接 dequant する。Q2_0 / IQ4_NL は planar に並べ替える
                            let b13 = matches!(t13, 20).then(|| crate::gguf::repack_planar(r13, t13, 2 * FF, D));
                            let b2 = matches!(t2, 20).then(|| crate::gguf::repack_planar(r2, t2, D, FF));
                            GExperts::Gg {
                                w13: up.bytes(b13.as_deref().unwrap_or(r13)),
                                w2: up.bytes(b2.as_deref().unwrap_or(r2)),
                                ty13: t13,
                                ty2: t2,
                                row13: n13 as i32,
                                row2: n2 as i32,
                            }
                        } else {
                            GExperts::Host
                        }
                    } else if e.mx {
                        GExperts::Host
                    } else {
                        GExperts::Fp4([e.w13, e.s13, as_bytes(e.a13), e.w2, e.s2, as_bytes(e.a2)].map(|b| up.bytes(b)))
                    },
                }
            })
            .collect();
        // KV と hist の置き場・本数は VRAM の空きを見てから決めるので、まず共有の seq だけ確保する
        let slot_seq: Vec<[P; 4]> = (0..N_SLOT).map(|_| [1024, 1024, D, D].map(|ch| up.zeros(ch * (SPEC_T + 3) * 4))).collect();
        let has_gg = gg_tab != 0;
        let small = Bufs::new(SPEC_T, false, false, has_gg, false, |n| up.zeros(n));
        // SQ 形式は出力層を S6_K のまま計算するので、BF16 の出力層は VRAM に置かない (0.93 GB)
        let unembed_s6 = cpu.unembed_s6.map_or(0, |b| up.bytes(b));
        let unembed_iq4xs = cpu.unembed_iq4xs.map_or(0, |b| up.bytes(b));
        let unembed = if unembed_s6 == 0 && unembed_iq4xs == 0 { up.bytes(as_bytes(cpu.unembed)) } else { 0 };
        let norm = f32s(&model::bf_vec(cpu.norm), &mut up);
        let output_query = f32s(cpu.output_query, &mut up);
        let mq: Vec<f32> = cpu.layers[CORE.0..CORE.1].iter().flat_map(|l| l.msg_query.as_ref().unwrap().iter().copied()).collect();
        let msg_queries = f32s(&mq, &mut up);
        let rot = match cpu.layers[0].experts.tq {
            Some((t, _)) => [&t.rot_d.sg, &t.rot_d.q, &t.rot_ff.sg, &t.rot_ff.q].map(|v| f32s(v, &mut up)),
            None => [0; 4],
        };
        // 残りの VRAM で expert の枠をとる。OCTO_EXPERT_SLOTS で数を決められる。
        // 先頭の枠は prefill の置き場 (staging、2 * GROUP 枠) と prefill 用の作業領域を兼ねる
        let align = |n: usize| n.div_ceil(256) * 256;
        let mut big_bytes = 0;
        // acc は主記憶の KV 用なので、ここでは多めに見積もる
        Bufs::new(TMAX, true, cpu.unembed_s6.is_some(), has_gg, cpu.qsa.is_some(), |n| {
            big_bytes += align(n);
            0
        });
        let reserved = (2 * GROUP * XSLOT + big_bytes).div_ceil(XSLOT);

        // KV の置き場と同時ストリーム数を決める。複数ストリームは VRAM に入る範囲で確保し、入らなければ減らす。
        let qsa_max_blocks = n_ctx.div_ceil(4) + 1;
        let qsa_per_stream = cpu.qsa.map_or(0, |q| q.n_full * (qsa_max_blocks * 256 + 4 * D * 4));
        let qsa_fixed_bytes = cpu.qsa.map_or(0, |q| {
            let kb = q.cfg.k_blocks(q.blk_sz);
            let sg = if req_streams > 1 { SPEC_T } else { 1 };
            let weights = q.n_full * ((512 + 128) * D * 2 + (128 + 128 + 4) * 4);
            let scratch = (sg + QSA_G_WAVE) * qsa_max_blocks * 4
                + (SPEC_T + TMAX.div_ceil(16)) * kb * 4
                + (TMAX / 4 + 1) * (D + 128) * 4
                + (SPEC_T + 2 * TMAX) * 512 * 4
                + q.n_full * (3 + SPEC_T) * D * 4;
            weights + scratch
        });
        let want_bytes = if want_kvq == 1 { 1024 } else { 2048 };
        let (free, _) = result::mem_get_info().unwrap();
        let has_mx_or_gg = cpu.layers.iter().any(|l| l.experts.mx || l.experts.gg.is_some());
        let n_streams = if req_streams > 1 {
            let swa_slots = (0..N_SLOT).filter(|&s| !GLOBAL_LAYERS.contains(&phys(s))).count();
            let ring_multi = EXTENT + PREFILL_MULTI;
            let hist_per_stream = N_SLOT * (1024 + 1024 + D + D) * 3 * 4;
            let avail = free.saturating_sub(reserved * XSLOT + qsa_fixed_bytes + VRAM_MARGIN + KV_HEADROOM);
            let fit = (2..=req_streams)
                .rev()
                .find(|&k| {
                    let kb = if kv_format(n_ctx * k, false) == 1 { 1024 } else { 2048 };
                    let per = kv_gpu_bytes(n_ctx, kb) + swa_slots * ring_multi * 2 * 2048 + hist_per_stream + qsa_per_stream;
                    k * per <= avail
                })
                .unwrap_or(1);
            if fit < req_streams {
                eprintln!("VRAM の空き ({:.2} GB) に合わせて同時ストリーム数を {req_streams} → {fit} に下げた", free as f64 / 1e9);
            }
            fit
        } else {
            1
        };
        let prefill_chunk = if n_streams > 1 { PREFILL_MULTI } else { TMAX };
        let ring = if n_streams > 1 { EXTENT + PREFILL_MULTI } else { RING };
        let allow_host = has_mx_or_gg || cpu.qsa.is_some();
        let host = n_streams == 1 && need_host_kv(n_ctx, allow_host, free, want_bytes, reserved * XSLOT + qsa_fixed_bytes + qsa_per_stream);
        if host {
            eprintln!(
                "VRAM が足りないので global 層の KV は主記憶に置く (GPU なら {:.2} GB 必要、空き {:.2} GB)",
                (kv_gpu_bytes(n_ctx, want_bytes) + reserved * XSLOT + qsa_fixed_bytes + qsa_per_stream + VRAM_MARGIN + KV_HEADROOM) as f64 / 1e9,
                free as f64 / 1e9
            );
        }
        let kvq = kv_format(n_ctx * n_streams, host);
        let kv_bytes = if kvq == 1 { 1024 } else { 2048 };
        if kvq != want_kvq {
            // 形式が変わった場合のみ PTX を作り直す
            let ptx = compile_ptx_with_opts(include_str!("gpu.cu").replace("CTRL_SCALE", &std::env::var("CS").unwrap_or("1.0f".into())), cuda_opts(kvq))
                .unwrap_or_else(|e| panic!("CUDA カーネルのコンパイルに失敗: {e}"));
            module = ctx.load_module(ptx).unwrap();
            f = KERNELS.iter().map(|&n| (n, module.load_function(n).unwrap())).collect();
        }

        let slot_hist: Vec<[P; 4]> = (0..N_SLOT).map(|_| [1024, 1024, D, D].map(|ch| up.zeros(n_streams * ch * 3 * 4))).collect();
        let slots: Vec<GSlot> = (0..N_SLOT)
            .map(|s| {
                let global = GLOBAL_LAYERS.contains(&phys(s));
                let rows = if global { n_ctx } else { ring };
                let ([kc, vc], host) = if global && host {
                    let [(kd, kh), (vd, vh)] = [0; 2].map(|_| mapped(rows * 1024 * 2));
                    ([kd, vd], Some([kh, vh]))
                } else {
                    ([0; 2].map(|_| up.zeros(n_streams * rows * if global { kv_bytes } else { 2048 })), None)
                };
                GSlot { kc, vc, host, hist: slot_hist[s], seq: slot_seq[s] }
            })
            .collect();
        let qsa = cpu.qsa.map(|q| {
            let k_blocks = q.cfg.k_blocks(q.blk_sz);
            let sink_blocks = q.cfg.sink_blocks(q.blk_sz);
            let local_blocks = q.cfg.local_blocks(q.blk_sz);
            let (free_q, _) = result::mem_get_info().unwrap();
            let k_comp_bytes = n_streams * qsa_max_blocks * 128 * 2;
            let k_comp_host = host && free_q < q.n_full * k_comp_bytes + reserved * XSLOT + qsa_fixed_bytes + VRAM_MARGIN;
            let qlayers: Vec<GQsaLayer> = q
                .layers
                .iter()
                .map(|l| GQsaLayer {
                    wq: up.bytes(as_bytes(&l.wq)),
                    wk: up.bytes(as_bytes(&l.wk)),
                    q_norm_w: up.bytes(as_bytes(&l.q_norm_w)),
                    k_norm_w: up.bytes(as_bytes(&l.k_norm_w)),
                    w_head: up.bytes(as_bytes(&l.w_head)),
                    k_comp: if k_comp_host { mapped(k_comp_bytes).0 } else { up.zeros(k_comp_bytes) },
                    k_tail: up.zeros(n_streams * 4 * D * 4),
                    k_seq: up.zeros((3 + SPEC_T) * D * 4),
                })
                .collect();
            let mut slot_fidx = [None; N_SLOT];
            for (s, dst) in slot_fidx.iter_mut().enumerate() {
                *dst = q.full_idx(s);
            }
            let qrewind_tabs: Vec<P> = (0..n_streams)
                .map(|si| {
                    let tab: Vec<u64> = qlayers.iter().flat_map(|l| [l.k_seq, l.k_tail + (si * 4 * D * 4) as u64]).collect();
                    up.bytes(as_bytes(&tab))
                })
                .collect();
            let s_g = if n_streams > 1 { SPEC_T } else { 1 };
            let kb_blks = GROUP * XSLOT / (4 * 2 * 2048);
            GQsa {
                layers: qlayers,
                slot_fidx,
                rewind_tabs: qrewind_tabs,
                max_blocks: qsa_max_blocks,
                k_blocks,
                sink_blocks,
                local_blocks,
                rope_theta: q.rope_theta,
                s_qidx: up.zeros(SPEC_T * 512 * 4),
                s_scores: up.zeros(s_g * qsa_max_blocks * 4),
                s_sel: up.zeros(SPEC_T * k_blocks * 4),
                b_kmean: up.zeros((TMAX / 4 + 1) * D * 4),
                b_kraw: up.zeros((TMAX / 4 + 1) * 128 * 4),
                b_qraw: up.zeros(TMAX * 512 * 4),
                b_qidx: up.zeros(TMAX * 512 * 4),
                b_scores: up.zeros(QSA_G_WAVE * qsa_max_blocks * 4),
                b_sel: up.zeros(TMAX.div_ceil(16) * k_blocks * 4),
                h_sel_local: if host { up.zeros(TMAX.div_ceil(16) * (k_blocks + 1) * 4) } else { 0 },
                h_blk_pos: if host { up.zeros(kb_blks * 4) } else { 0 },
            }
        });
        let ha_stride = match &qsa {
            Some(q) => (HA_SEL + q.k_blocks * 4).div_ceil(4096) * 4096,
            None => HA,
        };
        // MXFP8 の層がなければ (SQ 形式) 枠は要らず、prefill の作業領域の分だけとる
        let (free, _) = result::mem_get_info().unwrap();
        let n_slots = if cpu.layers.iter().any(|l| l.experts.mx) {
            std::env::var("OCTO_EXPERT_SLOTS")
                .map_or(free.saturating_sub(VRAM_MARGIN) / XSLOT, |s| s.parse().expect("OCTO_EXPERT_SLOTS は数"))
                .clamp(reserved, 255)
        } else {
            reserved
        };
        let xbase = up.zeros(n_slots * XSLOT);
        let staging = [xbase, xbase + (GROUP * XSLOT) as u64];
        let mut at = xbase + (2 * GROUP * XSLOT) as u64;
        let big = Bufs::new(TMAX, host, cpu.unembed_s6.is_some(), has_gg, cpu.qsa.is_some(), |n| {
            let p = at;
            at += align(n) as u64;
            p
        });
        let rewind_tabs: Vec<P> = (0..n_streams)
            .map(|si| {
                let tab: Vec<u64> = slots
                    .iter()
                    .flat_map(|s: &GSlot| {
                        (0..4).flat_map(move |k| {
                            let ch = [1024, 1024, D, D][k];
                            [s.seq[k], s.hist[k] + (si * ch * 3 * 4) as u64, ch as u64]
                        })
                    })
                    .collect();
                up.bytes(as_bytes(&tab))
            })
            .collect();
        let (free, _) = result::mem_get_info().unwrap();
        let kv_where = if host { "主記憶 (bf16)".to_string() } else { format!("GPU ({})", ["bf16", "FP8"][kvq as usize]) };
        let multi = if n_streams > 1 { format!("、同時ストリーム最大 {n_streams} 本") } else { String::new() };
        let qsa_msg = match &qsa {
            Some(q) => format!("、QSA 予算 {} (local {}, sink {})", q.k_blocks * 4, q.local_blocks * 4, q.sink_blocks * 4),
            None => String::new(),
        };
        eprintln!(
            "GPU に {:.2} GB 載せた (expert の枠 {n_slots} 個、global 層の KV は {kv_where}{multi}{qsa_msg})。残り {:.2} GB",
            up.total as f64 / 1e9,
            free as f64 / 1e9
        );
        let adapt_mode = std::env::var("OCTO_ADAPT_FETCH").ok().and_then(|s| s.parse::<u8>().ok()).unwrap_or(0);
        let ev = || ctx.new_event(None).unwrap();
        Self {
            cpu,
            copy: ctx.new_stream().unwrap(),
            staging,
            up_done: [ev(), ev()],
            comp_done: [ev(), ev()],
            xc: RefCell::new(XCache::new(xbase, reserved, n_slots, adapt_mode)),
            fill_done: ev(),
            hx: mapped(N_LAYER * HX),
            hio: mapped(HIO_LOGITS + VOCAB * 4),
            vhio: mapped(VHIO_SIZE),
            ha: if host { mapped(N_SLOT * ha_stride) } else { (0, 0) },
            ha_stride,
            qsa,
            host_seq: RefCell::new(vec![]),
            moe_seq: RefCell::new(vec![]),
            token_done: ev(),
            _ctx: ctx.clone(),
            stream,
            _module: module,
            f,
            layers,
            slots,
            unembed,
            unembed_s6,
            unembed_iq4xs,
            norm,
            output_query,
            msg_queries,
            rot,
            gg_tab,
            small,
            big,
            n_streams,
            ring,
            prefill_chunk,
            pos: vec![0; n_streams],
            // SAFETY: 確保に失敗したら止まる。解放はしない
            kv_pin: unsafe { result::malloc_host(PIN, 0) }.expect("ページ固定メモリを確保できない") as usize,
            kv_events: [ev(), ev()],
            kv_bytes,
            ctx: n_ctx,
            graphs: RefCell::new(HashMap::new()),
            recording: RefCell::new(vec![]),
            rewind_tabs,
            capturing: Cell::new(false),
            stamps: RefCell::new(vec![]),
            stamp_buf: up.zeros(8 << 16),
        }
    }

    fn launch(&self, name: &str, grid: (u32, u32), block: u32, smem: u32, args: &[u64]) {
        let mut vals = args.to_vec();
        let mut ptrs: Vec<*mut c_void> = vals.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
        // どのカーネルも先頭で PDL() を呼ぶので、前のカーネルが終わる前に起動してよい
        let mut attr = sys::CUlaunchAttribute {
            id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: [0; 4],
            value: sys::CUlaunchAttributeValue { programmaticStreamSerializationAllowed: 1 },
        };
        let cfg = sys::CUlaunchConfig {
            gridDimX: grid.0,
            gridDimY: grid.1,
            gridDimZ: 1,
            blockDimX: block,
            blockDimY: 1,
            blockDimZ: 1,
            sharedMemBytes: smem,
            hStream: self.stream.cu_stream(),
            attrs: &mut attr,
            numAttrs: 1,
        };
        // SAFETY: 引数の数と型は gpu.cu の宣言に合わせてある。ポインタはどれも 64bit
        unsafe { sys::cuLaunchKernelEx(&cfg, self.f[name].cu_function(), ptrs.as_mut_ptr(), std::ptr::null_mut()).result() }
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        if name != "stamp" && stamping() && self.stamping_on() {
            self.stamp(KERNELS.iter().find(|k| **k == name).unwrap());
        }
    }

    fn stamping_on(&self) -> bool {
        self.capturing.get() || std::env::var("OCTO_STAMP").is_ok_and(|v| v == "all")
    }

    fn stamp(&self, name: &'static str) {
        let i = self.stamps.borrow().len();
        self.stamps.borrow_mut().push(name);
        k!(self, "stamp", 1, 32, 0; self.stamp_buf, i as i32);
    }

    fn copy(&self, dst: P, src: P, floats: usize) {
        // SAFETY: どちらも確保済みの領域
        unsafe { result::memcpy_dtod_async(dst, src, floats * 4, self.stream.cu_stream()) }.unwrap();
    }

    fn htod<T>(&self, dst: P, src: &[T]) {
        // SAFETY: dst は src 以上の長さで確保してある。転送が終わるまで待つ
        unsafe { result::memcpy_htod_async(dst, src, self.stream.cu_stream()) }.unwrap();
        self.stream.synchronize().unwrap();
    }

    fn dtoh<T: Default + Clone>(&self, src: P, n: usize) -> Vec<T> {
        let mut v = vec![T::default(); n];
        // SAFETY: src は n 要素以上ある。転送が終わるまで待つ
        unsafe { result::memcpy_dtoh_async(&mut v, src, self.stream.cu_stream()) }.unwrap();
        self.stream.synchronize().unwrap();
        v
    }

    /// Y[t] = W X[t]。T = 1 は行列×ベクトル、T <= SPEC_T は重みを1回読んで T 本と積和、それより多ければテンソルコアの行列積
    /// (テンソルコアの行列積は大きいバッチ向けで、数トークンだと読み込みの待ちで遅い)
    fn gemm(&self, w: P, x: P, y: P, rows: usize, cols: usize, t: usize) {
        if t == 1 {
            k!(self, "mv_bf16", (rows * 32).div_ceil(256), 256, 0; w, x, y, rows as i32, cols as i32);
        } else if t <= SPEC_T {
            // 1ワープが 4 行 (gpu.cu の BF_R)
            k!(self, "mv_bf16_t", (rows.div_ceil(4) * 32).div_ceil(256), 256, 0; w, x, y, rows as i32, cols as i32, t as i32);
        } else {
            debug_assert!(cols.is_multiple_of(64));
            k!(self, "gemm_bf16", (rows.div_ceil(64), t.div_ceil(32)), 128, 0; w, x, y, rows as i32, cols as i32, t as i32);
        }
    }

    /// 出力層: y[t] = unembed x[t] (語彙 201024 行)。SQ 形式の S6_K と GGUF の IQ4_XS は、そのまま SPEC_T トークンずつ計算する
    /// (IQ4_XS / S6_K) best が 0 でなければ、行ごとの最大の logits の (値, 位置) を best [t] (u64、先に 0 にしておく) に書く。y が 0 なら logits は書かない
    pub(crate) fn logits(&self, x: P, y: P, t: usize, best: P) {
        let at = |p: P, off: u64| if p == 0 { 0 } else { p + off };
        if self.unembed_iq4xs != 0 {
            // mv_iq4xs は 1 回に 8 トークンまで。ブロックが 32 行
            for t0 in (0..t).step_by(SPEC_T) {
                let n = SPEC_T.min(t - t0) as i32;
                k!(self, "mv_iq4xs", 201024usize / 32, 256, 0; self.unembed_iq4xs, self.gg_tab, x + f4(t0 * D), at(y, f4(t0 * 201024)), 201024i32, n,
                   VOCAB as i32, at(best, (t0 * 8) as u64));
            }
            return;
        }
        if self.unembed_s6 != 0 {
            for t0 in (0..t).step_by(SPEC_T) {
                let n = SPEC_T.min(t - t0) as i32;
                k!(self, "mv_s6", 201024usize / 32, 256, 0; self.unembed_s6, x + f4(t0 * D), at(y, f4(t0 * 201024)), 201024i32, n,
                   VOCAB as i32, at(best, (t0 * 8) as u64));
            }
            return;
        }
        debug_assert_eq!(best, 0);
        self.gemm(self.unembed, x, y, 201024, D, t);
    }

    /// 出力層の行 v0..v0+n の BF16 の場所。SQ 形式は S6_K を tmp ([n][D] の BF16) に広げて、その場所を返す
    pub(crate) fn unembed_bf16(&self, v0: usize, n: usize, tmp: P) -> P {
        if self.unembed_iq4xs != 0 {
            k!(self, "iq4xs_to_bf16", n, 256, 0; self.unembed_iq4xs, self.gg_tab, v0 as i32, tmp);
            return tmp;
        }
        if self.unembed_s6 == 0 {
            return self.unembed + (v0 * D * 2) as u64;
        }
        k!(self, "s6_to_bf16", n, 256, 0; self.unembed_s6, 201024i32, v0 as i32, tmp);
        tmp
    }

    /// 本体の行列 m で Y[t] = W X[t]。Q8 なら T に応じて Q8 のカーネルを使う
    fn gemm_m(&self, m: M, x: P, y: P, rows: usize, cols: usize, t: usize) {
        if !m.q8 {
            self.gemm(m.p, x, y, rows, cols, t);
        } else if t == 1 {
            k!(self, "mv_q8", (rows.div_ceil(2) * 16).div_ceil(128), 128, 0; m.p, x, y, rows as i32, cols as i32);
        } else if t <= SPEC_T {
            k!(self, "mv_q8_t", rows.div_ceil(32), 256, 0; m.p, x, y, rows as i32, cols as i32, t as i32);
        } else {
            // 活性は 64 要素ごとに int8 に量子化して、int8 のテンソルコアで掛ける
            let b = &self.big;
            let (xq, xs) = (b.q8, b.q8 + (t * cols) as u64);
            k!(self, "quant_q8", (t, (cols / 64).div_ceil(8)), 256, 0; x, cols as i32, xq, xs, 0i32);
            if t >= 64 {
                k!(self, "gemm_q8i2", (rows.div_ceil(128), t.div_ceil(64)), 256, 0; m.p, xq, xs, y, rows as i32, cols as i32, t as i32);
            } else {
                k!(self, "gemm_q8i", (rows.div_ceil(64), t.div_ceil(32)), 128, 0; m.p, xq, xs, y, rows as i32, cols as i32, t as i32);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    /// norm が (重み, query ごとのずれ) なら、続けて rmsnorm をかける
    /// rms が 0 でなければ、出力の RMS の逆数を rms [nq][T] に書く
    fn mix(&self, blocks: P, nb: usize, cur: P, queries: P, nq: usize, out: P, t: usize, norm: Option<(P, usize)>, rms: P) {
        assert!(nb < 5, "mix は状態 5 個まで (MIX_NS)");
        let (nw, nws) = norm.unwrap_or((0, 0));
        if t <= SPEC_T {
            k!(self, "mix", (nq, t), 288, 0; blocks, nb as i32, cur, queries, out, t as i32, nw, nws as i32, rms);
        } else {
            k!(self, "mix_p", (nq, t), 192, 0; blocks, nb as i32, cur, queries, out, t as i32, nw, nws as i32, rms);
        }
    }

    /// control cs[j] (j < 3) を、入力 j に メッセージ msg + slab(j) でかけて out + slab(j) に書く。並びは [j][T][D]。
    /// 入力 j は shared なら cur (全部共通)、そうでなければ cur + slab(j) で、out と同じでよい。T = 1 なら全部を1組の起動で計算する
    /// (T <= SPEC_T) cur_rms, msg_rms は入力とメッセージの RMS の逆数 [j][T] (mix が書いたもの)。
    /// Q8 (GGUF) で T <= SPEC_T なら、出力に rmsnorm (重み nw、control j で wstride ずれる) までかける。
    /// さらに T = 1 で xq が 0 でなければ、quant_q8 と同じく int8 にした出力を xq, xs に書く
    #[allow(clippy::too_many_arguments)]
    fn control(
        &self,
        cur: P,
        shared: bool,
        out: P,
        msg: P,
        cs: &[GCtrl],
        t: usize,
        cur_rms: P,
        msg_rms: P,
        (nw, wstride): (P, usize),
        (xq, xs, qmode): (P, P, i32),
    ) {
        let b = self.bufs(t);
        let slab = |j: usize| f4(j * t * D);
        let w = |j: usize, f: fn(&GCtrl) -> P| cs.get(j).map_or(0, f);
        if t <= SPEC_T && cs[0].down.q8 {
            let (n, ws) = (cs.len() as i32, wstride as i32);
            if t == 1 {
                let stride = if shared { 0 } else { D as i32 };
                k!(self, "ctrl_down_q8", (32, cs.len()), 128, 0; cur, stride, msg, w(0, |c| c.down.p), w(1, |c| c.down.p), w(2, |c| c.down.p), b.g, cur_rms, msg_rms);
                k!(self, "ctrl_up_q8", D / 64, 256, 0;
                    cur, stride, out, msg, w(0, |c| c.gf.p), w(1, |c| c.gf.p), w(2, |c| c.gf.p), b.g, n, nw, ws, b.ctrl_ss, b.ctrl_done, xq, xs, qmode);
            } else {
                let stride = if shared { 0 } else { (t * D) as i32 };
                k!(self, "ctrl_down_q8_t", (24, cs.len()), 128, 0; cur, stride, msg, w(0, |c| c.down.p), w(1, |c| c.down.p), w(2, |c| c.down.p), b.gf, cur_rms, msg_rms, t as i32);
                k!(self, "ctrl_up_q8_t", D / 64, 128, 0;
                    cur, stride, out, msg, w(0, |c| c.gf.p), w(1, |c| c.gf.p), w(2, |c| c.gf.p), b.gf, n, t as i32, b.ctrl_ss);
                k!(self, "ctrl_norm_t", cs.len() * t, 256, 0; out, nw, ws, t as i32, b.ctrl_ss);
            }
            return;
        }
        if t == 1 {
            let stride = if shared { 0 } else { D as i32 };
            k!(self, "ctrl_down", (8, cs.len()), 256, 0; cur, stride, msg, w(0, |c| c.down.p), w(1, |c| c.down.p), w(2, |c| c.down.p), b.g, cur_rms, msg_rms);
            k!(self, "ctrl_up", (D * 32).div_ceil(256), 256, 0;
                cur, stride, out, msg, w(0, |c| c.gf.p), w(1, |c| c.gf.p), w(2, |c| c.gf.p), b.g, cs.len() as i32);
            return;
        }
        if t <= SPEC_T {
            let stride = if shared { 0 } else { (t * D) as i32 };
            k!(self, "ctrl_down_t", (16, cs.len()), 256, 0; cur, stride, msg, w(0, |c| c.down.p), w(1, |c| c.down.p), w(2, |c| c.down.p), b.g, t as i32);
            k!(self, "ctrl_up_t", (D * 32).div_ceil(256), 256, 0;
                cur, stride, out, msg, w(0, |c| c.gf.p), w(1, |c| c.gf.p), w(2, |c| c.gf.p), b.g, cs.len() as i32, t as i32);
            return;
        }
        // 共通の入力を上書きする前に写す
        for j in (0..cs.len()).rev() {
            let src = if shared { cur } else { cur + slab(j) };
            if src != out + slab(j) {
                self.copy(out + slab(j), src, t * D);
            }
        }
        for (j, c) in cs.iter().enumerate() {
            let (o, m) = (out + slab(j), msg + slab(j));
            k!(self, "norm2", (1, t), 256, 0; o, m, b.cat);
            self.gemm_m(c.down, b.cat, b.g, 64, 2 * D, t);
            self.gemm_m(c.gf, b.g, b.gf, 2 * D, 64, t);
            k!(self, "control", (D.div_ceil(256), t), 256, 0; o, m, b.gf);
        }
    }

    /// (T = 1) 出力側の畳み込み (入力 a、重み cw、hist、seq) で x を更新し、続けて mix (状態は blocks [0..nb] と x) を out に書く。
    /// start なら x をブロック列に積んでから x = 畳み込みの出力にする。tap が 0 でなければ x を写す。nw, rms は mix と同じ。
    /// xq が 0 でなければ (nq = 1)、quant_q8 と同じく int8 にした out を xq, xs に書く
    #[allow(clippy::too_many_arguments)]
    fn conv_mix(
        &self,
        a: P,
        cw: P,
        hist: P,
        seq: P,
        nb: usize,
        start: bool,
        tap: P,
        queries: P,
        nq: usize,
        out: P,
        (nw, nws): (P, usize),
        rms: P,
        (xq, xs, qmode): (P, P, i32),
    ) {
        assert!(nb + (start as usize) < 5, "mix は状態 5 個まで (MIX_NS)");
        assert!(qmode == 0 || nq == 1);
        let b = &self.small;
        k!(self, "conv_mix", 1, 576, 0; a, cw, hist, seq, b.x, b.blocks, nb as i32, start as i32, tap, queries, nq as i32, out, nw, nws as i32, rms, xq, xs, qmode);
    }

    fn moe_sum(&self, t: usize) {
        let b = self.bufs(t);
        let blk = if t <= SPEC_T { 64 } else { 256 };
        k!(self, "moe_sum", (t * (D / 4)).div_ceil(blk), blk, 0; b.yd, b.wts, b.y, t as i32);
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&self, cur: P, cs: usize, w: P, dyn_: Option<usize>, hist: P, out: P, os: usize, ch: usize, cph: usize, t: usize, seq: P, res: P) {
        let d = dyn_.map_or(-1, |d| d as i32);
        assert!(t <= 16 || cur != out, "conv: T > CONV_T なら out と cur は別の場所");
        // 64 スレッドのブロックにして、ch = 1024 でも 16 個の SM に配る (256 では 4 個)
        k!(self, "conv", (ch.div_ceil(64), t.div_ceil(16)), 64, 0; cur, cs as i32, w, d, hist, out, os as i32, ch as i32, cph as i32, t as i32, seq, res);
    }

    fn kv_rows(&self, global: bool) -> usize {
        if global { self.ctx } else { self.ring }
    }

    fn kv_stride_bytes(&self, global: bool) -> u64 {
        (if global { self.ctx * self.kv_bytes } else { self.ring * 2048 }) as u64
    }

    fn slot_kc(&self, slot: usize, si: usize, global: bool) -> P {
        self.slots[slot].kc + si as u64 * self.kv_stride_bytes(global)
    }

    fn slot_vc(&self, slot: usize, si: usize, global: bool) -> P {
        self.slots[slot].vc + si as u64 * self.kv_stride_bytes(global)
    }

    fn slot_hist(&self, slot: usize, si: usize, k: usize) -> P {
        let ch = [1024, 1024, D, D][k];
        self.slots[slot].hist[k] + (si * ch * 3 * 4) as u64
    }

    fn embed_tokens(&self, tokens: &[u32]) -> Vec<f32> {
        tokens
            .iter()
            .flat_map(|&tok| {
                let mut e = model::bf_row(self.cpu.embed, tok as usize, D);
                model::rmsnorm(&mut e, Some(self.cpu.embed_norm));
                e
            })
            .collect()
    }

    /// ストリーム si のトークン埋め込みと先頭の位置を GPU に送る。mode は record と同じ
    fn inputs_stream(&self, si: usize, tokens: &[u32], mode: u8) {
        assert!(self.pos[si] + tokens.len() <= self.ctx, "文脈長の上限 {} を超えた", self.ctx);
        let e = self.embed_tokens(tokens);
        let io = self.io_kind(tokens.len(), mode);
        if io != Io::Dev {
            // SAFETY: hio / vhio は主記憶の受け渡しの場所。GPU はグラフの最初のカーネル (from_host / from_host_n) で読む
            let (p, ox, op, od) = if io == Io::Vhio { (self.vhio.1, VHIO_X, VHIO_POS, VHIO_DONE) } else { (self.hio.1, HIO_X, HIO_POS, HIO_DONE) };
            unsafe {
                std::ptr::copy_nonoverlapping(e.as_ptr(), (p + ox) as *mut f32, e.len());
                std::ptr::write_volatile((p + op) as *mut i32, self.pos[si] as i32);
                std::ptr::write_volatile((p + od) as *mut u32, 0);
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            }
            return;
        }
        let b = self.bufs(tokens.len());
        self.htod(b.x, &e);
        self.htod(b.pos, &[self.pos[si] as i32]);
    }

    /// 複数ストリーム同時生成 (mode == 3) の入力 (各ストリームのトークン、位置、ストリーム番号) を GPU に送る
    fn inputs_batch(&self, items: &[(usize, u32)]) {
        let mut meta = [0i32; 2 * SPEC_T];
        let mut tokens = Vec::with_capacity(items.len());
        for (i, &(si, tok)) in items.iter().enumerate() {
            assert!(si < self.n_streams, "ストリーム番号 {si} が範囲外 ({})", self.n_streams);
            assert!(self.pos[si] < self.ctx, "文脈長の上限 {} を超えた", self.ctx);
            meta[i] = self.pos[si] as i32;
            meta[SPEC_T + i] = si as i32;
            tokens.push(tok);
        }
        let e = self.embed_tokens(&tokens);
        let io = self.io_kind(items.len(), 3);
        if io == Io::Vhio {
            let p = self.vhio.1;
            // SAFETY: vhio は主記憶の受け渡しの場所。VHIO_POS は 64B = 2 * SPEC_T * 4B ある
            unsafe {
                std::ptr::copy_nonoverlapping(e.as_ptr(), (p + VHIO_X) as *mut f32, e.len());
                std::ptr::copy_nonoverlapping(meta.as_ptr(), (p + VHIO_POS) as *mut i32, meta.len());
                std::ptr::write_volatile((p + VHIO_DONE) as *mut u32, 0);
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            }
            return;
        }
        let b = self.bufs(items.len());
        self.htod(b.x, &e);
        self.htod(b.pos, &meta);
    }

    /// 入出力をどこに置くか (mode: 0=forward/prefill, 1=forward_greedy, 2=verify, 3=batch_decode)
    fn io_kind(&self, t: usize, mode: u8) -> Io {
        if model::tracing() || t > SPEC_T {
            Io::Dev
        } else if mode == 2 || mode == 3 {
            Io::Vhio
        } else if t == 1 {
            Io::Hio
        } else {
            Io::Dev
        }
    }

    /// 主記憶上の終わりの旗 (flag) が立つのを待つ
    pub(super) fn wait_done_at(&self, flag: usize) {
        let flag = flag as *const u32;
        let t0 = Instant::now();
        // SAFETY: 旗は GPU が書くので volatile で読む
        while unsafe { std::ptr::read_volatile(flag) } == 0 {
            std::hint::spin_loop();
            assert!(t0.elapsed().as_secs() < 30, "GPU がトークンの計算を終えない");
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }

    /// (Hio のとき) グラフが終わるのを待つ
    fn wait_done(&self) {
        self.wait_done_at(self.hio.1 + HIO_DONE);
    }

    /// ストリーム si (mode == 3 なら複数ストリーム共有キー 0xff) の T トークンを処理する。
    /// T <= SPEC_T なら、最初の1回でカーネル列を CUDA Graph に記録し、以降は再生する。
    /// mode は record と同じ (0: 最後の行の logits、1: 最後の行の最大の位置だけ、2: 検証、3: 複数ストリーム同時生成)
    fn run_stream(&self, si: usize, t: usize, mode: u8) {
        let skey = if mode == 3 { 0xff } else { si as u8 };
        let key = (t, mode, skey);
        let small = t <= SPEC_T && !model::tracing();
        if small
            && !stamping()
            && let Some((gs, moe_seq)) = self.graphs.borrow().get(&key)
        {
            if t == 1 {
                if !moe_seq.is_empty() {
                    // GGUF expert は recording 時に各層でグラフを切っているので、
                    // 記録した層番号で CPU MoE をはさんで全グラフを launch する
                    for (i, g) in gs.iter().enumerate() {
                        g.launch().unwrap();
                        if let Some(&il) = moe_seq.get(i) {
                            self.cpu_moe(il, 1);
                        }
                    }
                } else {
                    gs[0].launch().unwrap();
                }
                self.serve_host();
                return;
            }
            // OCTO_PROF を付けると、区切りごとに GPU と CPU の時間 (ms) を交互に出す
            let prof = std::env::var_os("OCTO_PROF").is_some();
            let mut ms = vec![];
            for (i, g) in gs.iter().enumerate() {
                let t0 = Instant::now();
                g.launch().unwrap();
                if prof {
                    self.stream.synchronize().unwrap();
                    ms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                if i + 1 < gs.len() {
                    let t0 = Instant::now();
                    self.cpu_moe(moe_seq.get(i).copied().unwrap_or(MXFP8_FROM + i), t);
                    ms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            if prof {
                eprintln!("prof {ms:.2?}");
            }
            return;
        }
        self.stamps.borrow_mut().clear();
        if t > SPEC_T {
            self.take_big();
            if stamping() && self.stamping_on() {
                self.stamp("begin");
            }
        }
        self.capturing.set(small);
        if small {
            self.moe_seq.borrow_mut().clear();
        }
        if small && t == 1 {
            self.host_seq.borrow_mut().clear();
        }
        self.begin();
        self.record(si, t, mode);
        self.end();
        self.capturing.set(false);
        if small && t == 1 {
            self.serve_host();
        }
        if small {
            let gs = std::mem::take(&mut *self.recording.borrow_mut());
            let moe_seq = self.moe_seq.borrow().clone();
            self.graphs.borrow_mut().insert(key, (gs, moe_seq));
        }
    }

    /// ストリーム si で 1 トークンを処理して、語彙の logits を返す
    pub fn forward_stream(&mut self, si: usize, token: u32) -> Vec<f32> {
        self.inputs_stream(si, &[token], 0);
        self.run_stream(si, 1, 0);
        self.pos[si] += 1;
        if self.io_kind(1, 0) == Io::Hio {
            self.wait_done();
            // SAFETY: softcap が主記憶にも書いた logits。旗が立ったので書き終わっている
            return unsafe { std::slice::from_raw_parts((self.hio.1 + HIO_LOGITS) as *const f32, VOCAB) }.to_vec();
        }
        self.dtoh(self.small.logits, VOCAB)
    }

    /// 1トークンを処理して、語彙の logits を返す。
    pub fn forward(&mut self, token: u32) -> Vec<f32> {
        self.forward_stream(0, token)
    }

    /// ストリーム si で 1 トークンを処理して、logits の最大の位置 (貪欲法の次のトークン) を返す
    pub fn forward_greedy_stream(&mut self, si: usize, token: u32) -> u32 {
        self.inputs_stream(si, &[token], 1);
        self.run_stream(si, 1, 1);
        if stamping() {
            self.report_stamps("stamp");
        }
        self.pos[si] += 1;
        let best = if self.io_kind(1, 1) == Io::Hio {
            self.wait_done();
            // SAFETY: done_host が書いた値
            unsafe { std::ptr::read_volatile((self.hio.1 + HIO_BEST) as *const u64) }
        } else {
            self.dtoh::<u64>(self.small.best, 1)[0]
        };
        0xffff_ffff - best as u32
    }

    /// 1トークンを処理して、logits の最大の位置 (貪欲法の次のトークン) を返す。logits は GPU で調べ、位置だけを読む
    pub fn forward_greedy(&mut self, token: u32) -> u32 {
        self.forward_greedy_stream(0, token)
    }

    /// (OCTO_STAMP) 直前に再生したグラフの、カーネルの種類別の時間を出す
    fn report_stamps(&self, label: &str) {
        // (名前, 合計の µs, 回数)。区切りの先頭 (begin) は CPU の時間を含むので数えない
        let names = self.stamps.borrow();
        let t: Vec<u64> = self.dtoh(self.stamp_buf, names.len());
        let mut agg: Vec<(&str, f64, usize)> = vec![];
        for i in (1..names.len()).filter(|&i| names[i] != "begin") {
            let us = (t[i] - t[i - 1]) as f64 / 1e3;
            match agg.iter_mut().find(|a| a.0 == names[i]) {
                Some(a) => (a.1, a.2) = (a.1 + us, a.2 + 1),
                None => agg.push((names[i], us, 1)),
            }
        }
        agg.sort_by(|a, b| b.1.total_cmp(&a.1));
        eprintln!("{label} {}", agg.iter().map(|a| format!("{}:{:.0}us/{}", a.0, a.1, a.2)).collect::<Vec<_>>().join(" "));
    }

    /// ストリーム si のプロンプトの 1 チャンク (最大 self.prefill_chunk トークン) を処理する。
    /// want_logits が true なら最後のトークンの logits を返す
    pub fn prefill_stream_chunk(&mut self, si: usize, chunk: &[u32], want_logits: bool, mut after: impl FnMut(&Self, usize)) -> Option<Vec<f32>> {
        assert!(!chunk.is_empty() && chunk.len() <= self.prefill_chunk);
        self.inputs_stream(si, chunk, 0);
        self.run_stream(si, chunk.len(), 0);
        if stamping() && self.stamping_on() && chunk.len() > SPEC_T {
            self.stream.synchronize().unwrap();
            self.report_stamps(&format!("prefill{}", chunk.len()));
        }
        after(self, chunk.len());
        self.pos[si] += chunk.len();
        if self.io_kind(chunk.len(), 0) == Io::Hio {
            self.wait_done();
            // SAFETY: softcap が主記憶にも書いた logits。旗が立ったので書き終わっている
            return want_logits.then(|| unsafe { std::slice::from_raw_parts((self.hio.1 + HIO_LOGITS) as *const f32, VOCAB) }.to_vec());
        }
        want_logits.then(|| self.dtoh(self.bufs(chunk.len()).logits, VOCAB))
    }

    /// ストリーム si でプロンプトを prefill_chunk トークンずつまとめて処理し、最後のトークンの logits を返す
    pub fn prefill_stream_with(&mut self, si: usize, tokens: &[u32], mut after: impl FnMut(&Self, usize)) -> Vec<f32> {
        let step = self.prefill_chunk;
        let mut last = None;
        let n = tokens.len();
        for (i, chunk) in tokens.chunks(step).enumerate() {
            let is_last = (i + 1) * step >= n;
            last = self.prefill_stream_chunk(si, chunk, is_last, &mut after);
        }
        last.expect("prefill に空のトークン列は渡せない")
    }

    /// プロンプトを TMAX トークンずつまとめて処理し、最後のトークンの logits を返す。
    /// after(chunk の長さ) はチャンクごとに呼ばれ、その間 taps にそのチャンクの層出力がある
    pub fn prefill_with(&mut self, tokens: &[u32], after: impl FnMut(&Self, usize)) -> Vec<f32> {
        self.prefill_stream_with(0, tokens, after)
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Vec<f32> {
        self.prefill_with(tokens, |_, _| {})
    }

    fn read_multi_argmax(&self, len: usize, mode: u8) -> Vec<u32> {
        let fused = self.unembed_iq4xs != 0 || self.unembed_s6 != 0;
        if self.io_kind(len, mode) == Io::Vhio {
            self.wait_done_at(self.vhio.1 + VHIO_DONE);
            let r = |i: usize| unsafe { std::ptr::read_volatile((self.vhio.1 + VHIO_RES + 4 * i) as *const u32) };
            return (0..len).map(|i| if fused { 0xffff_ffff - r(2 * i) } else { r(i) }).collect();
        }
        if fused {
            return self.dtoh::<u64>(self.small.best, len).into_iter().map(|u| 0xffff_ffff - u as u32).collect();
        }
        self.dtoh::<i32>(self.small.amax, len).into_iter().map(|t| t as u32).collect()
    }

    /// (投機的デコード) ストリーム si の tokens を位置 pos[si] から一度に処理し、各行の次のトークンを返す
    pub fn verify_stream(&mut self, si: usize, tokens: &[u32]) -> Vec<u32> {
        assert!(!tokens.is_empty() && tokens.len() <= SPEC_T);
        self.inputs_stream(si, tokens, 2);
        self.run_stream(si, tokens.len(), 2);
        if stamping() {
            self.stream.synchronize().unwrap();
            self.report_stamps(&format!("verify{}", tokens.len()));
        }
        self.pos[si] += tokens.len();
        self.read_multi_argmax(tokens.len(), 2)
    }

    /// (投機的デコード) tokens を位置 self.pos から一度に処理し、各行の次のトークン (logits の最大の位置) を返す。
    /// 外れた下書きは rewind で捨てる
    pub fn verify(&mut self, tokens: &[u32]) -> Vec<u32> {
        self.verify_stream(0, tokens)
    }

    /// (複数ストリーム同時生成) items = [(stream_id, token), ...] (最大 SPEC_T 本、stream_id は重複不可) を
    /// 1 バッチで進め、各行の貪欲法の次のトークン (argmax) を返す。温度付きサンプリングは verify_logits(row) で読める
    pub fn batch_step(&mut self, items: &[(usize, u32)]) -> Vec<u32> {
        assert!(!items.is_empty() && items.len() <= SPEC_T);
        if items.len() == 1 {
            return self.verify_stream(items[0].0, &[items[0].1]);
        }
        #[cfg(debug_assertions)]
        {
            for i in 0..items.len() {
                for j in i + 1..items.len() {
                    assert_ne!(items[i].0, items[j].0, "batch_step に同じストリームが重複している");
                }
            }
        }
        self.inputs_batch(items);
        self.run_stream(0xff, items.len(), 3);
        if stamping() {
            self.stream.synchronize().unwrap();
            self.report_stamps(&format!("batch{}", items.len()));
        }
        for &(si, _) in items {
            self.pos[si] += 1;
        }
        self.read_multi_argmax(items.len(), 3)
    }

    /// 直前の verify または batch_step の row 行目の logits。温度付きのサンプリングで使う
    pub fn verify_logits(&self, row: usize) -> Vec<f32> {
        let x = self.small.logits_all + f4(row * 201024);
        k!(self, "softcap", VOCAB.div_ceil(256), 256, 0; x, VOCAB as i32, self.small.best, 0u64);
        self.dtoh(x, VOCAB)
    }

    /// 直前の verify_stream(si, ...) の t トークンのうち、先頭 keep 個だけを残す
    pub fn rewind_stream(&mut self, si: usize, keep: usize, t: usize) {
        if keep < t {
            let pos0 = self.pos[si] - t;
            k!(self, "conv_rewind", (D.div_ceil(256), self.slots.len() * 4), 256, 0; self.rewind_tabs[si], keep as i32);
            if let Some(q) = &self.qsa {
                k!(self, "qsa_rewind", (D.div_ceil(256), q.layers.len()), 256, 0; q.rewind_tabs[si], (pos0 & 3) as i32, keep as i32);
            }
            self.pos[si] -= t - keep;
        }
    }

    /// 直前の verify の t トークンのうち、先頭 keep 個だけを残す。畳み込みの状態を戻し、位置を下げる。
    /// KV キャッシュは位置で読むので、捨てた位置は次に書くときに上書きされる
    pub fn rewind(&mut self, keep: usize, t: usize) {
        self.rewind_stream(0, keep, t);
    }

    /// T トークンを処理するときの作業領域
    fn bufs(&self, t: usize) -> &Bufs {
        if t <= SPEC_T { &self.small } else { &self.big }
    }

    /// (下書きモデル) 直前に処理した n トークンの、下書きモデルが読む層出力の場所と、種類ごとのずれ (行数)
    pub(crate) fn taps(&self, n: usize) -> (P, usize) {
        let b = self.bufs(n);
        (b.taps, b.cap)
    }

    /// 同時保持できるストリーム数の上限
    pub fn n_streams(&self) -> usize {
        self.n_streams
    }

    /// prefill の 1 チャンクの最大トークン数
    pub fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    /// ストリーム si の次に処理するトークンの位置 (= ここまでに処理したトークン数)
    pub fn stream_pos(&self, si: usize) -> usize {
        self.pos[si]
    }

    /// 次に処理するトークンの位置 (= ここまでに処理したトークン数)
    pub fn pos(&self) -> usize {
        self.pos[0]
    }

    /// 文脈長の上限
    pub fn max_ctx(&self) -> usize {
        self.ctx
    }

    /// ストリーム si の文脈を捨てて位置 0 から始め直す
    pub fn reset_stream(&mut self, si: usize) {
        for slot in 0..self.slots.len() {
            for (k, ch) in [1024, 1024, D, D].into_iter().enumerate() {
                let h = self.slot_hist(slot, si, k);
                // SAFETY: hist はストリームごとに ch * 3 個の f32 で確保してある
                unsafe { result::memset_d8_async(h, 0, ch * 3 * 4, self.stream.cu_stream()) }.unwrap();
            }
        }
        if let Some(q) = &self.qsa {
            for l in &q.layers {
                let kt = l.k_tail + (si * 4 * D * 4) as u64;
                // SAFETY: k_tail はストリームごとに 4 * D 個の f32 で確保してある
                unsafe { result::memset_d8_async(kt, 0, 4 * D * 4, self.stream.cu_stream()) }.unwrap();
            }
        }
        self.stream.synchronize().unwrap();
        self.pos[si] = 0;
    }

    /// 文脈を捨てて位置 0 から始め直す。畳み込みが持つ直前3トークンの入力を 0 に戻す。
    /// KV キャッシュは、注意が今の文脈の位置しか読まないので消さなくてよい
    pub fn reset(&mut self) {
        self.reset_stream(0);
    }

    /// SQ 形式 (Strata の SQ-10) の重みか
    pub fn sq(&self) -> bool {
        self.unembed_s6 != 0
    }

    /// expert が GGUF の量子化のまま VRAM にある重みか
    pub fn gguf(&self) -> bool {
        self.gg_tab != 0
    }

    /// 現在の空き VRAM (バイト)
    pub fn vram_free(&self) -> usize {
        result::mem_get_info().map_or(usize::MAX, |(free, _)| free)
    }

    /// global 層の KV が主記憶にあるか
    pub fn host_kv(&self) -> bool {
        self.slots.iter().any(|s| s.host.is_some())
    }

    /// モデル・KV レイアウト (ring, kv_bytes, 形式)・下書きモデル構成の署名。SSD キャッシュの互換性検証に使う
    pub fn kv_sig(&self, draft: Option<&Drafter>) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let (rows, fixed) = self.kv_regions_stream(0, None, usize::MAX);
        let fixed_gpu: u64 = fixed.iter().map(|r| r.1 as u64).sum();
        let (draft_kind, draft_bytes): (u64, u64) = match draft {
            None => (0, 0),
            Some(d @ Drafter::DSpark(_)) => (1, d.kv_regions(usize::MAX).iter().map(|r| r.1 as u64).sum()),
            Some(d @ Drafter::DFlash2(_)) => (2, d.kv_regions(usize::MAX).iter().map(|r| r.1 as u64).sum()),
        };
        let qsa_fp = self.cpu.qsa.map_or(0u64, crate::qsa::QsaIndexer::fingerprint);
        // 先頭の 3 は形式の版。SWA / 下書きのリングを注意が読む直近窓の行だけ写すようにしたので 3 にした
        for v in
            [3, self.ring as u64, self.kv_bytes as u64, rows.len() as u64, fixed_gpu, self.sq() as u64, self.gguf() as u64, draft_kind, draft_bytes, qsa_fp]
        {
            mix(&mut h, &v.to_le_bytes());
        }
        let sample = |w: W| {
            let b = as_bytes(w);
            &b[..b.len().min(4096)]
        };
        mix(&mut h, sample(self.cpu.embed));
        mix(&mut h, sample(self.cpu.norm));
        mix(&mut h, sample(self.cpu.layers[0].norms[0]));
        h
    }

    /// 文脈が n 位置のストリーム si の文脈を作る VRAM の場所。(位置で読む global の KV, 丸ごと写す (場所, バイト数))。
    /// SWA のリングは直近 EXTENT 位置だけを読むので、n > EXTENT でも最大 EXTENT 行 (リング境界で最大 2 区間) だけ写す
    fn kv_regions_stream(&self, si: usize, d: Option<&Drafter>, n: usize) -> (Vec<P>, Vec<(P, usize)>) {
        let (mut rows, mut fixed) = (vec![], vec![]);
        for i in 0..self.slots.len() {
            let global = GLOBAL_LAYERS.contains(&phys(i));
            let kc = self.slot_kc(i, si, global);
            let vc = self.slot_vc(i, si, global);
            if global {
                rows.extend([kc, vc]);
            } else {
                ring_regions(kc, self.ring, EXTENT, n, 2048, &mut fixed);
                ring_regions(vc, self.ring, EXTENT, n, 2048, &mut fixed);
            }
            fixed.extend((0..4).zip([1024, 1024, D, D]).map(|(k, ch)| (self.slot_hist(i, si, k), ch * 3 * 4)));
        }
        if let Some(q) = &self.qsa {
            for l in &q.layers {
                fixed.push((l.k_tail + (si * 4 * D * 4) as u64, 4 * D * 4));
            }
        }
        fixed.extend(d.into_iter().flat_map(|d| d.kv_regions(n)));
        (rows, fixed)
    }

    /// 複数の VRAM 領域 `(dev_ptr, host_dst, len)` をページ固定のダブルバッファ経由でまとめて読む。
    /// # Safety
    /// 各 `(host_dst, len)` は互いに重ならず、呼び出し中有効な書き込み可能メモリを指すこと
    unsafe fn kv_read_batch(&self, ops: &[(P, usize, usize)]) {
        const HALF: usize = PIN / 2;
        let pin_base = [self.kv_pin, self.kv_pin + HALF];
        let cu = self.stream.cu_stream();
        let mut pend: [Vec<(usize, usize, usize)>; 2] = [Vec::new(), Vec::new()];
        let mut used = [0usize; 2];
        let mut inflight = [false; 2];
        let mut cur = 0usize;

        let flush_cur = |cur: &mut usize, pend: &mut [Vec<(usize, usize, usize)>; 2], used: &mut [usize; 2], inflight: &mut [bool; 2]| {
            let b = *cur;
            if used[b] == 0 {
                return;
            }
            self.kv_events[b].record(&self.stream).unwrap();
            inflight[b] = true;
            // 今のバッチの DMA が走る間に、前のバッチの完了を待って CPU コピーを重ねる
            let other = 1 - b;
            if inflight[other] {
                self.kv_events[other].synchronize().unwrap();
                unsafe { copy_segments(&pend[other], used[other]) };
                pend[other].clear();
                used[other] = 0;
                inflight[other] = false;
            }
            *cur = other;
        };

        for &(dev, dst, total_len) in ops {
            let mut off = 0usize;
            while off < total_len {
                if used[cur] == HALF {
                    flush_cur(&mut cur, &mut pend, &mut used, &mut inflight);
                }
                if inflight[cur] {
                    self.kv_events[cur].synchronize().unwrap();
                    unsafe { copy_segments(&pend[cur], used[cur]) };
                    pend[cur].clear();
                    used[cur] = 0;
                    inflight[cur] = false;
                }
                let take = (total_len - off).min(HALF - used[cur]);
                let paddr = pin_base[cur] + used[cur];
                // SAFETY: paddr..paddr+take は kv_pin の範囲内で、前の利用は終わっている
                unsafe {
                    let pin = std::slice::from_raw_parts_mut(paddr as *mut u8, take);
                    result::memcpy_dtoh_async(pin, dev + off as u64, cu).unwrap();
                }
                pend[cur].push((paddr, dst + off, take));
                used[cur] += take;
                off += take;
            }
        }
        if used[cur] > 0 {
            flush_cur(&mut cur, &mut pend, &mut used, &mut inflight);
        }
        for b in 0..2 {
            if inflight[b] {
                self.kv_events[b].synchronize().unwrap();
                unsafe { copy_segments(&pend[b], used[b]) };
                pend[b].clear();
                used[b] = 0;
                inflight[b] = false;
            }
        }
    }

    /// 複数の主記憶領域 `(dev_ptr, host_src, len)` をページ固定のダブルバッファ経由でまとめて VRAM へ書く。
    /// # Safety
    /// 各 `(host_src, len)` は呼び出し中有効な読み込み可能メモリを指すこと
    unsafe fn kv_write_batch(&self, ops: &[(P, usize, usize)]) {
        const HALF: usize = PIN / 2;
        let pin_base = [self.kv_pin, self.kv_pin + HALF];
        let cu = self.stream.cu_stream();
        let mut h2p: Vec<(usize, usize, usize)> = Vec::new();
        let mut p2d: Vec<(P, usize, usize)> = Vec::new();
        let mut used = 0usize;
        let mut inflight = [false; 2];
        let mut cur = 0usize;
        let mut last_issued: Option<usize> = None;

        let submit = |cur: &mut usize,
                      h2p: &mut Vec<(usize, usize, usize)>,
                      p2d: &mut Vec<(P, usize, usize)>,
                      used: &mut usize,
                      inflight: &mut [bool; 2],
                      last_issued: &mut Option<usize>| {
            if *used == 0 {
                return;
            }
            let b = *cur;
            if inflight[b] {
                self.kv_events[b].synchronize().unwrap();
                inflight[b] = false;
            }
            unsafe { copy_segments(h2p, *used) };
            for &(dev, paddr, len) in p2d.iter() {
                // SAFETY: paddr..paddr+len は pin[b] の範囲内で CPU コピー済み
                unsafe {
                    let pin = std::slice::from_raw_parts(paddr as *const u8, len);
                    result::memcpy_htod_async(dev, pin, cu).unwrap();
                }
            }
            self.kv_events[b].record(&self.stream).unwrap();
            inflight[b] = true;
            *last_issued = Some(b);
            h2p.clear();
            p2d.clear();
            *used = 0;
            *cur = 1 - b;
        };

        for &(dev, src, total_len) in ops {
            let mut off = 0usize;
            while off < total_len {
                if used == HALF {
                    submit(&mut cur, &mut h2p, &mut p2d, &mut used, &mut inflight, &mut last_issued);
                }
                let take = (total_len - off).min(HALF - used);
                let paddr = pin_base[cur] + used;
                h2p.push((src + off, paddr, take));
                p2d.push((dev + off as u64, paddr, take));
                used += take;
                off += take;
            }
        }
        if used > 0 {
            submit(&mut cur, &mut h2p, &mut p2d, &mut used, &mut inflight, &mut last_issued);
        }
        // 同一ストリーム順序なので、最後に record したイベントの完了で全 HtoD 完了が保証される
        if let Some(last) = last_issued {
            self.kv_events[last].synchronize().unwrap();
        }
    }

    /// ストリーム si の文脈を s に写す。s.tokens が tokens の先頭なら、global の KV と QSA 圧縮キーはその続きだけを読む
    pub fn save_kv_stream(&self, si: usize, d: Option<&Drafter>, s: &mut KvSnap, tokens: &[u32]) {
        assert_eq!(tokens.len(), self.pos[si]);
        let (rows, fixed) = self.kv_regions_stream(si, d, self.pos[si]);
        let can_inc = !s.tokens.is_empty()
            && tokens.starts_with(&s.tokens)
            && s.rows.len() == rows.len()
            && s.rows.iter().all(|v| v.len() >= s.tokens.len() * self.kv_bytes)
            && match &self.qsa {
                Some(q) => s.qsa_k.len() == q.layers.len() && s.qsa_k.iter().all(|v| v.len() >= (s.tokens.len() / 4) * 256),
                None => true,
            };
        let prefix_len = if can_inc { s.tokens.len() } else { 0 };
        let from = prefix_len * self.kv_bytes;
        let to = self.pos[si] * self.kv_bytes;
        let fixed_total: usize = fixed.iter().map(|f| f.1).sum();

        // 事前に必要な容量をすべて確保してからポインタを集める (再確保でポインタが無効にならないように)
        s.rows.resize_with(rows.len(), Vec::new);
        for v in &mut s.rows {
            if prefix_len == 0 {
                v.clear();
            } else {
                v.truncate(from);
            }
            if to > v.len() {
                if v.capacity() < to {
                    v.reserve_exact(to - v.len());
                }
                // SAFETY: 直下の kv_read_batch が [from..to] の全バイトを上書きする
                unsafe { v.set_len(to) };
            }
        }
        s.fixed.clear();
        if fixed_total > 0 {
            if s.fixed.capacity() < fixed_total {
                s.fixed.reserve_exact(fixed_total);
            }
            // SAFETY: 直下の kv_read_batch が [0..fixed_total] の全バイトを上書きする
            unsafe { s.fixed.set_len(fixed_total) };
        }
        let mut qsa_range = None;
        if let Some(q) = &self.qsa {
            let from_blk = prefix_len / 4;
            let to_blk = self.pos[si] / 4;
            let from_b = from_blk * 256;
            let to_b = to_blk * 256;
            s.qsa_k.resize_with(q.layers.len(), Vec::new);
            for v in &mut s.qsa_k {
                if prefix_len == 0 {
                    v.clear();
                } else {
                    v.truncate(from_b);
                }
                if to_b > v.len() {
                    if v.capacity() < to_b {
                        v.reserve_exact(to_b - v.len());
                    }
                    // SAFETY: 直下の kv_read_batch が [from_b..to_b] の全バイトを上書きする
                    unsafe { v.set_len(to_b) };
                }
            }
            qsa_range = Some((from_blk, to_blk));
        } else {
            s.qsa_k.clear();
        }

        let mut ops: Vec<(P, usize, usize)> = Vec::with_capacity(rows.len() + fixed.len() + s.qsa_k.len());
        if to > from {
            for (v, &p) in s.rows.iter_mut().zip(&rows) {
                ops.push((p + from as u64, unsafe { v.as_mut_ptr().add(from) } as usize, to - from));
            }
        }
        let mut at = 0usize;
        for &(p, n) in &fixed {
            if n > 0 {
                ops.push((p, unsafe { s.fixed.as_mut_ptr().add(at) } as usize, n));
                at += n;
            }
        }
        if let (Some(q), Some((from_blk, to_blk))) = (&self.qsa, qsa_range)
            && to_blk > from_blk
        {
            let from_b = from_blk * 256;
            let len_b = (to_blk - from_blk) * 256;
            for (v, l) in s.qsa_k.iter_mut().zip(&q.layers) {
                let base = l.k_comp + (si * q.max_blocks * 256) as u64;
                ops.push((base + from_b as u64, unsafe { v.as_mut_ptr().add(from_b) } as usize, len_b));
            }
        }
        // SAFETY: ops の各書き込み先は s.rows / s.fixed / s.qsa_k の重ならない確保済み領域
        unsafe { self.kv_read_batch(&ops) };

        s.has_draft = d.is_some();
        s.tokens.clear();
        s.tokens.extend_from_slice(tokens);
    }

    /// 今の文脈を s に写す。s.tokens が tokens の先頭なら、global の KV はその続きだけを読む
    pub fn save_kv(&self, d: Option<&Drafter>, s: &mut KvSnap, tokens: &[u32]) {
        self.save_kv_stream(0, d, s, tokens);
    }

    /// ストリーム si を s の文脈に戻す。d が Some かつ s.has_draft なら下書きモデルの文脈も戻し、true を返す
    pub fn load_kv_stream(&mut self, si: usize, d: Option<&mut Drafter>, s: &KvSnap, keep: usize) -> bool {
        let restore_draft = s.has_draft && d.is_some();
        let (rows, fixed) = self.kv_regions_stream(si, if restore_draft { d.as_deref() } else { None }, s.tokens.len());
        let mut ops: Vec<(P, usize, usize)> = Vec::with_capacity(rows.len() + fixed.len() + s.qsa_k.len());
        let keep_b = keep * self.kv_bytes;
        for (v, &p) in s.rows.iter().zip(&rows) {
            if v.len() > keep_b {
                ops.push((p + keep_b as u64, v[keep_b..].as_ptr() as usize, v.len() - keep_b));
            }
        }
        let mut at = 0usize;
        for &(p, n) in &fixed {
            if n > 0 {
                ops.push((p, s.fixed[at..at + n].as_ptr() as usize, n));
                at += n;
            }
        }
        assert!(at <= s.fixed.len());
        if let Some(q) = &self.qsa {
            let keep_blk = keep / 4;
            let to_blk = s.tokens.len() / 4;
            if to_blk > keep_blk {
                let keep_qb = keep_blk * 256;
                let len_qb = (to_blk - keep_blk) * 256;
                for (v, l) in s.qsa_k.iter().zip(&q.layers) {
                    let base = l.k_comp + (si * q.max_blocks * 256) as u64;
                    ops.push((base + keep_qb as u64, v[keep_qb..keep_qb + len_qb].as_ptr() as usize, len_qb));
                }
            }
        }
        // SAFETY: ops の各読み込み元は s の有効な領域
        unsafe { self.kv_write_batch(&ops) };
        self.pos[si] = s.tokens.len();
        if restore_draft && let Some(d) = d {
            d.set_ctx_end(self.pos[si]);
        }
        restore_draft
    }

    /// s の文脈に戻す。global の KV のうち、VRAM に同じものがある先頭 keep 位置は送らない
    pub fn load_kv(&mut self, d: Option<&mut Drafter>, s: &KvSnap, keep: usize) {
        self.load_kv_stream(0, d, s, keep);
    }

    fn begin(&self) {
        if self.capturing.get() {
            self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
            if stamping() {
                self.stamp("begin");
            }
        }
    }

    fn end(&self) {
        if self.capturing.get() {
            let g = self.stream.end_capture(sys::CUgraphInstantiate_flags(0)).unwrap().expect("空のグラフ");
            g.launch().unwrap();
            self.recording.borrow_mut().push(g);
        }
    }

    /// (生成と検証) 20〜23層の MoE を CPU で計算する。b.h を読み b.y に書く
    fn cpu_moe(&self, il: usize, t: usize) {
        let h: Vec<f32> = self.dtoh(self.small.h, t * D);
        let l = &self.cpu.layers[il];
        if l.experts.gg.is_some() {
            // GGUF expert は GPU の枠に積めないので、トークンごとに CPU で計算する
            let y: Vec<f32> = h.chunks(D).flat_map(|x| self.cpu.moe(l, x)).collect();
            self.htod(self.small.y, &y);
            return;
        }
        if t == 1 {
            // (トレース中だけ) グラフを使わないので、全部 CPU で計算する
            return self.htod(self.small.y, &self.cpu.moe(l, &h));
        }
        // ここで投げるカーネルは CUDA Graph に入らない
        let capturing = self.capturing.replace(false);
        let routes: Vec<_> = h.chunks(D).map(|x| self.cpu.route(l, x)).collect();
        let ids: Vec<i32> = routes.iter().flat_map(|r| r.0.map(|e| e as i32)).collect();
        let wts: Vec<f32> = routes.iter().flat_map(|r| r.1).collect();
        let (b, li) = (&self.small, il - MXFP8_FROM);
        let mut xc = self.xc.borrow_mut();
        self.xc_tick(&mut xc, li);
        for (i, &e) in ids.iter().enumerate() {
            if wts[i] > 0.0 {
                xc.cnt[li][e as usize] += 1.0;
            }
        }
        // 枠にある expert は GPU、残りは CPU。expert ごとに割り当てをまとめ、重みの読み出しを共有する
        let (mut on_gpu, mut on_cpu) = ([false; N_EXP], vec![]);
        let (mut order, mut off, mut u) = (vec![], vec![-1i32; 129], 0);
        for ex in 0..N_EXP {
            let asg: Vec<i32> = (0..ids.len()).filter(|&a| ids[a] as usize == ex && wts[a] > 0.0).map(|a| a as i32).collect();
            if asg.is_empty() {
                continue;
            }
            match xc.slot[li][ex] {
                Some(s) if xc.ready[s] => {
                    on_gpu[ex] = true;
                    off[u] = order.len() as i32;
                    off[65 + u] = s as i32;
                    order.extend(asg);
                    u += 1;
                }
                _ => on_cpu.push(ex),
            }
        }
        off[u] = order.len() as i32;
        if u > 0 {
            self.htod(b.order, &order);
            self.htod(b.off, &off);
            self.htod(b.wts, &wts);
            // SAFETY: yd は T*8*D 要素ある。CPU が受け持つ割り当ての行は 0 のまま moe_sum に渡る
            unsafe { result::memset_d8_async(b.yd, 0, t * TOP_K * D * 4, self.stream.cu_stream()) }.unwrap();
            k!(self, "moe_up_mx_g", (u * FF * 32).div_ceil(256), 256, 0; xc.base, b.order, b.off, b.h, b.act);
            k!(self, "moe_down_mx_g", (u * D * 32).div_ceil(256), 256, 0; xc.base, b.order, b.off, b.act, b.yd);
            self.moe_sum(t);
        }
        // GPU が計算しているあいだに、残りを CPU で計算する
        let y = self.cpu.moe_batch(l, &h, &ids, &wts, |ex| !on_gpu[ex]);
        if u > 0 {
            self.htod(b.a, &y);
            k!(self, "add", (t * D).div_ceil(256), 256, 0; b.y, b.a, b.y, (t * D) as i32);
        } else {
            self.htod(b.y, &y);
        }
        if li == N_LAYER - MXFP8_FROM - 1 {
            self.token_done.record(&self.stream).unwrap();
        }
        self.plan_fills(&mut xc, li, on_cpu);
        self.capturing.set(capturing);
    }

    /// 1トークン (1回の検証) の最初の層で、選ばれた回数を減らし、届いた枠を使えるようにする
    fn xc_tick(&self, xc: &mut XCache, li: usize) {
        if li == 0 {
            xc.step = xc.step.wrapping_add(1);
            if xc.adapt.is_none() {
                xc.cnt.iter_mut().flatten().for_each(|c| *c *= XDECAY);
            }
            if !xc.issued.is_empty() && self.fill_done.is_complete() {
                for s in std::mem::take(&mut xc.issued) {
                    xc.ready[s] = true;
                }
            }
        }
    }

    /// CPU で計算した expert のうち選ばれた回数の多いものを、空いた枠か回数の最も少ない枠へ送ると決める。
    /// 転送は、GPU がまだ枠を読んでいるかもしれないので、token_done のあとにまとめて出す
    fn plan_fills(&self, xc: &mut XCache, li: usize, on_cpu: Vec<usize>) {
        xc.plan_layer(li, on_cpu);
        if li == N_LAYER - MXFP8_FROM - 1 && !xc.pending.is_empty() {
            self.copy.wait(&self.token_done).unwrap();
            for (li, ex, victim) in std::mem::take(&mut xc.pending) {
                let e = &self.cpu.layers[MXFP8_FROM + li].experts;
                let mut at = xc.base + (victim * XSLOT) as u64;
                for (src, size) in [(e.w13, W13), (e.s13, S13), (e.w2, W2), (e.s2, S2)] {
                    // SAFETY: src はページ固定メモリ。枠は XSLOT バイトある
                    unsafe { result::memcpy_htod_async(at, &src[ex * size..(ex + 1) * size], self.copy.cu_stream()) }.unwrap();
                    at += size as u64;
                }
                xc.issued.push(victim);
            }
            self.fill_done.record(&self.copy).unwrap();
        }
    }

    /// (生成) 1トークン分の CUDA Graph を起動したあとに呼ぶ。グラフは 20〜23層の MoE の入力 h を主記憶に書いて待っているので、
    /// 層ごとに、選ばれた expert のうち枠にあるものを route で GPU に頼み、残りを CPU で計算して y に書く。
    /// OCTO_PROF を付けると、層ごとに h を待った時間と CPU の時間 (ms)、最後に残りの GPU の時間を出す
    fn serve_host(&self) {
        self.token_done.record(&self.stream).unwrap();
        let prof = std::env::var_os("OCTO_PROF").is_some();
        let mut ms = vec![];
        let seq = self.host_seq.borrow().clone();
        for ev in seq {
            let (li, gg) = match ev {
                HostEv::Attn(slot) => {
                    self.host_attn(slot);
                    continue;
                }
                HostEv::Moe(li, gg) => (li, gg),
            };
            let t0 = Instant::now();
            let h = self.host_h(li);
            let t1 = Instant::now();
            self.host_layer(li, &h, gg);
            if prof {
                ms.extend([(t1 - t0).as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3]);
            }
        }
        if prof {
            let t0 = Instant::now();
            self.stream.synchronize().unwrap();
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
            eprintln!("prof {ms:.2?}");
        }
    }

    /// (生成、主記憶に KV がある global 層) GPU が書いた q, r, sink を待ち、KV への注意を CPU で計算して返す。
    /// QSA 有効かつ予算超えのときは選択ブロック (+ 末尾トークン) のみを参照する
    fn host_attn(&self, slot: usize) {
        let at = self.ha.1 + slot * self.ha_stride;
        let flag = (at + HA_FQ) as *mut u32;
        let [kh, vh] = self.slots[slot].host.unwrap();
        let rel = model::bf_vec(self.cpu.layers[phys(slot)].rel_proj);
        let qsa_on = self.qsa.as_ref().is_some_and(|q| q.slot_fidx[slot].is_some());
        let t0 = Instant::now();
        // SAFETY: ha は主記憶の受け渡しの場所。GPU は旗が立つまで結果を読まない。KV は pos + 1 行まで書かれている
        unsafe {
            while std::ptr::read_volatile(flag) == 0 {
                std::hint::spin_loop();
                assert!(t0.elapsed().as_secs() < 30, "GPU が注意の入力を書かない");
            }
            std::ptr::write_volatile(flag, 0);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            let qr = std::slice::from_raw_parts((at + HA_Q) as *const f32, 3480);
            let out = std::slice::from_raw_parts_mut((at + HA_O) as *mut f32, 3072);
            let nsel = if qsa_on { std::ptr::read_volatile((at + HA_NSEL) as *const i32) } else { 0 };
            if nsel > 0 {
                let sel = std::slice::from_raw_parts((at + HA_SEL) as *const i32, nsel as usize);
                host_attn::attend_sparse(&qr[..3072], &qr[3072..3456], &qr[3456..], kh as *const u16, vh as *const u16, self.pos[0] + 1, &rel, sel, out);
            } else {
                host_attn::attend(&qr[..3072], &qr[3072..3456], &qr[3456..], kh as *const u16, vh as *const u16, self.pos[0] + 1, &rel, out);
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            std::ptr::write_volatile((at + HA_FO) as *mut u32, 1);
        }
    }

    /// 主記憶の、層 li の受け渡しの場所の off バイト目
    fn hx_at<T>(&self, li: usize, off: usize) -> *mut T {
        (self.hx.1 + li * HX + off) as *mut T
    }

    /// GPU が層 li の h を書くのを待って読む
    fn host_h(&self, li: usize) -> Vec<f32> {
        let flag = self.hx_at::<u32>(li, HX_FH);
        let t0 = Instant::now();
        // SAFETY: hx は主記憶に確保した受け渡しの場所。旗は GPU が書くので volatile で読む
        unsafe {
            while std::ptr::read_volatile(flag) == 0 {
                std::hint::spin_loop();
                assert!(t0.elapsed().as_secs() < 30, "GPU が 20〜23層の入力を書かない");
            }
            std::ptr::write_volatile(flag, 0);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            std::slice::from_raw_parts(self.hx_at::<f32>(li, HX_H), D).to_vec()
        }
    }

    /// 層 li (20 + li 層) の MoE。選ばれた expert のうち枠にあって中身が届いているものを GPU に頼み (route)、残りを同時に CPU で計算して y に書く。
    /// そのあと、CPU で計算した expert のうち選ばれた回数の多いものを、空いた枠か回数の最も少ない枠へ送ると決める。
    /// 転送は、CPU の計算と主記憶の帯域を取り合わず、GPU がまだ枠を読んでいるかもしれないので、このトークンのグラフが終わってから出す
    /// (デバッグ) OCTO_GPU_DUMP に、CPU の OCTO_DUMP と同じ形式で MoE の入力 h と route を書く。
    /// 層 (u32)、h [D] (f32)、expert [8] (u32)、重み [8] (f32) の繰り返し。
    /// OCTO_CPU_H に CPU 側ダンプのパスを渡すと、書き出しついでに先頭から比べて最初の差分を1行で出す (ファイルの添付が要らない)。
    fn gpu_dump(li: usize, h: &[f32], sel: &[usize], wts: &[f32]) {
        use std::io::Write;
        type Dump = (
            std::sync::Mutex<std::fs::File>, // 書き出し先
            Option<Vec<u8>>,                 // CPU 側ダンプ (OCTO_CPU_H)
            std::sync::atomic::AtomicUsize,  // 今何レコード目か
            std::sync::Mutex<(f32, usize)>,  // 今までの最大差分とそのレコード
            std::sync::atomic::AtomicBool,   // 大きい差分を1度だけ出すための旗
            std::sync::atomic::AtomicBool,   // route の不一致を1度だけ出すための旗
        );
        static F: std::sync::LazyLock<Option<Dump>> = std::sync::LazyLock::new(|| {
            std::env::var_os("OCTO_GPU_DUMP").map(|p| {
                let path = p.to_string_lossy();
                let cpu = std::env::var_os("OCTO_CPU_H").and_then(|p| std::fs::read(p).ok());
                eprintln!(
                    "[gpu_dump] 有効: {path} (CPU 比較: {}、CPU レコード数: {})",
                    if cpu.is_some() { "あり" } else { "なし" },
                    cpu.as_ref().map_or(0, |v| v.len() / 9284)
                );
                (
                    std::sync::Mutex::new(std::fs::File::create(p).expect("OCTO_GPU_DUMP のファイルを作れない")),
                    cpu,
                    std::sync::atomic::AtomicUsize::new(0),
                    std::sync::Mutex::new((0f32, 0)),
                    std::sync::atomic::AtomicBool::new(false),
                    std::sync::atomic::AtomicBool::new(false),
                )
            })
        });
        let Some((f, cpu, count, worst, printed, route_printed)) = &*F else { return };
        let mut b = (li as u32).to_le_bytes().to_vec();
        h.iter().for_each(|x| b.extend(x.to_le_bytes()));
        sel.iter().for_each(|&e| b.extend((e as u32).to_le_bytes()));
        wts.iter().for_each(|x| b.extend(x.to_le_bytes()));
        let n = b.len();
        f.lock().unwrap().write_all(&b).unwrap();
        let i = count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(cpu) = cpu {
            if (i + 1) * n <= cpu.len() {
                let c = &cpu[i * n..][..n];
                let mut d = 0f32;
                for j in 0..D {
                    let x = f32::from_le_bytes(c[4 + j * 4..][..4].try_into().unwrap());
                    d = d.max((x - h[j]).abs());
                }
                let w = {
                    let mut x = worst.lock().unwrap();
                    if d > x.0 {
                        *x = (d, i);
                    }
                    *x
                };
                // h が一致していても、ルーターが違えば MoE の結果は大きく狂う。id と重みも比べる
                let cs = 4 + D * 4;
                let cw = cs + TOP_K * 4;
                let cids = (0..TOP_K).map(|k| u32::from_le_bytes(c[cs + k * 4..][..4].try_into().unwrap()) as usize).collect::<Vec<_>>();
                let cwts = (0..TOP_K).map(|k| f32::from_le_bytes(c[cw + k * 4..][..4].try_into().unwrap())).collect::<Vec<_>>();
                if cids != sel && !route_printed.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!("[gpu_dump] first route diff record {i} layer {li} cpu ids {cids:?} gpu ids {sel:?}");
                }
                let dw = cwts.iter().zip(wts).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                if dw > 1e-3 && !route_printed.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!("[gpu_dump] first route weight diff record {i} layer {li} maxdiff {dw:.6} cpu {cwts:?} gpu {wts:?}");
                }
                // 1トークンは 48 回 layer() を通る。トークンごとの最大差分を出す
                if i % 48 == 47 {
                    eprintln!("[gpu_dump] token {} の終わり: 最大差分 {:.4} (record {})", i / 48, w.0, w.1);
                }
                if d > 0.05 && !printed.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    let at = |c: &[u8], k: usize| f32::from_le_bytes(c[4 + k * 4..][..4].try_into().unwrap()).to_string();
                    eprintln!(
                        "[gpu_dump] first big diff record {i} layer {li} maxdiff {d:.4} cpu {} {} {} gpu {:.4} {:.4} {:.4}",
                        at(c, 0),
                        at(c, 1),
                        at(c, 2),
                        h[0],
                        h[1],
                        h[2]
                    );
                }
            }
        } else if i == 0 {
            eprintln!("[gpu_dump] 最初のレコード: layer {li} h [{:.4} {:.4} {:.4}]", h[0], h[1], h[2]);
        }
    }

    fn host_layer(&self, li: usize, h: &[f32], gg: bool) {
        if gg {
            // GGUF expert は枠に積めないので、CPU で MoE 全体を計算して y だけを渡す
            if std::env::var_os("OCTO_GPU_DUMP").is_some() {
                let (sel, wts) = self.cpu.route(&self.cpu.layers[li], h);
                Self::gpu_dump(li, h, &sel, &wts);
            }
            let y = self.cpu.moe(&self.cpu.layers[li], h);
            unsafe {
                std::ptr::copy_nonoverlapping(y.as_ptr(), self.hx_at::<f32>(li, HX_Y), D);
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                std::ptr::write_volatile(self.hx_at::<u32>(li, HX_FY), 1);
            }
            return;
        }
        let l = &self.cpu.layers[MXFP8_FROM + li];
        let (sel, wts) = self.cpu.route(l, h);
        let mut xc = self.xc.borrow_mut();
        self.xc_tick(&mut xc, li);
        for (i, &e) in sel.iter().enumerate() {
            if wts[i] > 0.0 {
                xc.cnt[li][e] += 1.0;
            }
        }
        let (mut slots, mut g, mut n) = (0u64, [0.0f32; TOP_K], 0);
        let (mut on_cpu, mut cpu_wts) = (vec![], vec![]);
        for (&e, &w) in sel.iter().zip(&wts) {
            if w == 0.0 {
                continue;
            }
            match xc.slot[li][e] {
                Some(s) if xc.ready[s] => {
                    slots |= (s as u64) << (8 * n);
                    g[n] = w;
                    n += 1;
                }
                _ => {
                    on_cpu.push(e);
                    cpu_wts.push(w);
                }
            }
        }
        // SAFETY: hx は主記憶の受け渡しの場所。GPU は旗が立つまで route と y を読まない
        unsafe {
            std::ptr::write_volatile(self.hx_at::<u32>(li, HX_ROUTE), n as u32);
            std::ptr::write_volatile(self.hx_at::<u64>(li, HX_ROUTE + 8), slots);
            std::ptr::copy_nonoverlapping(g.as_ptr(), self.hx_at::<f32>(li, HX_ROUTE + 16), TOP_K);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            std::ptr::write_volatile(self.hx_at::<u32>(li, HX_FR), 1);
        }
        let y = if on_cpu.is_empty() { vec![0.0; D] } else { self.cpu.moe_some(l, h, &on_cpu, &cpu_wts) };
        // SAFETY: 同上
        unsafe {
            std::ptr::copy_nonoverlapping(y.as_ptr(), self.hx_at::<f32>(li, HX_Y), D);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            std::ptr::write_volatile(self.hx_at::<u32>(li, HX_FY), 1);
        }
        self.plan_fills(&mut xc, li, on_cpu);
    }

    /// prefill で大きい作業領域と置き場 (expert の先頭の reserved 枠) を使う前に呼ぶ。枠への転送が終わるのを待ち、その枠を空にする
    fn take_big(&self) {
        self.stream.wait(&self.fill_done).unwrap();
        let mut xc = self.xc.borrow_mut();
        // 待ったので、出した転送は全部届く
        for s in std::mem::take(&mut xc.issued) {
            xc.ready[s] = true;
        }
        for s in 0..xc.reserved {
            if let Some((l2, e2)) = xc.owner[s].take() {
                xc.slot[l2][e2] = None;
            }
            xc.ready[s] = false;
        }
    }

    /// (prefill) 20〜23層の MoE を、expert 8個ずつの組に分け、一部の組は PCIe で送って GPU で、残りは CPU で同時に計算する。
    /// b.h を読み b.y に書く
    fn hybrid_moe(&self, il: usize, t: usize) {
        let (b, l, cl) = (&self.big, &self.layers[il], &self.cpu.layers[il]);
        if cl.experts.gg.is_some() {
            // GGUF expert は GPU の枠に積めないので、トークンごとに CPU で計算する
            let h: Vec<f32> = self.dtoh(b.h, t * D);
            let y: Vec<f32> = h.chunks(D).flat_map(|x| self.cpu.moe(cl, x)).collect();
            self.htod(b.y, &y);
            return;
        }
        let n = t * TOP_K;
        self.gemm(l.router, b.h, b.rl, 128, D, t);
        k!(self, "topk", t, 128, 0; b.rl, l.router_bias, b.ids, b.wts);
        k!(self, "moe_sort", 1, 1024, 0; b.ids, n as i32, b.order, b.off);
        // SAFETY: yd は T*8*D 要素ある。CPU が受け持つ割り当ての行は 0 のまま moe_sum に渡る
        unsafe { result::memset_d8_async(b.yd, 0, n * D * 4, self.stream.cu_stream()) }.unwrap();
        let ids: Vec<i32> = self.dtoh(b.ids, n);
        let wts: Vec<f32> = self.dtoh(b.wts, n);
        let off: Vec<i32> = self.dtoh(b.off, N_EXP + 1);
        let h: Vec<f32> = self.dtoh(b.h, t * D);

        // GPU の手間は組の数、CPU の手間は割り当ての数に比例するとみて、割り当ての多い組から GPU に回す
        let count = |g: usize| (off[(g + 1) * GROUP] - off[g * GROUP]) as f64;
        let mut groups: Vec<usize> = (0..N_EXP / GROUP).filter(|&g| count(g) > 0.0).collect();
        groups.sort_by(|&a, &b| count(b).total_cmp(&count(a)));
        let mut cpu_cost = groups.iter().map(|&g| count(g)).sum::<f64>() * CPU_PER_ASSIGN;
        let mut k = 0;
        while k < groups.len() {
            let next = cpu_cost - count(groups[k]) * CPU_PER_ASSIGN;
            if ((k + 1) as f64 * GPU_PER_GROUP).max(next) >= (k as f64 * GPU_PER_GROUP).max(cpu_cost) {
                break;
            }
            cpu_cost = next;
            k += 1;
        }
        let mut on_gpu = [false; N_EXP];
        for &g in &groups[..k] {
            on_gpu[g * GROUP..(g + 1) * GROUP].fill(true);
        }

        let e = &cl.experts;
        let at = [0, GROUP * W13, GROUP * (W13 + S13), GROUP * (W13 + S13 + W2)];
        for (i, &g) in groups[..k].iter().enumerate() {
            let (s, e0) = (i % 2, g * GROUP);
            let st = self.staging[s];
            // 置き場 s を前に使った計算が終わってから上書きする
            self.copy.wait(&self.comp_done[s]).unwrap();
            for ((src, size), at) in [(e.w13, W13), (e.s13, S13), (e.w2, W2), (e.s2, S2)].into_iter().zip(at) {
                // SAFETY: src はページ固定メモリなので非同期に送れる。置き場は GROUP 個分ある
                unsafe { result::memcpy_htod_async(st + at as u64, &src[e0 * size..(e0 + GROUP) * size], self.copy.cu_stream()) }.unwrap();
            }
            self.up_done[s].record(&self.copy).unwrap();
            self.stream.wait(&self.up_done[s]).unwrap();
            let [w13, s13, w2, s2] = at.map(|a| st + a as u64);
            let (base, cnt) = (off[e0], off[e0 + GROUP] - off[e0]);
            k!(self, "gemm_mxfp8_grouped", (2 * FF / 64, GROUP), 128, 0;
                w13, s13, (2 * FF) as i32, D as i32, b.h, TOP_K as i32, b.order, b.off, e0 as i32, b.gu);
            k!(self, "situ_sel", (cnt as usize * FF).div_ceil(256), 256, 0; b.gu, b.act, b.order, base, cnt);
            k!(self, "gemm_mxfp8_grouped", (D / 64, GROUP), 128, 0; w2, s2, D as i32, FF as i32, b.act, 1i32, b.order, b.off, e0 as i32, b.yd);
            self.comp_done[s].record(&self.stream).unwrap();
        }
        // GPU が送って計算しているあいだに、残りの組を CPU で計算する
        let y = self.cpu.moe_batch(cl, &h, &ids, &wts, |ex| !on_gpu[ex]);
        self.htod(b.a, &y);
        self.moe_sum(t);
        k!(self, "add", (t * D).div_ceil(256), 256, 0; b.y, b.a, b.y, (t * D) as i32);
    }

    /// T トークン分のカーネル列を投げる。mode 0 (forward、prefill) は最後の行の logits と最大の位置、
    /// 1 (forward_greedy) は最後の行の最大の位置だけ (IQ4_XS なら logits は書かない)、
    /// 2 (verify) は単一ストリームの検証、3 (batch_decode) は複数ストリームの同時 1 トークン生成
    fn record(&self, si: usize, t: usize, mode: u8) {
        let batch = mode == 3;
        let b = self.bufs(t);
        let io = self.io_kind(t, mode);
        debug_assert!(io == Io::Dev || self.capturing.get());
        match io {
            Io::Hio => k!(self, "from_host", D.div_ceil(256), 256, 0; self.hio.0 + HIO_X as u64, self.hio.0 + HIO_POS as u64, b.x, b.pos),
            Io::Vhio => {
                let ni = if batch { (2 * SPEC_T) as i32 } else { 1i32 };
                k!(self, "from_host_n", (t * D).div_ceil(256), 256, 0; self.vhio.0 + VHIO_X as u64, self.vhio.0 + VHIO_POS as u64, b.x, b.pos, (t * D) as i32, ni);
            }
            Io::Dev => {}
        }
        let slab = |i: usize| f4(i * t * D); // [種類][T][D] の i 番目
        let save_seq = mode == 2;
        let mut nb = 0;
        for il in 0..CORE.0 {
            self.layer(il, il, il, &mut nb, None, t, si, batch, save_seq);
        }
        self.copy(b.prelude, b.x, t * D);
        let prelude_nb = nb;
        for pass in 0..PASSES {
            if pass > 0 {
                // 前の周の、最初のコアブロックより後のブロックと出力
                assert_eq!(nb, prelude_nb + 2);
                self.copy(b.bank, b.blocks + slab(prelude_nb + 1), t * D);
                self.copy(b.bank + slab(1), b.x, t * D);
                self.copy(b.x, b.prelude, t * D);
                nb = prelude_nb;
            }
            for ip in CORE.0..CORE.1 {
                let slot = if pass == 0 { ip } else { N_LAYER + (pass - 1) * (CORE.1 - CORE.0) + ip - CORE.0 };
                // メッセージはその周のバンクだけから決まる。小さいバッチでは 12 層分を周の始めに1回で作る
                let msgs = if pass == 0 {
                    None
                } else if t <= SPEC_T {
                    if ip == CORE.0 {
                        self.mix(b.bank, 1, b.bank + slab(1), self.msg_queries, 4 * (CORE.1 - CORE.0), b.msgs, t, None, b.rms + f4(4 * t));
                    }
                    Some(b.msgs + slab(4 * (ip - CORE.0)))
                } else {
                    self.mix(b.bank, 1, b.bank + slab(1), self.layers[ip].msg_query, 4, b.msgs, t, None, 0);
                    Some(b.msgs)
                };
                self.layer(ip, ip, slot, &mut nb, msgs, t, si, batch, save_seq);
            }
        }
        for il in CORE.1..N_LAYER {
            self.layer(il, il, il, &mut nb, None, t, si, batch, save_seq);
        }
        // 正規化した最後の隠れ状態は、下書きモデルの4つ目の入力でもある
        let normed = b.taps + f4(3 * b.cap * D);
        if !tail_fused(N_LAYER - 1, t) {
            self.mix(b.blocks, nb, b.x, self.output_query, 1, b.h, t, None, 0);
            k!(self, "rmsnorm", t, 256, 0; b.h, self.norm, normed, 0i32, t as i32);
        }
        // SAFETY: best は SPEC_T 個の u64 がある (n <= SPEC_T)
        let clear_best = |n: usize| unsafe { result::memset_d8_async(b.best, 0, n * 8, self.stream.cu_stream()) }.unwrap();
        let fused_best = self.unembed_iq4xs != 0 || self.unembed_s6 != 0;
        // softcap は単調なので、最大の位置は softcap の前の logits で求めてよい
        if mode == 2 || mode == 3 {
            if fused_best {
                clear_best(t);
                self.logits(normed, b.logits_all, t, b.best);
            } else {
                self.logits(normed, b.logits_all, t, 0);
                k!(self, "argmax_rows", t, 1024, 0; b.logits_all, 201024i32, VOCAB as i32, b.amax);
            }
            if io == Io::Vhio {
                let (src, n) = if fused_best { (b.best, 2 * t) } else { (b.amax, t) };
                k!(self, "done_host_u32", 1, 32, 0; src, self.vhio.0 + VHIO_RES as u64, self.vhio.0 + VHIO_DONE as u64, n as i32);
            }
            return;
        }
        let last = normed + f4((t - 1) * D);
        clear_best(1);
        if mode == 1 && fused_best {
            assert_eq!(t, 1);
            self.logits(last, 0, 1, b.best);
        } else {
            self.logits(last, b.logits, 1, 0);
            let host = if io == Io::Hio && mode == 0 { self.hio.0 + HIO_LOGITS as u64 } else { 0 };
            k!(self, "softcap", VOCAB.div_ceil(256), 256, 0; b.logits, VOCAB as i32, b.best, host);
        }
        if io == Io::Hio {
            k!(self, "done_host", 1, 32, 0; b.best, self.hio.0 + HIO_BEST as u64, self.hio.0 + HIO_DONE as u64);
        }
    }

    /// (prefill、主記憶の KV) 位置 0..pos+t の KV を KB 位置ずつ置き場に送り、塊ごとに注意を足し込む。
    /// GPU が主記憶を直接読むと、クエリのタイルごとに同じ KV を読み直すことになり遅い
    fn attn_host(&self, host: [usize; 2], l: &GLayer, t: usize) {
        // 置き場 1 つ (65.7 MB) に K と V が入る位置数 (1 位置 2 KB ずつ)。16 の倍数に切り下げる
        const KB: usize = GROUP * (W13 + S13 + W2 + S2) / 4096 / 16 * 16;
        let (b, st, end) = (&self.big, self.staging[0], self.pos[0] + t);
        for (i, b0) in (0..end).step_by(KB).enumerate() {
            let nb = KB.min(end - b0);
            for (j, &h) in host.iter().enumerate() {
                // SAFETY: host はページ固定の主記憶で、end 行以上ある。置き場は K と V で 2 * KB 行ある
                unsafe {
                    let src = std::slice::from_raw_parts((h as *const u16).add(b0 * 1024), nb * 1024);
                    result::memcpy_htod_async(st + (j * KB * 2048) as u64, src, self.stream.cu_stream()).unwrap();
                }
            }
            k!(self, "attn_blk", (8, t.div_ceil(32)), 128, 0;
                b.qx, st, st + (KB * 2048) as u64, b0 as i32, nb as i32, l.rel_proj, b.acc, b.pos, t as i32, (i == 0) as i32);
        }
        k!(self, "attn_fin", (24, t), 128, 0; b.qx, b.acc, b.o);
    }

    /// (prefill、主記憶の KV + QSA 疎注意) 16 トークングループごとに選択されたブロックの和集合だけを
    /// staging[0] にまとめて転送し、テンソルコアの `attn_fa_qsa` で計算する
    fn attn_host_qsa(&self, host: [usize; 2], l: &GLayer, qsa: &GQsa, t: usize) {
        const KB_BLKS: usize = GROUP * XSLOT / (4 * 2 * 2048);
        if qsa.k_blocks + 1 > KB_BLKS {
            self.attn_host(host, l, t);
            return;
        }
        let b = &self.big;
        let end = self.pos[0] + t;
        let n_groups = t.div_ceil(16);
        let sel_stride = qsa.k_blocks + 1;
        k!(self, "rel_table", (EXTENT / 128, (t * 24).div_ceil(32)), 256, 0; b.qx, l.rel_proj, b.relb, t as i32);
        let sel_host: Vec<i32> = self.dtoh(qsa.b_sel, n_groups * qsa.k_blocks);

        let flush = |g0: usize, g1: usize, u_blks: &[i32], sel_local: &[i32]| {
            let n_u = u_blks.len();
            let k_bytes = n_u * 4 * 2048;
            let [kh, vh] = host;
            let pin = self.kv_pin;
            // 各ユニークブロックの 4 行を主記憶の KV からページ固定バッファへ並列に集める (範囲外は 0)
            crate::pool::run(n_u, &|u| {
                let blk = u_blks[u] as usize;
                // SAFETY: kh, vh は end * 2048 バイト読める。pin は 2 * k_bytes <= PIN バイトある。u ごとに書く先は重ならない
                unsafe {
                    for sub in 0..4 {
                        let pos = blk * 4 + sub;
                        let dst_k = (pin + (u * 4 + sub) * 2048) as *mut u8;
                        let dst_v = (pin + k_bytes + (u * 4 + sub) * 2048) as *mut u8;
                        if pos < end {
                            std::ptr::copy_nonoverlapping((kh + pos * 2048) as *const u8, dst_k, 2048);
                            std::ptr::copy_nonoverlapping((vh + pos * 2048) as *const u8, dst_v, 2048);
                        } else {
                            std::ptr::write_bytes(dst_k, 0, 2048);
                            std::ptr::write_bytes(dst_v, 0, 2048);
                        }
                    }
                }
            });
            // SAFETY: pin は 2 * k_bytes <= PIN バイト、staging[0] は GROUP * XSLOT >= 2 * k_bytes バイトある
            unsafe {
                let src = std::slice::from_raw_parts(pin as *const u8, 2 * k_bytes);
                result::memcpy_htod_async(self.staging[0], src, self.stream.cu_stream()).unwrap();
            }
            self.htod(qsa.h_sel_local, sel_local);
            self.htod(qsa.h_blk_pos, u_blks);
            let kc_st = self.staging[0];
            let vc_st = self.staging[0] + k_bytes as u64;
            k!(self, "attn_fa_qsa", (8, g1 - g0), 96, 0;
                b.qx, kc_st, vc_st, b.relb, b.o, b.pos, qsa.h_sel_local, qsa.h_blk_pos,
                qsa.k_blocks as i32, sel_stride as i32, g0 as i32, t as i32);
            self.stream.synchronize().unwrap();
        };

        let mut g0 = 0usize;
        let mut map: HashMap<i32, i32> = HashMap::new();
        let mut u_blks: Vec<i32> = Vec::new();
        let mut sel_local: Vec<i32> = Vec::new();
        let mut req: Vec<i32> = Vec::with_capacity(sel_stride);
        for g in 0..n_groups {
            let p_last = self.pos[0] + ((g + 1) * 16).min(t) - 1;
            let n_full_blk = (p_last + 1) >> 2;
            let has_tail = ((p_last + 1) & 3) != 0;
            req.clear();
            if n_full_blk <= qsa.k_blocks {
                req.extend(0..n_full_blk as i32);
            } else {
                req.extend_from_slice(&sel_host[g * qsa.k_blocks..(g + 1) * qsa.k_blocks]);
            }
            if has_tail {
                req.push(n_full_blk as i32);
            }
            let add_cnt = req.iter().filter(|&&blk| !map.contains_key(&blk)).count();
            if g > g0 && u_blks.len() + add_cnt > KB_BLKS {
                flush(g0, g, &u_blks, &sel_local);
                g0 = g;
                map.clear();
                u_blks.clear();
                sel_local.clear();
            }
            for &blk in &req {
                let u = *map.entry(blk).or_insert_with(|| {
                    let idx = u_blks.len() as i32;
                    u_blks.push(blk);
                    idx
                });
                sel_local.push(u);
            }
            sel_local.resize((g - g0 + 1) * sel_stride, -1);
        }
        if g0 < n_groups {
            flush(g0, n_groups, &u_blks, &sel_local);
        }
    }

    /// QSA Indexer のキー更新・スコアリング・Top-K 選択を実行する。
    /// 戻り値 `(sel_ptr, use_qsa_attn)`。
    /// `t <= SPEC_T` は CUDA Graph 互換のため常に `_qsa` カーネルを起動し、カーネル内で予算判定する。
    fn run_qsa(&self, qsa: &GQsa, fidx: usize, xq: P, xk: P, t: usize, si: usize, batch: bool) -> (P, bool) {
        let b = self.bufs(t);
        let lq = &qsa.layers[fidx];
        let sids = b.pos + f4(SPEC_T);
        let bx = qsa.max_blocks.div_ceil(4).clamp(1, 256);
        if batch {
            k!(self, "qsa_k_proj_batch", (32, t), 128, 0; xk, lq.k_tail, lq.wk, qsa.b_kraw, b.pos, sids);
            k!(self, "qsa_k_commit_batch", (2, t), 128, 0;
                xk, lq.k_tail, qsa.b_kraw, lq.k_norm_w, lq.k_comp, b.pos, sids, qsa.max_blocks as i32, qsa.rope_theta);
            k!(self, "qsa_q_raw_small", (32, t), 128, 0;
                xq, lq.wq, qsa.b_qraw, b.pos, t as i32, qsa.k_blocks as i32, 1i32);
            k!(self, "qsa_q_norm_small", (4, t), 128, 0;
                qsa.b_qraw, lq.q_norm_w, qsa.s_qidx, b.pos, t as i32, qsa.k_blocks as i32, 1i32, qsa.rope_theta);
            k!(self, "qsa_score_batch", (bx, t), 128, 0;
                qsa.s_qidx, lq.k_comp, lq.w_head, qsa.s_scores, b.pos, sids,
                qsa.max_blocks as i32, qsa.max_blocks as i32, qsa.k_blocks as i32, qsa.sink_blocks as i32, qsa.local_blocks as i32);
            k!(self, "qsa_select_topk_batch", t, 256, 0; qsa.s_scores, qsa.s_sel, b.pos, qsa.max_blocks as i32, qsa.k_blocks as i32);
            return (qsa.s_sel, true);
        }
        let k_tail = lq.k_tail + (si * 4 * D * 4) as u64;
        let k_comp = lq.k_comp + (si * qsa.max_blocks * 128 * 2) as u64;
        if t <= SPEC_T {
            k!(self, "qsa_k_proj_small", 32, 128, 0; xk, k_tail, lq.wk, qsa.b_kraw, b.pos, t as i32);
            k!(self, "qsa_k_commit_small", 3, 128, 0; xk, k_tail, lq.k_seq, qsa.b_kraw, lq.k_norm_w, k_comp, b.pos, t as i32, qsa.rope_theta);
            k!(self, "qsa_q_raw_small", (32, t), 128, 0;
                xq, lq.wq, qsa.b_qraw, b.pos, t as i32, qsa.k_blocks as i32, 0i32);
            k!(self, "qsa_q_norm_small", (4, t), 128, 0;
                qsa.b_qraw, lq.q_norm_w, qsa.s_qidx, b.pos, t as i32, qsa.k_blocks as i32, 0i32, qsa.rope_theta);
            k!(self, "qsa_score_groups", (bx, 1), 128, 0;
                qsa.s_qidx, k_comp, lq.w_head, qsa.s_scores, b.pos, t as i32, 0i32,
                qsa.max_blocks as i32, qsa.k_blocks as i32, qsa.sink_blocks as i32, qsa.local_blocks as i32);
            k!(self, "qsa_select_topk", 1, 256, 0; qsa.s_scores, qsa.s_sel, b.pos, t as i32, 0i32, qsa.max_blocks as i32, qsa.k_blocks as i32);
            return (qsa.s_sel, true);
        }
        // prefill (t > SPEC_T): 任意の p0 アライメントに対応して k_tail と k_comp を更新する
        let p0 = self.pos[si];
        let head = p0 & 3;
        let mut idx = 0usize;
        if head > 0 {
            let take = t.min(4 - head);
            self.copy(k_tail + f4(head * D), xk, take * D);
            idx += take;
            if head + take == 4 {
                k!(self, "qsa_mean4", 1, 256, 0; k_tail, qsa.b_kmean, 1i32);
                k!(self, "gemm_f16", (128 / 64, 1), 128, 0; lq.wk, qsa.b_kmean, qsa.b_kraw, 128i32, D as i32, 1i32);
                k!(self, "qsa_k_norm_rope", 1, 128, 0; qsa.b_kraw, lq.k_norm_w, k_comp, (p0 >> 2) as i32, 1i32, qsa.rope_theta);
            }
        }
        let rem_t = t - idx;
        let n_tb = rem_t >> 2;
        if n_tb > 0 {
            let b0 = (p0 + idx) >> 2;
            k!(self, "qsa_mean4", n_tb, 256, 0; xk + f4(idx * D), qsa.b_kmean, n_tb as i32);
            k!(self, "gemm_f16", (128 / 64, n_tb.div_ceil(32)), 128, 0; lq.wk, qsa.b_kmean, qsa.b_kraw, 128i32, D as i32, n_tb as i32);
            k!(self, "qsa_k_norm_rope", n_tb, 128, 0; qsa.b_kraw, lq.k_norm_w, k_comp, b0 as i32, n_tb as i32, qsa.rope_theta);
            idx += n_tb * 4;
        }
        let tail_rem = t - idx;
        if tail_rem > 0 {
            self.copy(k_tail, xk + f4(idx * D), tail_rem * D);
        }
        let n_blk_max = (p0 + t) >> 2;
        if n_blk_max <= qsa.k_blocks {
            return (0, false);
        }
        k!(self, "gemm_f16", (512 / 64, t.div_ceil(32)), 128, 0; lq.wq, xq, qsa.b_qraw, 512i32, D as i32, t as i32);
        k!(self, "qsa_q_norm_rope", (t, 4), 128, 0; qsa.b_qraw, lq.q_norm_w, qsa.b_qidx, b.pos, t as i32, qsa.rope_theta);
        let n_groups = t.div_ceil(16);
        let bx_pp = n_blk_max.div_ceil(4).clamp(1, 256);
        for g0 in (0..n_groups).step_by(QSA_G_WAVE) {
            let ng = QSA_G_WAVE.min(n_groups - g0);
            k!(self, "qsa_score_groups", (bx_pp, ng), 128, 0;
                qsa.b_qidx, k_comp, lq.w_head, qsa.b_scores, b.pos, t as i32, g0 as i32,
                qsa.max_blocks as i32, qsa.k_blocks as i32, qsa.sink_blocks as i32, qsa.local_blocks as i32);
            k!(self, "qsa_select_topk", ng, 256, 0;
                qsa.b_scores, qsa.b_sel, b.pos, t as i32, g0 as i32, qsa.max_blocks as i32, qsa.k_blocks as i32);
        }
        (qsa.b_sel, true)
    }

    #[allow(clippy::too_many_arguments)]
    /// msgs はループの 2 周目以降のメッセージ [4][T][D] の場所。batch が true なら複数ストリーム同時 1 トークン生成
    fn layer(&self, il: usize, ip: usize, slot: usize, nb: &mut usize, msg: Option<P>, t: usize, si: usize, batch: bool, save_seq: bool) {
        let msgs = msg.is_some();
        let (l, s, b) = (&self.layers[il], &self.slots[slot], self.bufs(t));
        let slab = |i: usize| f4(i * t * D);
        let ti = t as i32;
        let kc = if batch { s.kc } else { self.slot_kc(slot, si, l.global) };
        let vc = if batch { s.vc } else { self.slot_vc(slot, si, l.global) };
        let hist = |k: usize| if batch { s.hist[k] } else { self.slot_hist(slot, si, k) };
        let sids = b.pos + f4(SPEC_T);
        let kv_rows = self.kv_rows(l.global) as i32;
        // attention の入力: SWA は1本、global は Q, K, V に1本ずつ
        // control がなければ、正規化も mix のカーネルでかける
        let wstride = if l.global { D } else { 0 };
        let fused = il > 0 && !msgs;
        if il > 0 && !tail_fused(il - 1, t) {
            self.mix(
                b.blocks,
                *nb,
                b.x,
                l.attn_query,
                if l.global { 3 } else { 1 },
                b.inp,
                t,
                fused.then_some((l.norms, wstride)),
                if msgs && t <= SPEC_T { b.rms } else { 0 },
            );
        } else if il == 0 {
            self.copy(b.inp, b.x, t * D);
        }
        // Q8 の control は rmsnorm までかける (T = 1 の GGUF は int8 量子化も融合。SQ-10 は 1 ブロック縮約より並列 quant_sk_x の方が速い)
        let ctrl_q8 = msgs && t <= SPEC_T && l.ctrl[0].down.q8;
        let qmode_t1 = if t == 1 {
            match l.experts {
                GExperts::Gg { .. } => 1i32,
                GExperts::Sk { tq: false, .. } => 2i32,
                _ => 0i32,
            }
        } else {
            0i32
        };
        let ctrl_quant = t == 1 && ctrl_q8 && qmode_t1 == 1;
        let separate = l.global || msgs;
        if msgs {
            // SWA は1本の入力から Q, K, V の3本を作る
            let mr = b.rms + f4((4 + 4 * (ip - CORE.0)) * t);
            self.control(b.inp, !l.global, b.inp, msg.unwrap(), &l.ctrl[..3], t, b.rms, mr, (l.norms, wstride), (0, 0, 0));
        }
        let n_in = if separate { 3 } else { 1 };
        if !fused && !ctrl_q8 {
            k!(self, "rmsnorm", n_in * t, 256, 0; b.inp, l.norms, b.inp, wstride as i32, ti);
        }
        let (xq, xk, xv) = if separate { (b.inp, b.inp + slab(1), b.inp + slab(2)) } else { (b.inp, b.inp, b.inp) };

        let nk = if l.global { 1024 + 32 } else { 1024 };
        if l.wq_bf != 0 {
            let (rq8, rqbf) = (6144usize, 408usize);
            if t == 1 {
                let grid = rq8 / 32 + (rqbf + 2 * nk).div_ceil(8);
                k!(self, "mv3_q8_bf16", grid, 256, 0;
                    l.wq.p, xq, b.qx, rq8 as i32, l.wq_bf, rqbf as i32, l.wk.p, xk, b.kx, nk as i32, l.wv.p, xv, b.vx, nk as i32);
            } else if t <= SPEC_T {
                let bf_warps = rqbf.div_ceil(4) + 2 * nk.div_ceil(4);
                let grid = rq8.div_ceil(32) + bf_warps.div_ceil(8);
                k!(self, "mv3_q8_bf16_t", grid, 256, 0;
                    l.wq.p, xq, b.qx, rq8 as i32, l.wq_bf, rqbf as i32, l.wk.p, xk, b.kx, nk as i32, l.wv.p, xv, b.vx, nk as i32, ti);
            } else {
                let (xq8, xs8) = (b.q8, b.q8 + (t * D) as u64);
                k!(self, "quant_q8", (t, (D / 64).div_ceil(8)), 256, 0; xq, D as i32, xq8, xs8, 0i32);
                if t >= 64 {
                    k!(self, "gemm_q8i2_qx", (rq8.div_ceil(128), t.div_ceil(64)), 256, 0; l.wq.p, xq8, xs8, b.qx, rq8 as i32, D as i32, ti);
                } else {
                    k!(self, "gemm_q8i_qx", (rq8.div_ceil(64), t.div_ceil(32)), 128, 0; l.wq.p, xq8, xs8, b.qx, rq8 as i32, D as i32, ti);
                }
                k!(self, "gemm_bf16_wr", (rqbf.div_ceil(64), t.div_ceil(32)), 128, 0; l.wq_bf, xq, b.qx, rqbf as i32, D as i32, ti);
                self.gemm_m(l.wk, xk, b.kx, nk, D, t);
                self.gemm_m(l.wv, xv, b.vx, nk, D, t);
            }
        } else if t == 1 && l.wq.q8 && l.wk.q8 && l.wv.q8 {
            k!(self, "mv3_q8", ((QX + 2 * nk).div_ceil(2) * 16).div_ceil(256), 256, 0;
                l.wq.p, xq, b.qx, QX as i32, l.wk.p, xk, b.kx, nk as i32, l.wv.p, xv, b.vx, nk as i32);
        } else if t == 1 && !l.wq.q8 && !l.wk.q8 && !l.wv.q8 {
            k!(self, "mv3_bf16", ((QX + 2 * nk) * 32).div_ceil(256), 256, 0;
                l.wq.p, xq, b.qx, QX as i32, l.wk.p, xk, b.kx, nk as i32, l.wv.p, xv, b.vx, nk as i32);
        } else if t <= SPEC_T && !l.wq.q8 && !l.wk.q8 && !l.wv.q8 {
            k!(self, "mv3_bf16_t", ((QX.div_ceil(4) + 2 * nk.div_ceil(4)) * 32).div_ceil(256), 256, 0;
                l.wq.p, xq, b.qx, QX as i32, l.wk.p, xk, b.kx, nk as i32, l.wv.p, xv, b.vx, nk as i32, ti);
        } else if t <= SPEC_T && l.wq.q8 && l.wk.q8 && l.wv.q8 {
            k!(self, "mv3_q8_t", QX.div_ceil(32) + 2 * nk.div_ceil(32), 256, 0;
                l.wq.p, xq, b.qx, QX as i32, l.wk.p, xk, b.kx, nk as i32, l.wv.p, xv, b.vx, nk as i32, ti);
        } else {
            self.gemm_m(l.wq, xq, b.qx, QX, D, t);
            self.gemm_m(l.wk, xk, b.kx, nk, D, t);
            self.gemm_m(l.wv, xv, b.vx, nk, D, t);
        }
        let dyn_ = l.global.then_some(1024);
        // 投機的デコードの検証 (mode == 2) のみ、外れた下書きを捨てられるよう畳み込みの入力を残す
        let seq = |k: usize| if save_seq && t <= SPEC_T { s.seq[k] } else { 0 };
        let ring = if l.global { 0 } else { self.ring as i32 };
        if t == 1 {
            k!(self, "qkv_conv_post", 64, 128, 0; b.qx, b.kx, b.vx, l.k_conv, l.v_conv, dyn_.map_or(-1, |d| d as i32),
                hist(0), hist(1), seq(0), seq(1), l.q_clip, l.rel_clip, b.pos, ring, kc, vc, s.host.is_some() as i32);
        } else if batch {
            k!(self, "qkv_conv_post_batch", (64, t), 128, 0; b.qx, b.kx, b.vx, l.k_conv, l.v_conv, dyn_.map_or(-1, |d| d as i32),
                hist(0), hist(1), l.q_clip, l.rel_clip, b.pos, sids, kv_rows, ring, kc, vc);
        } else if t <= SPEC_T && s.host.is_none() {
            k!(self, "qkv_conv_post_t", 64, 128, 0; b.qx, b.kx, b.vx, l.k_conv, l.v_conv, dyn_.map_or(-1, |d| d as i32),
                hist(0), hist(1), seq(0), seq(1), l.q_clip, l.rel_clip, b.pos, ring, kc, vc, ti);
        } else {
            self.conv(b.kx, nk, l.k_conv, dyn_, hist(0), b.kp, 1024, 1024, 128, t, seq(0), 0);
            self.conv(b.vx, nk, l.v_conv, dyn_, hist(1), b.vp, 1024, 1024, 128, t, seq(1), 0);
            k!(self, "qkv_post", (64, t), 128, 0; b.qx, b.kp, b.vp, l.q_clip, l.rel_clip, b.pos, ring, kc, vc);
        }
        let qsa_sel = if l.global
            && let Some(qsa) = &self.qsa
            && let Some(fidx) = qsa.slot_fidx[slot]
        {
            let (sel, sparse) = self.run_qsa(qsa, fidx, xq, xk, t, si, batch);
            sparse.then_some((qsa, sel))
        } else {
            None
        };
        if t == 1 && s.host.is_some() && self.capturing.get() {
            // 主記憶の KV は CPU が読んで注意を計算する (serve_host)
            let at = |off: usize| self.ha.0 + (slot * self.ha_stride + off) as u64;
            self.host_seq.borrow_mut().push(HostEv::Attn(slot));
            if let Some((qsa, sel)) = qsa_sel {
                k!(self, "attn_to_host_qsa", 1, 256, 0; b.qx, at(HA_Q), at(HA_FQ), sel, qsa.k_blocks as i32, b.pos, at(HA_NSEL), at(HA_SEL));
            } else {
                k!(self, "attn_to_host", 1, 256, 0; b.qx, at(HA_Q), at(HA_FQ));
            }
            k!(self, "wait_host", 1, 32, 0; at(HA_FO), 0u64, 0u64, 0i32);
            k!(self, "attn_from_host", 12, 256, 0; b.qx, at(HA_O), b.o);
        } else if batch {
            if let Some((qsa, sel)) = qsa_sel {
                k!(self, "attn_part_batch_qsa", (8, NSPLIT * t), 128, 0; b.qx, kc, vc, l.rel_proj, b.part, b.pos, sids, kv_rows, ring, b.o, b.done, sel, qsa.k_blocks as i32);
            } else {
                k!(self, "attn_part_batch", (8, NSPLIT * t), 128, 0; b.qx, kc, vc, l.rel_proj, b.part, b.pos, sids, kv_rows, ring, b.o, b.done);
            }
        } else if t > 1 && t <= SPEC_T && s.host.is_none() {
            // 検証は、T トークン x 3 ヘッドの行をまとめてテンソルコアで計算する (KV を1回だけ読む)
            if let Some((qsa, sel)) = qsa_sel {
                k!(self, "attn_tc_qsa", (8, NSPLIT), 128, 0; b.qx, kc, vc, l.rel_proj, b.part, b.pos, ring, b.o, b.done, ti, sel, qsa.k_blocks as i32);
            } else {
                k!(self, "attn_tc", (8, NSPLIT), 128, 0; b.qx, kc, vc, l.rel_proj, b.part, b.pos, ring, b.o, b.done, ti);
            }
        } else if t <= SPEC_T {
            if let Some((qsa, sel)) = qsa_sel {
                k!(self, "attn_part_qsa", (8, NSPLIT * t), 128, 0; b.qx, kc, vc, l.rel_proj, b.part, b.pos, ring, b.o, b.done, sel, qsa.k_blocks as i32, ti);
            } else {
                k!(self, "attn_part", (8, NSPLIT * t), 128, 0; b.qx, kc, vc, l.rel_proj, b.part, b.pos, ring, b.o, b.done);
            }
        } else if let Some(host) = s.host {
            if let Some((qsa, _)) = qsa_sel {
                self.attn_host_qsa(host, l, qsa, t);
            } else {
                self.attn_host(host, l, t);
            }
        } else if let Some((qsa, sel)) = qsa_sel {
            k!(self, "rel_table", (EXTENT / 128, (t * 24).div_ceil(32)), 256, 0; b.qx, l.rel_proj, b.relb, ti);
            k!(self, "attn_fa_qsa", (8, t.div_ceil(16)), 96, 0; b.qx, kc, vc, b.relb, b.o, b.pos, sel, 0u64, qsa.k_blocks as i32, qsa.k_blocks as i32, 0i32, ti);
        } else {
            k!(self, "attn_fa", (8, t.div_ceil(32)), 192, 0; b.qx, kc, vc, l.rel_proj, b.o, b.pos, ring, ti);
        }
        self.gemm_m(l.wo, b.o, b.a, D, 3072, t);
        let start = ip.is_multiple_of(BLOCK);
        let mlp_fused = !msgs;
        // (T = 1) 畳み込みと FFN の入力の mix を1回の起動で。GGUF / SQ-10 なら int8 量子化も融合 (control があれば control が書く)
        let mix_quant = t == 1 && !model::tracing() && !msgs && qmode_t1 != 0;
        if t == 1 && !model::tracing() {
            let q = if mix_quant { (b.q8, b.q8 + D as u64, qmode_t1) } else { (0, 0, 0) };
            let nw = if mlp_fused { (l.mlp_norm, 0) } else { (0, 0) };
            self.conv_mix(b.a, l.attn_conv, hist(2), seq(2), *nb, start, 0, l.mlp_query, 1, b.h, nw, if msgs { b.rms + f4(3) } else { 0 }, q);
            *nb += start as usize;
        } else {
            // 出力は、wo が読み終えた b.o に置く
            let res = if start { 0 } else { b.x };
            if batch {
                k!(self, "conv_batch", (D.div_ceil(64), t), 64, 0; b.a, l.attn_conv, hist(2), b.o, D as i32, sids, res);
            } else {
                self.conv(b.a, D, l.attn_conv, None, hist(2), b.o, D, D, D, t, seq(2), res);
            }
            // ブロックの先頭層は残差を引き継がず、入力をブロック列に積む
            if start {
                self.copy(b.blocks + slab(*nb), b.x, t * D);
                *nb += 1;
                self.copy(b.x, b.o, t * D);
            }
            self.mix(b.blocks, *nb, b.x, l.mlp_query, 1, b.h, t, mlp_fused.then_some((l.mlp_norm, 0)), if msgs && t <= SPEC_T { b.rms + f4(3 * t) } else { 0 });
        }
        if msgs {
            let q = if ctrl_quant { (b.q8, b.q8 + D as u64, qmode_t1) } else { (0, 0, 0) };
            let mr = b.rms + f4((4 + 4 * (ip - CORE.0) + 3) * t);
            self.control(b.h, false, b.h, msg.unwrap() + slab(3), &l.ctrl[3..], t, b.rms + f4(3 * t), mr, (l.mlp_norm, 0), q);
        }
        if !mlp_fused && !ctrl_q8 {
            k!(self, "rmsnorm", t, 256, 0; b.h, l.mlp_norm, b.h, 0i32, ti);
        }
        if !matches!(l.experts, GExperts::Host) {
            if t == 1 {
                k!(self, "router_topk", 36, 256, 0; l.router, b.h, b.rl, l.router_bias, b.ids, b.wts, b.done + f4(SPEC_T * 24), b.gf);
            } else if t <= SPEC_T {
                let (ord, off) = if matches!(l.experts, GExperts::Gg { .. } | GExperts::Sk { tq: false, .. }) { (b.order, b.off) } else { (0, 0) };
                k!(self, "router_topk_t", 36, 256, 0; l.router, b.h, b.rl, l.router_bias, b.ids, b.wts, b.done + f4(SPEC_T * 24), ti, ord, off, b.gf);
            } else {
                self.gemm(l.router, b.h, b.rl, 128, D, t);
                k!(self, "topk", t, 128, 0; b.rl, l.router_bias, b.ids, b.wts);
            }
        }
        // (デバッグ) GPU dequant 経路でも MoE 入力 h を出す。dtoh で同期するので CUDA Graph を切る
        // OCTO_TRACE=1 なら capturing=false になり、ここから全48層分が CPU の OCTO_DUMP と同じ形式で出る
        if t == 1 && !self.capturing.get() && std::env::var_os("OCTO_GPU_DUMP").is_some() {
            let h = self.dtoh(b.h, D);
            // GPU dequant 経路では GPU が選んだ id/重みを出す。OCTO_GG_CPU=1 のときは
            // router カーネルが走らないので、実際に MoE が使う CPU route を出す
            let (sel, wts) = if matches!(l.experts, GExperts::Host) {
                let (s, w) = self.cpu.route(&self.cpu.layers[il], &h);
                (s.to_vec(), w.to_vec())
            } else {
                let ids: Vec<i32> = self.dtoh(b.ids, TOP_K);
                (ids.into_iter().map(|x| x as usize).collect(), self.dtoh(b.wts, TOP_K))
            };
            Self::gpu_dump(il, &h, &sel, &wts);
        }
        match l.experts {
            GExperts::Sk { tab, ixd, tq, sf4_ids, n_sf4 } => {
                // 活性は f16 にして並べ替えておく (置き場は、この後の down が書く yd)。トレリスの expert には回転した活性 hr も作る
                let hh = b.yd;
                let hr = if tq { b.yd + (t * D * 2) as u64 } else { hh };
                let n = (t * TOP_K) as i32;
                let [sg_d, q_d, sg_ff, q_ff] = self.rot;
                if t <= SPEC_T && !tq {
                    let (xq, xss) = (b.q8, b.q8 + (t * D) as u64);
                    let (aq, ass) = (b.act, b.act + (t * TOP_K * FF) as u64);
                    if !ctrl_quant && !mix_quant {
                        k!(self, "quant_sk_x", (D / 256, t), 128, 0; b.h, xq, xss);
                    }
                    if t == 1 {
                        k!(self, "moe_sk_up_t1", (2 * FF / 128, TOP_K), 128, 0; tab, xq, xss, b.ids, ixd, aq, ass);
                        k!(self, "moe_sk_down_t1", (D / 128, TOP_K), 128, 0; tab, aq, ass, b.ids, b.wts, b.yd, b.done, b.y);
                    } else {
                        let ne = (t * TOP_K).min(N_EXP);
                        k!(self, "moe_sk_up_t", (2 * FF / 128, ne), 128, 0; tab, xq, xss, b.order, b.off, aq, ass, ixd);
                        k!(self, "moe_sk_down_t", (D / 128, ne), 128, 0; tab, aq, ass, b.order, b.off, b.yd);
                        self.moe_sum(t);
                    }
                } else {
                    let need_grouped = tq || n_sf4 > 0;
                    if need_grouped {
                        k!(self, "f16_perm", (t * D).div_ceil(256), 256, 0; b.h, hh, (t * D) as i32);
                        if tq {
                            k!(self, "rot_tq", t, 256, 0; hh, hr, D as i32, sg_d, q_d, 0u64, 0u64);
                        }
                    }
                    // down の入力 act のうち、トレリスの expert の行を回す
                    let rot_act = |s: &Self| {
                        if tq {
                            k!(s, "rot_tq", t * TOP_K, 256, 0; b.act, b.act, FF as i32, sg_ff, q_ff, tab, b.ids);
                        }
                    };
                    if t <= SPEC_T {
                        k!(self, "moe_skb", (t * TOP_K, 2 * FF / 128), 128, 0; tab, 0i32, (2 * FF) as i32, D as i32, hh, b.ids, ti, b.gu);
                        if tq {
                            k!(self, "moe_tqb", (t * TOP_K, 2 * FF / 128), 256, 0; tab, 0i32, (2 * FF) as i32, D as i32, hr, b.ids, ti, b.gu);
                        }
                        k!(self, "situ_sk", (t * TOP_K * FF).div_ceil(256), 256, 0; b.gu, b.act, b.ids, ixd, n);
                        rot_act(self);
                        k!(self, "moe_skb", (t * TOP_K, D / 128), 128, 0; tab, 1i32, D as i32, FF as i32, b.act, b.ids, ti, b.yd);
                        if tq {
                            k!(self, "moe_tqb", (t * TOP_K, D / 128), 256, 0; tab, 1i32, D as i32, FF as i32, b.act, b.ids, ti, b.yd);
                        }
                        self.moe_sum(t);
                    } else {
                        k!(self, "moe_sort", 1, 1024, 0; b.ids, n, b.order, b.off);
                        // S_K の expert は gemm_sk_i8、SF4 (または trellis) は gemm_sk_grouped で計算する。SF4 が 0 個の層では f16_perm と gemm_sk_grouped を省く
                        let (xq, xs) = (b.q8, b.q8 + (t * D) as u64);
                        let (aq, as_) = (b.aq, b.aq + (t * TOP_K * FF) as u64);
                        k!(self, "quant_q8", (t, (D / 64).div_ceil(8)), 256, 0; b.h, D as i32, xq, xs, 1i32);
                        let (ge, elist) = if tq { (128, 0) } else { (n_sf4, sf4_ids) };
                        if need_grouped {
                            k!(self, "gemm_sk_grouped", (2 * FF / 64, ge * SKP), 128, 0; tab, 0i32, (2 * FF) as i32, D as i32, hh, hr, TOP_K as i32, b.order, b.off, b.gu, b.act, ixd, elist);
                        }
                        k!(self, "gemm_sk_i8", (2 * FF / 64, 128 * SKI), 128, 0; tab, 0i32, (2 * FF) as i32, D as i32, xq, xs, TOP_K as i32, b.order, b.off, b.gu, aq, as_, ixd);
                        rot_act(self);
                        if need_grouped {
                            k!(self, "gemm_sk_grouped", (D / 64, ge * SKP), 128, 0; tab, 1i32, D as i32, FF as i32, b.act, b.act, 1i32, b.order, b.off, b.yd, b.act, ixd, elist);
                        }
                        k!(self, "gemm_sk_i8", (D / 64, 128 * SKI), 128, 0; tab, 1i32, D as i32, FF as i32, aq, as_, 1i32, b.order, b.off, b.yd, aq, as_, ixd);
                        self.moe_sum(t);
                    }
                }
            }
            GExperts::Fp4([w13, s13, a13, w2, s2, a2]) => {
                if t <= SPEC_T {
                    k!(self, "moe_up_nvfp4", (t * TOP_K * FF / 4 * 32).div_ceil(256), 256, 0; w13, s13, a13, b.ids, b.h, b.act, ti);
                    k!(self, "moe_down_nvfp4", (t * D / 2 * 32).div_ceil(256), 256, 0; w2, s2, a2, b.ids, b.wts, b.act, b.y, ti);
                } else {
                    let n = (t * TOP_K) as i32;
                    k!(self, "moe_sort", 1, 1024, 0; b.ids, n, b.order, b.off);
                    k!(self, "gemm_nvfp4_grouped", (2 * FF / 64, 128), 128, 0;
                        w13, s13, a13, (2 * FF) as i32, D as i32, b.h, TOP_K as i32, b.order, b.off, b.gu);
                    k!(self, "situ_rows", (t * TOP_K * FF).div_ceil(256), 256, 0; b.gu, b.act, n);
                    k!(self, "gemm_nvfp4_grouped", (D / 64, 128), 128, 0; w2, s2, a2, D as i32, FF as i32, b.act, 1i32, b.order, b.off, b.yd);
                    self.moe_sum(t);
                }
            }
            GExperts::Gg { w13, w2, ty13, ty2, row13, row2 } => {
                // GGUF の量子化重みは VRAM に常駐しているので、CPU を挟まず dequant しながら計算する
                let tab = self.gg_tab;
                let n = (t * TOP_K) as i32;
                let (xq, xs) = (b.q8, b.q8 + (t * D) as u64);
                let (aq, as_) = (b.aq, b.aq + (t * TOP_K * FF) as u64);
                if !ctrl_quant && !mix_quant {
                    k!(self, "quant_q8", (t, (D / 64).div_ceil(8)), 256, 0; b.h, D as i32, xq, xs, 0i32);
                }
                if t > 1 {
                    // 検証と prefill では複数トークンが同じ expert を選ぶ。expert 順にまとめて
                    // dequant を共有し、yd に書いた寄与を moe_sum で重み付けして足す。
                    // 検証 (t <= SPEC_T) は router_topk_t の中でソート済み
                    if t > SPEC_T {
                        k!(self, "moe_sort", 1, 1024, 0; b.ids, n, b.order, b.off);
                    }
                    // 使われる expert は多くても t * TOP_K 個。グリッドの y はその数だけにする
                    let ne = (t * TOP_K).min(N_EXP);
                    if t > 32 && !gg_scalar() {
                        // prefill は全形式を int8 テンソルコア (mma_s8, 64x128) で掛ける
                        k!(self, "moe_gg_gemm_i8", (2 * FF / 64, ne), 256, gg_tab_smem(ty13);
                            w13, tab, ty13 as i32, row13, D as i32, (2 * FF) as i32, b.order, b.off, xq, xs, TOP_K as i32, 64i32, b.gu, 1i32);
                        k!(self, "situ_q8_32", (t * TOP_K * (FF / 32)).div_ceil(8), 256, 0; b.gu, aq, as_, n);
                        k!(self, "moe_gg_gemm_i8", (D / 64, ne), 256, gg_tab_smem(ty2);
                            w2, tab, ty2 as i32, row2, FF as i32, D as i32, b.order, b.off, aq, as_, 1i32, 32i32, b.yd, 0i32);
                    } else {
                        let sm13 = gg_tab_smem(ty13) + (4 * 64 * 4) as u32;
                        let sm2 = gg_tab_smem(ty2) + 8 * (FF + FF / 32 * 4) as u32;
                        k!(self, gg_kernel(0, ty13), (FF / 64, ne), 256, sm13;
                            w13, tab, row13, b.order, b.off, xq, xs, aq, as_);
                        k!(self, gg_kernel(1, ty2), (D / 32, ne), 256, sm2;
                            w2, tab, row2, b.order, b.off, aq, as_, b.yd);
                    }
                    self.moe_sum(t);
                } else {
                    let sm13 = gg_tab_smem(ty13) + (D + (D / 64) * 4 + 64 * 4) as u32;
                    let sm2 = gg_tab_smem(ty2) + (TOP_K * (FF + FF / 32 * 4)) as u32;
                    k!(self, gg_kernel(2, ty13), TOP_K * (FF / 64), 256, sm13;
                        w13, tab, row13, b.ids, xq, xs, aq, as_);
                    k!(self, gg_kernel(3, ty2), D / 16, 256, sm2;
                        w2, tab, row2, b.ids, b.wts, aq, as_, b.y);
                }
            }
            // CPU との受け渡しをグラフの中で待つ (serve_host)。グラフを切らずに 1 トークンを回す
            GExperts::Host if t == 1 && self.capturing.get() => {
                let gg = self.cpu.layers[il].experts.gg.is_some();
                let li = if gg { il } else { il - MXFP8_FROM };
                let at = |off: usize| self.hx.0 + (li * HX + off) as u64;
                self.host_seq.borrow_mut().push(HostEv::Moe(li, gg));
                k!(self, "to_host", 1, 256, 0; b.h, at(HX_H), at(HX_FH));
                if gg {
                    // GGUF は枠が無いので CPU の MoE 結果をそのまま b.y に置く
                    unsafe { result::memset_d8_async(b.y, 0, D * 4, self.stream.cu_stream()) }.unwrap();
                    k!(self, "wait_host", 1, 32, 0; at(HX_FY), 0u64, 0u64, 0i32);
                    k!(self, "add_host", D.div_ceil(256), 256, 0; b.y, at(HX_Y), b.y);
                } else {
                    let base = self.xc.borrow().base;
                    k!(self, "wait_host", 1, 32, 0; at(HX_FR), at(HX_ROUTE), b.route, 12i32);
                    k!(self, "moe_up_mx", (TOP_K * FF * 32).div_ceil(256), 256, 0; base, b.route, b.h, b.act);
                    k!(self, "moe_down_mx", (D * 32).div_ceil(256), 256, 0; base, b.route, b.act, b.yd);
                    k!(self, "wait_host", 1, 32, 0; at(HX_FY), 0u64, 0u64, 0i32);
                    k!(self, "add_host", D.div_ceil(256), 256, 0; b.yd, at(HX_Y), b.y);
                }
            }
            GExperts::Host if t <= SPEC_T => {
                if self.capturing.get() {
                    self.moe_seq.borrow_mut().push(il);
                }
                self.end();
                self.cpu_moe(il, t);
                self.begin();
            }
            GExperts::Host => self.hybrid_moe(il, t),
        }
        let tap = TAP_SLOTS.iter().position(|&s| s == slot).map(|j| b.taps + f4(j * b.cap * D));
        if tail_fused(il, t) {
            // 畳み込みと、次の層の注意の入力の mix (最後の層なら出力の mix と rmsnorm) を1回の起動で
            let (queries, nq, out, nw, rms) = if il == N_LAYER - 1 {
                (self.output_query, 1, b.taps + f4(3 * b.cap * D), (self.norm, 0), 0)
            } else {
                // 周の境目はまとめないので、次の層も同じ周 (msgs の有無が同じ)
                let n = &self.layers[il + 1];
                let nw = if msgs { (0, 0) } else { (n.norms, if n.global { D } else { 0 }) };
                (n.attn_query, if n.global { 3 } else { 1 }, b.inp, nw, if msgs { b.rms } else { 0 })
            };
            self.conv_mix(b.y, l.mlp_conv, hist(3), seq(3), *nb, false, tap.unwrap_or(0), queries, nq, out, nw, rms, (0, 0, 0));
        } else {
            if batch {
                k!(self, "conv_batch", (D.div_ceil(64), t), 64, 0; b.y, l.mlp_conv, hist(3), b.a, D as i32, sids, b.x);
            } else {
                self.conv(b.y, D, l.mlp_conv, None, hist(3), b.a, D, D, D, t, seq(3), b.x);
            }
            if let Some(tap) = tap {
                self.copy(tap, b.x, t * D);
            }
        }
        if model::tracing() && t == 1 {
            model::trace(slot, &self.dtoh(b.x, D));
        }
    }
}

/// (T = 1、トレースなし) 層 il の最後の畳み込みを、次の mix (次の層の注意の入力、最後の層なら出力の mix と rmsnorm) と
/// 1回の起動 (conv_mix) にまとめるか。周の境目 (prelude を写す CORE.0 - 1、バンクを入れ替える CORE.1 - 1) はまとめない
fn tail_fused(il: usize, t: usize) -> bool {
    t == 1 && !model::tracing() && il + 1 != CORE.0 && il + 1 != CORE.1
}

/// OCTO_STAMP を付けると、生成の CUDA Graph の各カーネルのあとに GPU の時刻を記録し、トークンごとにカーネルの種類別の時間 (直前の記録からの差) を出す
fn stamping() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("OCTO_STAMP").is_some());
    *ON
}

/// OCTO_GG_SCALAR を付けると、prefill の GGUF の expert をテンソルコアではなく検証と同じスカラー積で計算する (比べるため)
fn gg_scalar() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("OCTO_GG_SCALAR").is_some());
    *ON
}

/// gpu.cu の gg_hi(ty) - gg_lo(ty) と同じ (動的共有メモリに載せる格子表のバイト数)
fn gg_tab_smem(ty: u32) -> u32 {
    match ty {
        19 | 29 => 8_192, // IQ1_S / IQ1_M
        22 => 4_096,      // IQ2_S
        17 => 2_560,      // IQ2_XS (+ KSIGNS_P)
        16 => 1_536,      // IQ2_XXS (+ KSIGNS_P)
        21 => 2_048,      // IQ3_S
        18 => 1_152,      // IQ3_XXS (+ KSIGNS)
        _ => 0,
    }
}

/// kind: 0=up_sorted, 1=down_sorted, 2=up, 3=down
fn gg_kernel(kind: usize, ty: u32) -> &'static str {
    let idx = match ty {
        19 => 0,
        29 => 1,
        16 => 2,
        17 => 3,
        22 => 4,
        18 => 5,
        21 => 6,
        42 => 7,
        20 => 8,
        _ => panic!("未対応の GGUF 形式 {ty}"),
    };
    const NAMES: [[&str; 9]; 4] = [
        [
            "moe_up_gg_sorted_19",
            "moe_up_gg_sorted_29",
            "moe_up_gg_sorted_16",
            "moe_up_gg_sorted_17",
            "moe_up_gg_sorted_22",
            "moe_up_gg_sorted_18",
            "moe_up_gg_sorted_21",
            "moe_up_gg_sorted_42",
            "moe_up_gg_sorted_20",
        ],
        [
            "moe_down_gg_sorted_19",
            "moe_down_gg_sorted_29",
            "moe_down_gg_sorted_16",
            "moe_down_gg_sorted_17",
            "moe_down_gg_sorted_22",
            "moe_down_gg_sorted_18",
            "moe_down_gg_sorted_21",
            "moe_down_gg_sorted_42",
            "moe_down_gg_sorted_20",
        ],
        ["moe_up_gg_19", "moe_up_gg_29", "moe_up_gg_16", "moe_up_gg_17", "moe_up_gg_22", "moe_up_gg_18", "moe_up_gg_21", "moe_up_gg_42", "moe_up_gg_20"],
        [
            "moe_down_gg_19",
            "moe_down_gg_29",
            "moe_down_gg_16",
            "moe_down_gg_17",
            "moe_down_gg_22",
            "moe_down_gg_18",
            "moe_down_gg_21",
            "moe_down_gg_42",
            "moe_down_gg_20",
        ],
    ];
    NAMES[kind][idx]
}

fn phys(slot: usize) -> usize {
    if slot < N_LAYER { slot } else { CORE.0 + (slot - N_LAYER) % (CORE.1 - CORE.0) }
}

/// ページ固定のバッファを経由して VRAM に送る。mmap した領域から直接送ると 0.07 GB/s しか出ない。
struct Uploader {
    stream: Arc<CudaStream>,
    pin: *mut u8,
    total: usize,
}

const PIN: usize = 64 << 20;

impl Uploader {
    fn new(stream: &Arc<CudaStream>) -> Self {
        // SAFETY: 確保に失敗したらエラーで止まる。解放はしない (プロセスの終わりまで使う)
        let pin = unsafe { result::malloc_host(PIN, 0) }.expect("ページ固定メモリを確保できない") as *mut u8;
        Self { stream: stream.clone(), pin, total: 0 }
    }

    fn alloc(&mut self, n: usize) -> P {
        // SAFETY: 確保するだけ。解放はしない
        let p = unsafe { result::malloc_sync(n.max(4)) }.unwrap_or_else(|e| panic!("VRAM を {n} バイト確保できない: {e}"));
        self.total += n;
        p
    }

    fn zeros(&mut self, n: usize) -> P {
        let p = self.alloc(n);
        // SAFETY: p は n.max(4) バイト確保してある
        unsafe { result::memset_d8_async(p, 0, n.max(4), self.stream.cu_stream()) }.unwrap();
        p
    }

    fn bytes(&mut self, src: &[u8]) -> P {
        let p = self.alloc(src.len());
        self.to(p, src);
        p
    }

    /// 確保済みの dst に送る。送り終わるまで待つ
    fn to(&mut self, dst: P, src: &[u8]) {
        for (i, c) in src.chunks(PIN).enumerate() {
            // SAFETY: pin は PIN バイトある。前の転送が終わってから上書きする
            unsafe {
                par_copy(c, self.pin);
                let staged = std::slice::from_raw_parts(self.pin, c.len());
                result::memcpy_htod_async(dst + (i * PIN) as u64, staged, self.stream.cu_stream()).unwrap();
            }
            self.stream.synchronize().unwrap();
        }
    }
}

/// ページ固定メモリに写す。解放はしない (プロセスの終わりまで使う)
fn pin(src: &[u8]) -> &'static [u8] {
    // SAFETY: 確保した領域に src を写し、その領域を指すスライスを返す
    unsafe {
        let p = result::malloc_host(src.len(), 0).expect("ページ固定メモリを確保できない") as *mut u8;
        par_copy(src, p);
        std::slice::from_raw_parts(p, src.len())
    }
}

/// 複数の `(src_addr, dst_addr, len)` をまとめてコピーする。合計が大きいときは常駐スレッドプールで並列化する。
///
/// # Safety
/// 各 `(src_addr, len)` は読み込み可能、各 `(dst_addr, len)` は書き込み可能で互いに重ならないこと
unsafe fn copy_segments(segs: &[(usize, usize, usize)], total: usize) {
    if total < (4 << 20) || crate::pool::workers() <= 1 {
        for &(src, dst, len) in segs {
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
        }
        return;
    }
    const TARGET: usize = 2 << 20;
    let mut flat: Vec<(usize, usize, usize)> = Vec::with_capacity(segs.len() + total / TARGET);
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut r_start = 0usize;
    let mut r_bytes = 0usize;
    for &(src, dst, len) in segs {
        if len > TARGET {
            if r_start < flat.len() {
                ranges.push((r_start, flat.len()));
                r_bytes = 0;
            }
            let mut off = 0usize;
            while off < len {
                let k = TARGET.min(len - off);
                flat.push((src + off, dst + off, k));
                ranges.push((flat.len() - 1, flat.len()));
                off += k;
            }
            r_start = flat.len();
        } else {
            if r_bytes + len > TARGET && r_start < flat.len() {
                ranges.push((r_start, flat.len()));
                r_start = flat.len();
                r_bytes = 0;
            }
            flat.push((src, dst, len));
            r_bytes += len;
        }
    }
    if r_start < flat.len() {
        ranges.push((r_start, flat.len()));
    }
    crate::pool::run(ranges.len(), &|ti| {
        let (a, b) = ranges[ti];
        for &(src, dst, len) in &flat[a..b] {
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
        }
    });
}

/// 重みを常駐スレッドプールで写す。mmap のページフォルトも各ワーカーに分かれる
///
/// # Safety
/// dst は src.len() バイト書き込めて、src と重ならない
unsafe fn par_copy(src: &[u8], dst: *mut u8) {
    unsafe { copy_segments(&[(src.as_ptr() as usize, dst as usize, src.len())], src.len()) };
}

mod dflash2;
mod draft;
mod host_attn;
pub use dflash2::DFlash2;
pub use draft::DSpark;

/// 投機的デコードの下書きモデル
pub enum Drafter {
    DSpark(DSpark),
    DFlash2(DFlash2),
}

impl Drafter {
    /// dir の下書きモデルのファイル。dflash2.safetensors があれば DFlash2、無ければ mtp.safetensors (DSpark)。
    /// OCTO_DRAFT=dspark なら DSpark にする
    pub fn file(dir: &std::path::Path) -> Option<std::path::PathBuf> {
        let dspark = std::env::var("OCTO_DRAFT").is_ok_and(|v| v == "dspark");
        let f = if dspark { None } else { Some(dir.join("dflash2.safetensors")).filter(|f| f.exists()) };
        f.or_else(|| Some(dir.join("mtp.safetensors")).filter(|f| f.exists()))
    }

    pub fn load(g: &Gpu, file: &std::path::Path) -> Self {
        if file.ends_with("dflash2.safetensors") { Self::DFlash2(DFlash2::load(g, file)) } else { Self::DSpark(DSpark::load(g, file)) }
    }

    pub fn reset(&mut self) {
        match self {
            Self::DSpark(d) => d.reset(),
            Self::DFlash2(d) => d.reset(),
        }
    }

    fn kv_regions(&self, n: usize) -> Vec<(P, usize)> {
        match self {
            Self::DSpark(d) => d.kv_regions(n),
            Self::DFlash2(d) => d.kv_regions(n),
        }
    }

    fn set_ctx_end(&mut self, n: usize) {
        match self {
            Self::DSpark(d) => d.ctx_end = n,
            Self::DFlash2(d) => d.ctx_end = n,
        }
    }

    /// 本体が今処理した n トークン (g.taps の行 0..n) を文脈に加える
    pub fn add_ctx(&mut self, g: &Gpu, n: usize) {
        match self {
            Self::DSpark(d) => d.add_ctx(g, n),
            Self::DFlash2(d) => d.add_ctx(g, n),
        }
    }

    /// next の後に続くトークンを最大 max 個推測する
    pub fn draft(&mut self, g: &Gpu, next: u32, max: usize) -> Vec<u32> {
        match self {
            Self::DSpark(d) => d.draft(g, next, max),
            Self::DFlash2(d) => d.draft(g, next, max),
        }
    }
}

/// global 層の KV を GPU に置くときのバイト数 (K と V の両方、全スロット分)
fn kv_gpu_bytes(n_ctx: usize, bytes_per_pos: usize) -> usize {
    (0..N_SLOT).filter(|&s| GLOBAL_LAYERS.contains(&phys(s))).count() * n_ctx * 2 * bytes_per_pos
}

/// 文脈が長く、VRAM に KV と最低限の expert の枠を置く余裕がないときだけ主記憶へ回す。
/// 余裕があれば VRAM_CTX を超えても GPU に置く (CPU の注意は使わない)。
fn need_host_kv(n_ctx: usize, has_mx_or_gg: bool, free: usize, bytes_per_pos: usize, reserved_bytes: usize) -> bool {
    if n_ctx <= VRAM_CTX || !has_mx_or_gg {
        return false;
    }
    free < kv_gpu_bytes(n_ctx, bytes_per_pos) + reserved_bytes + VRAM_MARGIN + KV_HEADROOM
}

/// global 層の KV の形式 (gpu.cu の KVQ)。0 は bf16、1 は FP8。OCTO_KV (bf16 か fp8) で決め、無ければ文脈長の上限が VRAM_CTX を超えるとき FP8。
/// KV が主記憶にあるときは CPU が bf16 で読むので bf16。OCTO_KV=f16 は旧名として受け付ける。
fn kv_format(n_ctx: usize, host_kv: bool) -> u32 {
    match std::env::var("OCTO_KV").as_deref() {
        _ if host_kv => 0,
        Ok("fp8") => 1,
        Ok("bf16") | Ok("f16") => 0,
        Err(_) => (n_ctx > VRAM_CTX) as u32,
        Ok(v) => panic!("OCTO_KV は bf16 か fp8 ({v})"),
    }
}

fn cuda_opts(kvq: u32) -> CompileOptions {
    CompileOptions { arch: Some("sm_120"), options: vec![format!("-DKVQ={kvq}")], ..Default::default() }
}

/// GPU から直接読み書きできる、ページ固定の主記憶を確保する。(GPU 側のアドレス, 主記憶側のアドレス)。解放はしない
fn mapped(bytes: usize) -> (P, usize) {
    // SAFETY: 確保に失敗したら止まる。DEVICEMAP で確保した領域の GPU 側のアドレスを得る
    unsafe {
        let h = result::malloc_host(bytes, sys::CU_MEMHOSTALLOC_DEVICEMAP).unwrap_or_else(|e| panic!("主記憶を {bytes} バイト固定できない: {e}"));
        let mut d: sys::CUdeviceptr = 0;
        sys::cuMemHostGetDevicePointer_v2(&mut d, h, 0).result().unwrap();
        (d, h as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_stays_on_gpu_while_it_fits() {
        let bytes = 1024; // FP8
        let reserved = 100 * XSLOT;
        let need = kv_gpu_bytes(16384, bytes) + reserved + VRAM_MARGIN + KV_HEADROOM;
        assert!(!need_host_kv(16384, true, need, bytes, reserved));
        assert!(need_host_kv(16384, true, need - 1, bytes, reserved));
        // 短い文脈と、CPU expert のない形式 (SQ) は従来どおり常に GPU
        assert!(!need_host_kv(VRAM_CTX, true, 0, bytes, reserved));
        assert!(!need_host_kv(16384, false, 0, bytes, reserved));
        // bf16 は FP8 の2倍の KV を要する
        assert!(need_host_kv(16384, true, need, 2048, reserved));
    }

    #[test]
    fn ring_regions_covers_recent_window() {
        let row = 8usize;
        for (ring, win) in [(1536usize, 1024usize), (2560, 1024), (2048, 2048), (2048, 1025)] {
            for n in [0usize, 1, 40, 1024, 1025, 1200, 1536, 1800, 2048, 2560, 4000] {
                let mut src = vec![0u8; ring * row];
                for pos in 0..n {
                    let r = pos % ring;
                    src[r * row..(r + 1) * row].copy_from_slice(&(pos as u64).to_le_bytes());
                }
                let mut regs = Vec::new();
                ring_regions(0, ring, win, n, row, &mut regs);
                let total: usize = regs.iter().map(|r| r.1).sum();
                assert_eq!(total, n.min(win).min(ring) * row, "ring={ring} win={win} n={n}");
                assert!(regs.len() <= 2);
                if n.min(win).min(ring) == ring {
                    assert_eq!(regs.len(), 1);
                }
                // 保存したバイト列を別バッファへ復元し、直近 win 位置がすべて一致することを確かめる
                let mut saved = Vec::with_capacity(total);
                for &(off, len) in &regs {
                    saved.extend_from_slice(&src[off as usize..off as usize + len]);
                }
                let mut dst = vec![0xffu8; ring * row];
                let mut at = 0;
                for &(off, len) in &regs {
                    dst[off as usize..off as usize + len].copy_from_slice(&saved[at..at + len]);
                    at += len;
                }
                let keep = n.min(win).min(ring);
                for pos in n - keep..n {
                    let r = pos % ring;
                    let got = u64::from_le_bytes(dst[r * row..(r + 1) * row].try_into().unwrap());
                    assert_eq!(got, pos as u64, "ring={ring} win={win} n={n} pos={pos}");
                }
            }
        }
    }

    #[test]
    fn copy_segments_handles_small_and_large_batches() {
        // 小さい区間・2MB超の区間を混ぜて 6MB 以上コピーし、全バイト一致を確かめる
        let sizes = [12_288usize, 27_648, 2_097_152, 5_000_000, 333];
        let src: Vec<Vec<u8>> = sizes.iter().enumerate().map(|(k, &n)| (0..n).map(|i| ((i * 31 + k * 17) & 0xff) as u8).collect()).collect();
        let mut dst: Vec<Vec<u8>> = sizes.iter().map(|&n| vec![0u8; n]).collect();
        let segs: Vec<(usize, usize, usize)> = src.iter().zip(dst.iter_mut()).map(|(s, d)| (s.as_ptr() as usize, d.as_mut_ptr() as usize, s.len())).collect();
        let total: usize = sizes.iter().sum();
        unsafe { copy_segments(&segs, total) };
        assert_eq!(src, dst);
    }

    /// カーネルが NVRTC でコンパイルでき、KERNELS の名前がどれも gpu.cu にある (GPU がなくても確かめられる)
    #[test]
    fn kernels_compile() {
        for kvq in 0..2 {
            let ptx = compile_ptx_with_opts(include_str!("gpu.cu").replace("CTRL_SCALE", &std::env::var("CS").unwrap_or("1.0f".into())), cuda_opts(kvq))
                .unwrap_or_else(|e| panic!("{e}"));
            let src = ptx.to_src();
            for &k in KERNELS {
                assert!(src.contains(&format!(".entry {k}(")), "{k} がない");
            }
        }
    }

    /// GPU の無い CI 環境 (AVX-512 のみのランナー) ではスキップできるよう CUDA 初期化を保護する
    fn try_cuda() -> Option<Arc<CudaContext>> {
        std::panic::catch_unwind(|| CudaContext::new(0)).ok()?.ok()
    }

    #[test]
    fn planar_gpu_matches_cpu() {
        use crate::gguf::{decode_row, gpu_tables, repack_planar};
        let Some(ctx) = try_cuda() else {
            return;
        };
        ctx.bind_to_thread().unwrap();
        let stream = ctx.new_stream().unwrap();
        let ptx = compile_ptx_with_opts(include_str!("gpu.cu").replace("CTRL_SCALE", "1.0f"), cuda_opts(0)).unwrap();
        let module = ctx.load_module(ptx).unwrap();
        let mut up = Uploader::new(&stream);
        let tab = up.bytes(&gpu_tables());
        let mut seed = 0xdead_beef_1234_5678u64;
        let mut rand = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u8
        };
        let (exps, rows, cols) = (8usize, D, FF);
        let aq_host: Vec<i8> = (0..TOP_K * cols).map(|_| (rand() as i8).clamp(-100, 100)).collect();
        let as_host: Vec<f32> = (0..TOP_K * (cols / 32)).map(|i| 0.01 + (i % 7) as f32 * 0.003).collect();
        // e=1 に 5個 (cnt>4), e=5 に 2個, e=7 に 1個
        let ids_host = [1i32, 5, 1, 7, 1, 1, 5, 1];
        let wts_host = [0.25f32; TOP_K];
        let order_host = [0i32, 2, 4, 5, 7, 1, 6, 3];
        let off_host = {
            let mut v = vec![0i32; 2 * N_EXP + 2];
            v[1] = 0;
            v[2] = 5;
            v[3] = 5;
            v[4] = 5;
            v[5] = 5;
            v[6] = 7;
            v[7] = 7;
            for x in &mut v[8..=N_EXP] {
                *x = 8;
            }
            v[N_EXP + 1] = 3;
            v[N_EXP + 2] = 1;
            v[N_EXP + 3] = 5;
            v[N_EXP + 4] = 7;
            v
        };
        let aq_u8: Vec<u8> = aq_host.iter().map(|&v| v as u8).collect();
        let aq = up.bytes(&aq_u8);
        let as_ = up.bytes(as_bytes(&as_host));
        let ids = up.bytes(as_bytes(&ids_host));
        let wts = up.bytes(as_bytes(&wts_host));
        let order = up.bytes(as_bytes(&order_host));
        let off = up.bytes(as_bytes(&off_host));
        let y = up.zeros(rows * 4);
        let yd = up.zeros(TOP_K * rows * 4);
        let mut h = vec![0f32; TOP_K * cols];
        for a in 0..TOP_K {
            for k in 0..cols {
                h[a * cols + k] = aq_host[a * cols + k] as f32 * as_host[a * (cols / 32) + k / 32];
            }
        }
        for ty in [20u32] {
            let nb = cols / 32;
            let rb = nb * 18;
            let mut raw: Vec<u8> = (0..exps * rows * rb).map(|_| rand()).collect();
            for (bi, b) in raw.chunks_mut(18).enumerate() {
                let d: u16 = ((bi as u16 & 1) << 15) | (0x3400 + (bi as u16 % 13) * 0x100);
                b[..2].copy_from_slice(&d.to_le_bytes());
            }
            let planar = repack_planar(&raw, ty, rows, cols);
            let w2 = up.bytes(&planar);
            let mut want_t1 = vec![0f32; rows];
            let mut want_yd = vec![0f32; TOP_K * rows];
            let mut wr = vec![0f32; cols];
            for e in [1usize, 5, 7] {
                for r in 0..rows {
                    decode_row(ty, &raw[(e * rows + r) * rb..][..rb], &mut wr, "test");
                    for a in 0..TOP_K {
                        if ids_host[a] as usize == e {
                            let dot: f32 = wr.iter().zip(&h[a * cols..(a + 1) * cols]).map(|(a, b)| a * b).sum();
                            want_t1[r] += dot * wts_host[a];
                            want_yd[a * rows + r] = dot;
                        }
                    }
                }
            }
            let launch_k = |name: &str, gx: usize, gy: usize, smem: usize, args_raw: &mut [u64]| {
                let mut ptrs: Vec<*mut c_void> = args_raw.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
                let cfg = sys::CUlaunchConfig {
                    gridDimX: gx as u32,
                    gridDimY: gy as u32,
                    gridDimZ: 1,
                    blockDimX: 256,
                    blockDimY: 1,
                    blockDimZ: 1,
                    sharedMemBytes: smem as u32,
                    hStream: stream.cu_stream(),
                    attrs: std::ptr::null_mut(),
                    numAttrs: 0,
                };
                let f = module.load_function(name).unwrap();
                unsafe { sys::cuLaunchKernelEx(&cfg, f.cu_function(), ptrs.as_mut_ptr(), std::ptr::null_mut()).result() }.unwrap();
            };
            let chk = |label: &str, want: &[f32], got: &[f32]| {
                let (mut rmax, mut dmax) = (0usize, 0f32);
                for (r, (w, g)) in want.iter().zip(got).enumerate() {
                    let d = (w - g).abs();
                    if d > dmax {
                        (rmax, dmax) = (r, d);
                    }
                }
                eprintln!("{label}: max_abs={dmax} at {rmax} (want={}, got={})", want[rmax], got[rmax]);
                assert!(dmax < 0.1, "{label} failed: max_abs={dmax}");
            };
            let sm = TOP_K * (FF + FF / 32 * 4);
            launch_k("moe_down_gg_20", D / 16, 1, sm, &mut [w2, tab, (rb as i32).bits(), ids, wts, aq, as_, y]);
            let mut got_t1 = vec![0f32; rows];
            unsafe { result::memcpy_dtoh_async(&mut got_t1, y, stream.cu_stream()) }.unwrap();
            stream.synchronize().unwrap();
            chk(&format!("ty {ty} T=1"), &want_t1, &got_t1);

            launch_k("moe_down_gg_sorted_20", D / 32, 3, sm, &mut [w2, tab, (rb as i32).bits(), order, off, aq, as_, yd]);
            let mut got_yd = vec![0f32; TOP_K * rows];
            unsafe { result::memcpy_dtoh_async(&mut got_yd, yd, stream.cu_stream()) }.unwrap();
            stream.synchronize().unwrap();
            chk(&format!("ty {ty} sorted"), &want_yd, &got_yd);

            launch_k(
                "moe_gg_gemm_i8",
                D / 64,
                3,
                0,
                &mut [
                    w2,
                    tab,
                    (ty as i32).bits(),
                    (rb as i32).bits(),
                    (cols as i32).bits(),
                    (rows as i32).bits(),
                    order,
                    off,
                    aq,
                    as_,
                    1i32.bits(),
                    32i32.bits(),
                    yd,
                    0i32.bits(),
                ],
            );
            unsafe { result::memcpy_dtoh_async(&mut got_yd, yd, stream.cu_stream()) }.unwrap();
            stream.synchronize().unwrap();
            chk(&format!("ty {ty} gemm_i8"), &want_yd, &got_yd);
        }
    }

    #[test]
    fn multi_stream_kernels_match_single_stream() {
        let Some(ctx) = try_cuda() else {
            return;
        };
        ctx.bind_to_thread().unwrap();
        let stream = ctx.new_stream().unwrap();
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut rf = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 33) as i32) as f32 / (1u32 << 30) as f32) - 1.0
        };
        let n_streams = 3usize;
        let kv_rows = 32usize;
        let sids_host = [2i32, 0, 1];
        let pos_host = [1i32, 7, 15];
        for kvq in 0..2u32 {
            let ptx = compile_ptx_with_opts(include_str!("gpu.cu").replace("CTRL_SCALE", "1.0f"), cuda_opts(kvq)).unwrap();
            let module = ctx.load_module(ptx).unwrap();
            let mut up = Uploader::new(&stream);
            let launch_k = |name: &str, gx: usize, gy: usize, block: usize, args_raw: &mut [u64]| {
                let mut ptrs: Vec<*mut c_void> = args_raw.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
                let cfg = sys::CUlaunchConfig {
                    gridDimX: gx as u32,
                    gridDimY: gy as u32,
                    gridDimZ: 1,
                    blockDimX: block as u32,
                    blockDimY: 1,
                    blockDimZ: 1,
                    sharedMemBytes: 0,
                    hStream: stream.cu_stream(),
                    attrs: std::ptr::null_mut(),
                    numAttrs: 0,
                };
                let f = module.load_function(name).unwrap();
                unsafe { sys::cuLaunchKernelEx(&cfg, f.cu_function(), ptrs.as_mut_ptr(), std::ptr::null_mut()).result() }.unwrap();
            };

            // 1. conv_batch vs conv (T=1 per stream)
            let cur_h: Vec<f32> = (0..n_streams * D).map(|_| rf()).collect();
            let w_h: Vec<f32> = (0..D * 4).map(|_| rf() * 0.2).collect();
            let hist_init: Vec<f32> = (0..n_streams * D * 3).map(|_| rf()).collect();
            let res_init: Vec<f32> = (0..n_streams * D).map(|_| rf()).collect();
            let cur_d = up.bytes(as_bytes(&cur_h));
            let w_d = up.bytes(as_bytes(&w_h));
            let hist_a = up.bytes(as_bytes(&hist_init));
            let hist_b = up.bytes(as_bytes(&hist_init));
            let res_a = up.bytes(as_bytes(&res_init));
            let res_b = up.bytes(as_bytes(&res_init));
            let out_a = up.zeros(n_streams * D * 4);
            let out_b = up.zeros(n_streams * D * 4);
            let sids_d = up.bytes(as_bytes(&sids_host));
            launch_k("conv_batch", D.div_ceil(64), n_streams, 64, &mut [cur_d, w_d, hist_a, out_a, (D as i32).bits(), sids_d, res_a]);
            for (i, &si) in sids_host.iter().enumerate() {
                let si = si as usize;
                launch_k(
                    "conv",
                    D.div_ceil(64),
                    1,
                    64,
                    &mut [
                        cur_d + f4(i * D),
                        (D as i32).bits(),
                        w_d,
                        (-1i32).bits(),
                        hist_b + f4(si * D * 3),
                        out_b + f4(i * D),
                        (D as i32).bits(),
                        (D as i32).bits(),
                        (D as i32).bits(),
                        1i32.bits(),
                        0u64,
                        res_b + f4(i * D),
                    ],
                );
            }
            let mut got_o = vec![0f32; n_streams * D];
            let mut ref_o = vec![0f32; n_streams * D];
            let mut got_r = vec![0f32; n_streams * D];
            let mut ref_r = vec![0f32; n_streams * D];
            let mut got_h = vec![0f32; n_streams * D * 3];
            let mut ref_h = vec![0f32; n_streams * D * 3];
            unsafe {
                result::memcpy_dtoh_async(&mut got_o, out_a, stream.cu_stream()).unwrap();
                result::memcpy_dtoh_async(&mut ref_o, out_b, stream.cu_stream()).unwrap();
                result::memcpy_dtoh_async(&mut got_r, res_a, stream.cu_stream()).unwrap();
                result::memcpy_dtoh_async(&mut ref_r, res_b, stream.cu_stream()).unwrap();
                result::memcpy_dtoh_async(&mut got_h, hist_a, stream.cu_stream()).unwrap();
                result::memcpy_dtoh_async(&mut ref_h, hist_b, stream.cu_stream()).unwrap();
            }
            stream.synchronize().unwrap();
            assert_eq!(got_o, ref_o, "conv_batch out mismatch (kvq={kvq})");
            assert_eq!(got_r, ref_r, "conv_batch res mismatch (kvq={kvq})");
            assert_eq!(got_h, ref_h, "conv_batch hist mismatch (kvq={kvq})");

            // 2. qkv_conv_post_batch + attn_part_batch vs qkv_conv_post + attn_part (global & SWA)
            for ring in [0i32, kv_rows as i32] {
                let kv_b = if kvq == 1 && ring == 0 { 1024 } else { 2048 };
                let dyn_ = if ring == 0 { 1024i32 } else { -1i32 };
                let nk = if ring == 0 { 1056usize } else { 1024usize };
                let qx_init: Vec<f32> = (0..n_streams * QX).map(|_| rf()).collect();
                let kx_h: Vec<f32> = (0..n_streams * nk).map(|_| rf()).collect();
                let vx_h: Vec<f32> = (0..n_streams * nk).map(|_| rf()).collect();
                let kw_h: Vec<f32> = (0..1024 * 4).map(|_| rf() * 0.2).collect();
                let vw_h: Vec<f32> = (0..1024 * 4).map(|_| rf() * 0.2).collect();
                let qc_h: Vec<f32> = (0..3072).map(|_| rf().abs() + 0.1).collect();
                let rc_h: Vec<f32> = (0..384).map(|_| rf().abs() + 0.1).collect();
                let rel_h: Vec<f32> = (0..EXTENT * 16).map(|_| rf() * 0.1).collect();
                let hk_init: Vec<f32> = (0..n_streams * 1024 * 3).map(|_| rf()).collect();
                let hv_init: Vec<f32> = (0..n_streams * 1024 * 3).map(|_| rf()).collect();
                let kv_init: Vec<u8> = (0..n_streams * kv_rows * kv_b).map(|i| ((i * 37 + 13) & 0x3f) as u8).collect();

                let qx_a = up.bytes(as_bytes(&qx_init));
                let qx_b = up.bytes(as_bytes(&qx_init));
                let kx_d = up.bytes(as_bytes(&kx_h));
                let vx_d = up.bytes(as_bytes(&vx_h));
                let kw_d = up.bytes(as_bytes(&kw_h));
                let vw_d = up.bytes(as_bytes(&vw_h));
                let qc_d = up.bytes(as_bytes(&qc_h));
                let rc_d = up.bytes(as_bytes(&rc_h));
                let rel_d = up.bytes(as_bytes(&rel_h));
                let hk_a = up.bytes(as_bytes(&hk_init));
                let hk_b = up.bytes(as_bytes(&hk_init));
                let hv_a = up.bytes(as_bytes(&hv_init));
                let hv_b = up.bytes(as_bytes(&hv_init));
                let seq_d = up.zeros(1024 * (SPEC_T + 3) * 4);
                let kc_a = up.bytes(&kv_init);
                let kc_b = up.bytes(&kv_init);
                let vc_a = up.bytes(&kv_init);
                let vc_b = up.bytes(&kv_init);
                let pos_d = up.bytes(as_bytes(&pos_host));
                let part_d = up.zeros(SPEC_T * 24 * NSPLIT * 130 * 4);
                let done_d = up.zeros((SPEC_T * 24 + 1) * 4);
                let ob_a = up.zeros(n_streams * 3072 * 4);
                let ob_b = up.zeros(n_streams * 3072 * 4);

                launch_k(
                    "qkv_conv_post_batch",
                    64,
                    n_streams,
                    128,
                    &mut [qx_a, kx_d, vx_d, kw_d, vw_d, dyn_.bits(), hk_a, hv_a, qc_d, rc_d, pos_d, sids_d, (kv_rows as i32).bits(), ring.bits(), kc_a, vc_a],
                );
                launch_k(
                    "attn_part_batch",
                    8,
                    NSPLIT * n_streams,
                    128,
                    &mut [qx_a, kc_a, vc_a, rel_d, part_d, pos_d, sids_d, (kv_rows as i32).bits(), ring.bits(), ob_a, done_d],
                );
                for (i, &si) in sids_host.iter().enumerate() {
                    let si = si as usize;
                    let kcs = kc_b + (si * kv_rows * kv_b) as u64;
                    let vcs = vc_b + (si * kv_rows * kv_b) as u64;
                    launch_k(
                        "qkv_conv_post",
                        64,
                        1,
                        128,
                        &mut [
                            qx_b + f4(i * QX),
                            kx_d + f4(i * nk),
                            vx_d + f4(i * nk),
                            kw_d,
                            vw_d,
                            dyn_.bits(),
                            hk_b + f4(si * 1024 * 3),
                            hv_b + f4(si * 1024 * 3),
                            seq_d,
                            seq_d,
                            qc_d,
                            rc_d,
                            pos_d + f4(i),
                            ring.bits(),
                            kcs,
                            vcs,
                            0i32.bits(),
                        ],
                    );
                    launch_k(
                        "attn_part",
                        8,
                        NSPLIT,
                        128,
                        &mut [qx_b + f4(i * QX), kcs, vcs, rel_d, part_d, pos_d + f4(i), ring.bits(), ob_b + f4(i * 3072), done_d],
                    );
                }
                let mut got_ob = vec![0f32; n_streams * 3072];
                let mut ref_ob = vec![0f32; n_streams * 3072];
                unsafe {
                    result::memcpy_dtoh_async(&mut got_ob, ob_a, stream.cu_stream()).unwrap();
                    result::memcpy_dtoh_async(&mut ref_ob, ob_b, stream.cu_stream()).unwrap();
                }
                stream.synchronize().unwrap();
                assert_eq!(got_ob, ref_ob, "attn_part_batch mismatch (kvq={kvq}, ring={ring})");
            }
        }
    }

    #[test]
    fn qsa_indexer_gpu_matches_cpu() {
        use crate::qsa::{BLK_SZ, D_IDX, H_IDX, MAGIC, QsaConfig, QsaCpuLayerState, QsaIndexer, VERSION, f16_to_f32, f32_to_f16};
        let Some(ctx) = try_cuda() else {
            return;
        };
        ctx.bind_to_thread().unwrap();
        let stream = ctx.new_stream().unwrap();
        let ptx = compile_ptx_with_opts(include_str!("gpu.cu").replace("CTRL_SCALE", "1.0f"), cuda_opts(0)).unwrap();
        let module = ctx.load_module(ptx).unwrap();
        let mut up = Uploader::new(&stream);
        let launch_k = |name: &str, gx: usize, gy: usize, block: usize, args_raw: &mut [u64]| {
            let mut ptrs: Vec<*mut c_void> = args_raw.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
            let cfg = sys::CUlaunchConfig {
                gridDimX: gx as u32,
                gridDimY: gy as u32,
                gridDimZ: 1,
                blockDimX: block as u32,
                blockDimY: 1,
                blockDimZ: 1,
                sharedMemBytes: 0,
                hStream: stream.cu_stream(),
                attrs: std::ptr::null_mut(),
                numAttrs: 0,
            };
            let f = module.load_function(name).unwrap();
            unsafe { sys::cuLaunchKernelEx(&cfg, f.cu_function(), ptrs.as_mut_ptr(), std::ptr::null_mut()).result() }.unwrap();
        };

        let mut seed = 0xfeed_face_cafe_0001u64;
        let mut rf = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 33) as i32) as f32 / (1u32 << 30) as f32) - 1.0
        };
        let mut raw = Vec::new();
        for v in [MAGIC, VERSION, 1u32, D as u32, H_IDX as u32, D_IDX as u32, BLK_SZ as u32, 0.0f32.to_bits()] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        raw.extend_from_slice(&5i32.to_le_bytes());
        for _ in 0..(H_IDX * D_IDX * D) {
            raw.extend_from_slice(&f32_to_f16(rf() * 0.2).to_le_bytes());
        }
        for _ in 0..(D_IDX * D) {
            raw.extend_from_slice(&f32_to_f16(rf() * 0.2).to_le_bytes());
        }
        for _ in 0..D_IDX {
            raw.extend_from_slice(&(1.0 + 0.1 * rf()).to_le_bytes());
        }
        for _ in 0..D_IDX {
            raw.extend_from_slice(&(1.0 + 0.1 * rf()).to_le_bytes());
        }
        for h in 0..H_IDX {
            raw.extend_from_slice(&(0.6 + 0.2 * h as f32).to_le_bytes());
        }
        let cfg = QsaConfig { budget_tokens: 80, local_tokens: 16, sink_tokens: 8 }; // K=20, local=4, sink=2
        let qsa = QsaIndexer::from_bytes(&raw, cfg).unwrap();
        let l0 = &qsa.layers[0];
        let k_blk = cfg.k_blocks(BLK_SZ);
        let sink_blk = cfg.sink_blocks(BLK_SZ);
        let local_blk = cfg.local_blocks(BLK_SZ);
        let n_tok = 122usize; // 30 blocks + 2 tail tokens
        let max_blocks = 40usize;
        let xks: Vec<f32> = (0..n_tok * D).map(|_| rf() * 0.5).collect();
        let xq_last: Vec<f32> = (0..D).map(|_| rf() * 0.5).collect();

        // CPU 参照
        let mut cpu_st = QsaCpuLayerState::default();
        for pos in 0..n_tok {
            qsa.update_k_cpu(0, &mut cpu_st, pos, &xks[pos * D..(pos + 1) * D]);
        }
        let cpu_scores = qsa.score_blocks_cpu(0, &cpu_st.k_comp, n_tok - 1, &xq_last);

        // GPU: 最初の 5 トークンを T=1 ずつ、次の 111 トークン (p0=5..116) を prefill 経路 (非整列!)、
        // 残りの 6 トークン (p0=116..122) の前にダミー 5 トークンを verify -> keep=2 で rewind してから最後 4 トークンを進める
        let wq_d = up.bytes(as_bytes(&l0.wq));
        let wk_d = up.bytes(as_bytes(&l0.wk));
        let qn_d = up.bytes(as_bytes(&l0.q_norm_w));
        let kn_d = up.bytes(as_bytes(&l0.k_norm_w));
        let wh_d = up.bytes(as_bytes(&l0.w_head));
        let k_comp_d = up.zeros(max_blocks * 128 * 2);
        let k_tail_d = up.zeros(4 * D * 4);
        let k_seq_d = up.zeros((3 + SPEC_T) * D * 4);
        let tab_d = up.bytes(as_bytes(&[k_seq_d, k_tail_d]));
        let xks_d = up.bytes(as_bytes(&xks));
        let xq_d = up.bytes(as_bytes(&xq_last));
        let pos_d = up.zeros(4);
        let kmean_d = up.zeros(40 * D * 4);
        let kraw_d = up.zeros(40 * 128 * 4);
        let qraw_d = up.zeros(512 * 4);
        let qidx_d = up.zeros(512 * 4);
        let scores_d = up.zeros(max_blocks * 4);
        let sel_d = up.zeros(k_blk * 4);

        // 1) T=1 で pos=0..5
        for pos in 0..5usize {
            let p = pos as i32;
            unsafe { result::memcpy_htod_async(pos_d, as_bytes(&[p]), stream.cu_stream()) }.unwrap();
            launch_k("qsa_k_update_small", 1, 1, 128, &mut [xks_d + f4(pos * D), k_tail_d, k_seq_d, wk_d, kn_d, k_comp_d, pos_d, 1i32.bits(), 0.0f32.bits()]);
        }
        // 2) Prefill 経路で p0=5, t=111 (5..116, head=1, n_tb=27, tail=0 -> 116)
        // さらに 116 -> 117 を 1 トークン追加して head=1 にする
        {
            let p0 = 5usize;
            let t = 112usize; // 5..117 -> head=1, take=3 (blk 1), rem=109 -> n_tb=27 (blk 2..29), tail=1 (pos 116)
            let head = p0 & 3;
            let take = 4 - head;
            unsafe { result::memcpy_dtod_async(k_tail_d + f4(head * D), xks_d + f4(p0 * D), take * D * 4, stream.cu_stream()) }.unwrap();
            launch_k("qsa_mean4", 1, 1, 256, &mut [k_tail_d, kmean_d, 1i32.bits()]);
            launch_k("gemm_f16", 128 / 64, 1, 128, &mut [wk_d, kmean_d, kraw_d, 128i32.bits(), (D as i32).bits(), 1i32.bits()]);
            launch_k("qsa_k_norm_rope", 1, 1, 128, &mut [kraw_d, kn_d, k_comp_d, ((p0 >> 2) as i32).bits(), 1i32.bits(), 0.0f32.bits()]);
            let idx = take;
            let n_tb = (t - idx) >> 2;
            let b0 = (p0 + idx) >> 2;
            launch_k("qsa_mean4", n_tb, 1, 256, &mut [xks_d + f4((p0 + idx) * D), kmean_d, (n_tb as i32).bits()]);
            launch_k("gemm_f16", 128 / 64, n_tb.div_ceil(32), 128, &mut [wk_d, kmean_d, kraw_d, 128i32.bits(), (D as i32).bits(), (n_tb as i32).bits()]);
            launch_k("qsa_k_norm_rope", n_tb, 1, 128, &mut [kraw_d, kn_d, k_comp_d, (b0 as i32).bits(), (n_tb as i32).bits(), 0.0f32.bits()]);
            let tail_rem = t - (idx + n_tb * 4);
            assert_eq!(tail_rem, 1);
            unsafe { result::memcpy_dtod_async(k_tail_d, xks_d + f4((p0 + idx + n_tb * 4) * D), tail_rem * D * 4, stream.cu_stream()) }.unwrap();
        }
        // 3) pos=117 から 5 トークン verify (先頭 2 トークンは本物、後ろ 3 トークンはゴミ) -> keep=2 に rewind!
        let mut fake5 = xks[117 * D..119 * D].to_vec();
        fake5.extend((0..3 * D).map(|_| 99.0f32));
        let fake5_d = up.bytes(as_bytes(&fake5));
        unsafe { result::memcpy_htod_async(pos_d, as_bytes(&[117i32]), stream.cu_stream()) }.unwrap();
        launch_k("qsa_k_proj_small", 32, 1, 128, &mut [fake5_d, k_tail_d, wk_d, kraw_d, pos_d, 5i32.bits()]);
        launch_k("qsa_k_commit_small", 3, 1, 128, &mut [fake5_d, k_tail_d, k_seq_d, kraw_d, kn_d, k_comp_d, pos_d, 5i32.bits(), 0.0f32.bits()]);
        launch_k("qsa_rewind", D.div_ceil(256), 1, 256, &mut [tab_d, (117i32 & 3).bits(), 2i32.bits()]);
        // 4) rewind 後 (pos=119, head=3) から残り 3 トークン (119, 120, 121) を進める
        unsafe { result::memcpy_htod_async(pos_d, as_bytes(&[119i32]), stream.cu_stream()) }.unwrap();
        launch_k("qsa_k_proj_small", 32, 1, 128, &mut [xks_d + f4(119 * D), k_tail_d, wk_d, kraw_d, pos_d, 3i32.bits()]);
        launch_k("qsa_k_commit_small", 3, 1, 128, &mut [xks_d + f4(119 * D), k_tail_d, k_seq_d, kraw_d, kn_d, k_comp_d, pos_d, 3i32.bits(), 0.0f32.bits()]);

        // Q 射影・スコア・Top-K (pos = 121)
        unsafe { result::memcpy_htod_async(pos_d, as_bytes(&[121i32]), stream.cu_stream()) }.unwrap();
        launch_k("qsa_q_raw_small", 32, 1, 128, &mut [xq_d, wq_d, qraw_d, pos_d, 1i32.bits(), (k_blk as i32).bits(), 0i32.bits()]);
        launch_k("qsa_q_norm_small", 4, 1, 128, &mut [qraw_d, qn_d, qidx_d, pos_d, 1i32.bits(), (k_blk as i32).bits(), 0i32.bits(), 0.0f32.bits()]);
        launch_k(
            "qsa_score_groups",
            max_blocks.div_ceil(4),
            1,
            128,
            &mut [
                qidx_d,
                k_comp_d,
                wh_d,
                scores_d,
                pos_d,
                1i32.bits(),
                0i32.bits(),
                (max_blocks as i32).bits(),
                (k_blk as i32).bits(),
                (sink_blk as i32).bits(),
                (local_blk as i32).bits(),
            ],
        );
        launch_k("qsa_select_topk", 1, 1, 256, &mut [scores_d, sel_d, pos_d, 1i32.bits(), 0i32.bits(), (max_blocks as i32).bits(), (k_blk as i32).bits()]);

        let mut gpu_kcomp = vec![0u16; 30 * 128];
        let mut gpu_scores = vec![0f32; 30];
        let mut gpu_sel = vec![0i32; k_blk];
        unsafe {
            result::memcpy_dtoh_async(&mut gpu_kcomp, k_comp_d, stream.cu_stream()).unwrap();
            result::memcpy_dtoh_async(&mut gpu_scores, scores_d, stream.cu_stream()).unwrap();
            result::memcpy_dtoh_async(&mut gpu_sel, sel_d, stream.cu_stream()).unwrap();
        }
        stream.synchronize().unwrap();

        for b in 0..30 {
            for d in 0..128 {
                let want = f16_to_f32(cpu_st.k_comp[b][d]);
                let got = f16_to_f32(gpu_kcomp[b * 128 + d]);
                assert!((got - want).abs() < 5e-3, "k_comp mismatch b={b} d={d}: got={got} want={want}");
            }
            let sw = cpu_scores[b];
            let sg = gpu_scores[b];
            if sw > 1e20 {
                assert!(sg > 1e20, "sink/local score mismatch b={b}: {sg}");
            } else {
                assert!((sg - sw).abs() < 2e-3 * sw.abs().max(1.0), "score mismatch b={b}: got={sg} want={sw}");
            }
        }
        let mut uniq = gpu_sel.clone();
        uniq.sort();
        uniq.dedup();
        assert_eq!(uniq.len(), k_blk, "Top-K に重複がある: {gpu_sel:?}");
        for must in [0, 1, 26, 27, 28, 29] {
            assert!(gpu_sel.contains(&must), "sink/local {must} が選ばれていない: {gpu_sel:?}");
        }

        // 複数ストリームバッチ経路 (qsa_k_proj_batch + qsa_k_commit_batch): 2 ストリーム (sid=1, sid=0) をインターリーブして 4 トークン進め、CPU の block 0, 1 と一致することを確かめる
        let b_tail_d = up.zeros(2 * 4 * D * 4);
        let b_comp_d = up.zeros(2 * max_blocks * 128 * 2);
        let b_pos_d = up.zeros(2 * 4);
        let b_sids_d = up.bytes(as_bytes(&[1i32, 0i32]));
        let b_xk_d = up.zeros(2 * D * 4);
        for step in 0..4usize {
            // sid=1 には pos 4..8 (block 1)、sid=0 には pos 0..4 (block 0) を入れる
            let pos_pair = [(4 + step) as i32, step as i32];
            let mut xk_pair = Vec::with_capacity(2 * D);
            xk_pair.extend_from_slice(&xks[(4 + step) * D..(5 + step) * D]);
            xk_pair.extend_from_slice(&xks[step * D..(step + 1) * D]);
            unsafe {
                result::memcpy_htod_async(b_pos_d, as_bytes(&pos_pair), stream.cu_stream()).unwrap();
                result::memcpy_htod_async(b_xk_d, as_bytes(&xk_pair), stream.cu_stream()).unwrap();
            }
            launch_k("qsa_k_proj_batch", 32, 2, 128, &mut [b_xk_d, b_tail_d, wk_d, kraw_d, b_pos_d, b_sids_d]);
            launch_k(
                "qsa_k_commit_batch",
                2,
                2,
                128,
                &mut [b_xk_d, b_tail_d, kraw_d, kn_d, b_comp_d, b_pos_d, b_sids_d, (max_blocks as i32).bits(), 0.0f32.bits()],
            );
        }
        let mut b_comp_host = vec![0u16; 2 * max_blocks * 128];
        unsafe { result::memcpy_dtoh_async(&mut b_comp_host, b_comp_d, stream.cu_stream()) }.unwrap();
        stream.synchronize().unwrap();
        for d in 0..128 {
            let got_s0_b0 = f16_to_f32(b_comp_host[d]);
            let got_s1_b1 = f16_to_f32(b_comp_host[(max_blocks + 1) * 128 + d]);
            assert!((got_s0_b0 - f16_to_f32(cpu_st.k_comp[0][d])).abs() < 5e-3, "batch s0 b0 d={d}");
            assert!((got_s1_b1 - f16_to_f32(cpu_st.k_comp[1][d])).abs() < 5e-3, "batch s1 b1 d={d}");
        }
    }

    #[test]
    fn qsa_sparse_attention_kernels_match_cpu() {
        let Some(ctx) = try_cuda() else {
            return;
        };
        ctx.bind_to_thread().unwrap();
        let stream = ctx.new_stream().unwrap();
        let mut seed = 0x5153_4157_9876_5432u64;
        let mut rf = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 33) as i32) as f32 / (1u32 << 30) as f32) - 1.0
        };
        let to_bf = |x: f32| -> u16 {
            let u = x.to_bits();
            (u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1) >> 16) as u16
        };
        let bf_f = |h: u16| f32::from_bits((h as u32) << 16);

        // 280 トークン (= 70 ブロック)、選択予算 K=16 ブロック (= 64 トークン) + 末尾トークン
        let n_ctx = 300usize;
        let k_blk = 16usize;
        let t_pp = 20usize; // 2 グループ (16 + 4)
        let pos0_pp = 263usize; // p_last = 282 (70 ブロック + 末尾 3 トークン)
        let sel_g0: Vec<i32> = vec![0, 1, 5, 9, 14, 21, 28, 33, 40, 47, 52, 58, 66, 67, 68, 69];
        let sel_g1: Vec<i32> = vec![0, 1, 3, 11, 17, 24, 31, 38, 44, 51, 57, 62, 66, 67, 68, 69];

        let qx_h: Vec<f32> = (0..t_pp * QX).map(|_| rf() * 0.4).collect();
        let rel_h: Vec<f32> = (0..EXTENT * 16).map(|_| rf() * 0.1).collect();
        let k_bf: Vec<u16> = (0..n_ctx * 1024).map(|_| to_bf(rf() * 0.5)).collect();
        let v_bf: Vec<u16> = (0..n_ctx * 1024).map(|_| to_bf(rf() * 0.5)).collect();

        // CPU 参照 (bf16 KV)
        let cpu_attn = |row_t: usize, pos_q: usize, sel: &[i32], n_end: usize| -> Vec<f32> {
            let n_full = n_end >> 2;
            let mut positions: Vec<usize> = sel.iter().flat_map(|&b| (0..4).map(move |s| b as usize * 4 + s)).collect();
            positions.extend(n_full * 4..n_end);
            let q0 = &qx_h[row_t * QX..(row_t + 1) * QX];
            let mut out = vec![0f32; 3072];
            for h in 0..24 {
                let kvh = h / 3;
                let qh = &q0[h * 128..(h + 1) * 128];
                let rh = &q0[3072 + h * 16..3072 + (h + 1) * 16];
                let sink = q0[6528 + h] as f64;
                let mut scores = Vec::new();
                let mut valid_j = Vec::new();
                for &j in &positions {
                    if j > pos_q {
                        continue;
                    }
                    let d = pos_q - j;
                    let mut dot = 0.0f64;
                    for e in 0..128 {
                        dot += qh[e] as f64 * bf_f(k_bf[j * 1024 + kvh * 128 + e]) as f64;
                    }
                    let mut rb = 0.0f64;
                    if d < EXTENT {
                        for i in 0..16 {
                            rb += rh[i] as f64 * rel_h[d * 16 + i] as f64;
                        }
                    }
                    scores.push(dot / (128.0f64).sqrt() + rb);
                    valid_j.push(j);
                }
                let m = scores.iter().copied().fold(sink, f64::max);
                let mut z = (sink - m).exp();
                let mut acc = [0.0f64; 128];
                for (&j, &sc) in valid_j.iter().zip(&scores) {
                    let p = (sc - m).exp();
                    z += p;
                    for e in 0..128 {
                        acc[e] += p * bf_f(v_bf[j * 1024 + kvh * 128 + e]) as f64;
                    }
                }
                for e in 0..128 {
                    let gate = 1.0 / (1.0 + (-q0[3456 + h * 128 + e] as f64).exp());
                    out[h * 128 + e] = (acc[e] / z * gate) as f32;
                }
            }
            out
        };

        let ptx = compile_ptx_with_opts(include_str!("gpu.cu").replace("CTRL_SCALE", "1.0f"), cuda_opts(0)).unwrap();
        let module = ctx.load_module(ptx).unwrap();
        let mut up = Uploader::new(&stream);
        let launch_k = |name: &str, gx: usize, gy: usize, block: usize, args_raw: &mut [u64]| {
            let mut ptrs: Vec<*mut c_void> = args_raw.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
            let cfg = sys::CUlaunchConfig {
                gridDimX: gx as u32,
                gridDimY: gy as u32,
                gridDimZ: 1,
                blockDimX: block as u32,
                blockDimY: 1,
                blockDimZ: 1,
                sharedMemBytes: 0,
                hStream: stream.cu_stream(),
                attrs: std::ptr::null_mut(),
                numAttrs: 0,
            };
            let f = module.load_function(name).unwrap();
            unsafe { sys::cuLaunchKernelEx(&cfg, f.cu_function(), ptrs.as_mut_ptr(), std::ptr::null_mut()).result() }.unwrap();
        };

        let qx_d = up.bytes(as_bytes(&qx_h));
        let kc_d = up.bytes(as_bytes(&k_bf));
        let vc_d = up.bytes(as_bytes(&v_bf));
        let rel_d = up.bytes(as_bytes(&rel_h));
        let relb_d = up.zeros(t_pp * 24 * EXTENT * 4);
        let part_d = up.zeros(SPEC_T * 24 * NSPLIT * 130 * 4);
        let done_d = up.zeros((SPEC_T * 24 + 1) * 4);
        let pos_d = up.bytes(as_bytes(&[pos0_pp as i32]));
        let mut sel_both = sel_g0.clone();
        sel_both.extend_from_slice(&sel_g1);
        let sel_d = up.bytes(as_bytes(&sel_both));

        // 1) attn_part_qsa (T=1, pos = 263 -> n_end = 264 -> 66 blocks, K=16)
        let sel_t1: Vec<i32> = (0..16).map(|i| i * 4).collect();
        let sel_t1_d = up.bytes(as_bytes(&sel_t1));
        let o_t1_d = up.zeros(3072 * 4);
        launch_k(
            "attn_part_qsa",
            8,
            NSPLIT,
            128,
            &mut [qx_d, kc_d, vc_d, rel_d, part_d, pos_d, 0i32.bits(), o_t1_d, done_d, sel_t1_d, (k_blk as i32).bits(), 1i32.bits()],
        );
        let mut got_t1 = vec![0f32; 3072];
        unsafe { result::memcpy_dtoh_async(&mut got_t1, o_t1_d, stream.cu_stream()) }.unwrap();
        stream.synchronize().unwrap();
        let want_t1 = cpu_attn(0, pos0_pp, &sel_t1, pos0_pp + 1);
        for i in 0..3072 {
            assert!((got_t1[i] - want_t1[i]).abs() < 2e-4, "attn_part_qsa mismatch i={i}: {} != {}", got_t1[i], want_t1[i]);
        }

        // 2) attn_tc_qsa (T=4, pos0 = 263 -> jend = 267 -> 66 blocks + 3 tail)
        let o_tc_d = up.zeros(4 * 3072 * 4);
        launch_k(
            "attn_tc_qsa",
            8,
            NSPLIT,
            128,
            &mut [qx_d, kc_d, vc_d, rel_d, part_d, pos_d, 0i32.bits(), o_tc_d, done_d, 4i32.bits(), sel_t1_d, (k_blk as i32).bits()],
        );
        let mut got_tc = vec![0f32; 4 * 3072];
        unsafe { result::memcpy_dtoh_async(&mut got_tc, o_tc_d, stream.cu_stream()) }.unwrap();
        stream.synchronize().unwrap();
        for tt in 0..4 {
            let want = cpu_attn(tt, pos0_pp + tt, &sel_t1, pos0_pp + 4);
            for i in 0..3072 {
                assert!((got_tc[tt * 3072 + i] - want[i]).abs() < 2e-3, "attn_tc_qsa mismatch tt={tt} i={i}: {} != {}", got_tc[tt * 3072 + i], want[i]);
            }
        }

        // 3) attn_fa_qsa (VRAM モード: t_pp=20, 2 グループ)
        let o_fa_d = up.zeros(t_pp * 3072 * 4);
        launch_k("rel_table", EXTENT / 128, (t_pp * 24).div_ceil(32), 256, &mut [qx_d, rel_d, relb_d, (t_pp as i32).bits()]);
        launch_k(
            "attn_fa_qsa",
            8,
            t_pp.div_ceil(16),
            96,
            &mut [qx_d, kc_d, vc_d, relb_d, o_fa_d, pos_d, sel_d, 0u64, (k_blk as i32).bits(), (k_blk as i32).bits(), 0i32.bits(), (t_pp as i32).bits()],
        );
        let mut got_fa = vec![0f32; t_pp * 3072];
        unsafe { result::memcpy_dtoh_async(&mut got_fa, o_fa_d, stream.cu_stream()) }.unwrap();
        stream.synchronize().unwrap();
        for tt in 0..t_pp {
            let (sel_g, n_end) = if tt < 16 { (&sel_g0, pos0_pp + 16) } else { (&sel_g1, pos0_pp + t_pp) };
            let want = cpu_attn(tt, pos0_pp + tt, sel_g, n_end);
            for i in 0..3072 {
                assert!((got_fa[tt * 3072 + i] - want[i]).abs() < 2e-3, "attn_fa_qsa (VRAM) mismatch tt={tt} i={i}: {} != {}", got_fa[tt * 3072 + i], want[i]);
            }
        }

        // 4) attn_fa_qsa (compact host-KV モード: sel_local + blk_pos)
        let sel_stride = k_blk + 1;
        let mut map = HashMap::new();
        let mut u_blks: Vec<i32> = Vec::new();
        let mut sel_local: Vec<i32> = Vec::new();
        for (g, (sel_g, n_end)) in [(&sel_g0, pos0_pp + 16), (&sel_g1, pos0_pp + t_pp)].into_iter().enumerate() {
            let n_full = (n_end >> 2) as i32;
            let has_tail = (n_end & 3) != 0;
            for &blk in sel_g {
                let u = *map.entry(blk).or_insert_with(|| {
                    let idx = u_blks.len() as i32;
                    u_blks.push(blk);
                    idx
                });
                sel_local.push(u);
            }
            if has_tail {
                let u = *map.entry(n_full).or_insert_with(|| {
                    let idx = u_blks.len() as i32;
                    u_blks.push(n_full);
                    idx
                });
                sel_local.push(u);
            }
            sel_local.resize((g + 1) * sel_stride, -1);
        }
        let mut k_comp_bf = vec![0u16; u_blks.len() * 4 * 1024];
        let mut v_comp_bf = vec![0u16; u_blks.len() * 4 * 1024];
        for (u, &blk) in u_blks.iter().enumerate() {
            for sub in 0..4 {
                let pos = blk as usize * 4 + sub;
                if pos < pos0_pp + t_pp {
                    k_comp_bf[(u * 4 + sub) * 1024..(u * 4 + sub + 1) * 1024].copy_from_slice(&k_bf[pos * 1024..(pos + 1) * 1024]);
                    v_comp_bf[(u * 4 + sub) * 1024..(u * 4 + sub + 1) * 1024].copy_from_slice(&v_bf[pos * 1024..(pos + 1) * 1024]);
                }
            }
        }
        let kc_c = up.bytes(as_bytes(&k_comp_bf));
        let vc_c = up.bytes(as_bytes(&v_comp_bf));
        let sel_l_d = up.bytes(as_bytes(&sel_local));
        let blk_pos_d = up.bytes(as_bytes(&u_blks));
        let o_fac_d = up.zeros(t_pp * 3072 * 4);
        launch_k(
            "attn_fa_qsa",
            8,
            t_pp.div_ceil(16),
            96,
            &mut [
                qx_d,
                kc_c,
                vc_c,
                relb_d,
                o_fac_d,
                pos_d,
                sel_l_d,
                blk_pos_d,
                (k_blk as i32).bits(),
                (sel_stride as i32).bits(),
                0i32.bits(),
                (t_pp as i32).bits(),
            ],
        );
        let mut got_fac = vec![0f32; t_pp * 3072];
        unsafe { result::memcpy_dtoh_async(&mut got_fac, o_fac_d, stream.cu_stream()) }.unwrap();
        stream.synchronize().unwrap();
        for i in 0..t_pp * 3072 {
            assert!((got_fac[i] - got_fa[i]).abs() < 1e-5, "attn_fa_qsa compact vs VRAM mismatch i={i}: {} != {}", got_fac[i], got_fa[i]);
        }

        // 5) attn_part_batch_qsa (複数ストリーム: ストリーム 1 は予算超え疎注意、ストリーム 0 は予算以下密注意)
        let n_st = 2usize;
        let kv_rows = n_ctx;
        let sids_h = [1i32, 0];
        let pos_b_h = [pos0_pp as i32, 40i32]; // stream 1: 66 blocks > 16 (sparse), stream 0: 10 blocks <= 16 (dense)
        let mut kc2 = vec![0u16; n_st * kv_rows * 1024];
        let mut vc2 = vec![0u16; n_st * kv_rows * 1024];
        kc2[..kv_rows * 1024].copy_from_slice(&k_bf);
        vc2[..kv_rows * 1024].copy_from_slice(&v_bf);
        kc2[kv_rows * 1024..].copy_from_slice(&k_bf);
        vc2[kv_rows * 1024..].copy_from_slice(&v_bf);
        let kc2_d = up.bytes(as_bytes(&kc2));
        let vc2_d = up.bytes(as_bytes(&vc2));
        let sids_d = up.bytes(as_bytes(&sids_h));
        let pos_b_d = up.bytes(as_bytes(&pos_b_h));
        let mut sel_b = sel_t1.clone();
        sel_b.extend(vec![0i32; k_blk]); // row 1 は dense なので読まれない
        let sel_b_d = up.bytes(as_bytes(&sel_b));
        let ob_b_d = up.zeros(n_st * 3072 * 4);
        launch_k(
            "attn_part_batch_qsa",
            8,
            NSPLIT * n_st,
            128,
            &mut [qx_d, kc2_d, vc2_d, rel_d, part_d, pos_b_d, sids_d, (kv_rows as i32).bits(), 0i32.bits(), ob_b_d, done_d, sel_b_d, (k_blk as i32).bits()],
        );
        let mut got_b = vec![0f32; n_st * 3072];
        unsafe { result::memcpy_dtoh_async(&mut got_b, ob_b_d, stream.cu_stream()) }.unwrap();
        stream.synchronize().unwrap();
        for i in 0..3072 {
            assert!((got_b[i] - want_t1[i]).abs() < 2e-4, "attn_part_batch_qsa sparse row mismatch i={i}: {} != {}", got_b[i], want_t1[i]);
        }
        // row 1 (pos = 40, dense): 0..41 全トークン
        let dense_blks: Vec<i32> = (0..10).collect();
        let want_dense = cpu_attn(1, 40, &dense_blks, 41);
        for i in 0..3072 {
            assert!((got_b[3072 + i] - want_dense[i]).abs() < 2e-4, "attn_part_batch_qsa dense row mismatch i={i}: {} != {}", got_b[3072 + i], want_dense[i]);
        }

        // 6) attn_to_host_qsa (予算超え → nsel=k_blk & sel コピー、予算以下 → nsel=0)
        let ha_stride = (HA_SEL + k_blk * 4).div_ceil(4096) * 4096;
        let (ha_d, ha_h) = mapped(ha_stride);
        launch_k(
            "attn_to_host_qsa",
            1,
            1,
            256,
            &mut [qx_d, ha_d + HA_Q as u64, ha_d + HA_FQ as u64, sel_t1_d, (k_blk as i32).bits(), pos_d, ha_d + HA_NSEL as u64, ha_d + HA_SEL as u64],
        );
        stream.synchronize().unwrap();
        unsafe {
            assert_eq!(std::ptr::read_volatile((ha_h + HA_FQ) as *const u32), 1);
            assert_eq!(std::ptr::read_volatile((ha_h + HA_NSEL) as *const i32), k_blk as i32);
            let got_sel = std::slice::from_raw_parts((ha_h + HA_SEL) as *const i32, k_blk);
            assert_eq!(got_sel, sel_t1.as_slice());
        }
        let pos_small_d = up.bytes(as_bytes(&[40i32]));
        launch_k(
            "attn_to_host_qsa",
            1,
            1,
            256,
            &mut [qx_d, ha_d + HA_Q as u64, ha_d + HA_FQ as u64, sel_t1_d, (k_blk as i32).bits(), pos_small_d, ha_d + HA_NSEL as u64, ha_d + HA_SEL as u64],
        );
        stream.synchronize().unwrap();
        unsafe {
            assert_eq!(std::ptr::read_volatile((ha_h + HA_NSEL) as *const i32), 0);
        }
    }

    #[test]
    fn adapt_fetch_mid_coverage_hysteresis_and_pinning() {
        // RTX 5060 Ti 16 GB の典型値: 121 / 512 = 23.6% (15%〜65% の mid-coverage 帯)
        let cfg = AdaptCfg::from_slots(121, 32, 2).unwrap();
        assert_eq!(cfg.every, 2);
        assert!((cfg.decay - 0.92).abs() < 1e-6);
        assert_eq!(cfg.swaps_cap, 8);
        assert_eq!(cfg.pin_target, 22);
        assert!(AdaptCfg::from_slots(121, 32, 0).is_none());

        // 小規模キャッシュ (6 / 512 < 15% → every = 4、予約 2、永続 4 → pin_target = 1) で空き枠充填・ピン固定・ヒステリシスを検証
        let mut xc = XCache::new(0, 2, 6, 2);
        assert_eq!(xc.adapt.unwrap().every, 4);
        assert_eq!(xc.adapt.unwrap().pin_target, 1);
        xc.step = 4; // adapt round
        for e in 0..6 {
            xc.cnt[0][e] = 1.0;
        }
        xc.plan_layer(0, (0..6).collect());
        // 最初の永続枠 (slot 2) がピン固定され、全 6 枠が埋まる
        assert!(xc.pinned[2]);
        assert!(!xc.pinned[3]);
        assert_eq!(xc.pending.len(), 6);
        xc.pending.clear();

        // 単発ヒット (cnt = 2.0) はヒステリシス (1.0 + min_gain 1.5 = 2.5) を超えないため入れ替わらない
        xc.cnt[1][10] = 2.0;
        xc.plan_layer(1, vec![10]);
        assert!(xc.pending.is_empty());

        // 継続ヒット (cnt = 3.0 > 1.0 + 1.5) は非ピン枠を置換し、ピン枠 (slot 2) は保護される
        xc.cnt[1][10] = 3.0;
        xc.plan_layer(1, vec![10]);
        assert_eq!(xc.pending.len(), 1);
        assert_ne!(xc.pending[0].2, 2);
    }
}

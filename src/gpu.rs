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

/// SWA 層の KV のリングバッファの行数。バッチの全トークンを書いてから注意を計算するので、窓幅に TMAX を足す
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
    ($g:expr, $name:literal, $grid:expr, $block:expr, $smem:expr; $($a:expr),* $(,)?) => {
        $g.launch($name, Grid::dims($grid), $block as u32, $smem as u32, &[$(Arg::bits($a)),*])
    };
}

struct GCtrl {
    down: P,
    gf: P, // [gain; forget] を縦に並べた [2D, RANK]
}

struct GLayer {
    global: bool,
    norms: P, // [3][D]。SWA は attn_norm 1本
    attn_query: P,
    mlp_query: P,
    msg_query: P,
    wq: M, // [wq; wr; gate_attn; sink]
    wk: M, // [wk; k_dyn]
    wv: M, // [wv; v_dyn]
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
    pub head: bool,     // tools と system までの記録。会話が変わっても使うので、続きの記録に置き換えない
    fixed: Vec<u8>,     // SWA 層のリング、畳み込みの状態、下書きモデルの文脈
    rows: Vec<Vec<u8>>, // global 層の K, V (1 位置 2 KB)
}

impl KvSnap {
    pub fn bytes(&self) -> usize {
        self.fixed.len() + self.rows.iter().map(Vec::len).sum::<usize>()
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
                for row in w.chunks(cols) {
                    let f = model::bf_vec(row);
                    let s = f.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
                    sc.extend_from_slice(&s.to_le_bytes());
                    q.extend(f.iter().map(|&x| if s > 0.0 { (x / s).round() as i8 as u8 } else { 0 }));
                }
            }
        }
    }
    sc.extend(q);
    Some(sc)
}

#[derive(Clone, Copy)]
enum GExperts {
    Fp4([P; 6]),                                                      // w13, s13, a13, w2, s2, a2
    Sk { tab: P, ixd: P, tq: bool }, // SQ 形式。tab は行列ごとの SkMat、ixd は活性の逆スケール [128][FF]。tq ならトレリスの expert がある
    Gg { w13: P, w2: P, ty13: u32, ty2: u32, row13: i32, row2: i32 }, // GGUF。量子化バイト列を GPU で直接読む
    Host,                            // MXFP8 など。CPU と分担する
}

struct GSlot {
    kc: P,
    vc: P,
    host: Option<[usize; 2]>, // KV が主記憶にあれば、その K と V の主記憶側のアドレス
    hist: [P; 4],             // k, v, attn 出力, mlp 出力
    seq: [P; 4],              // 検証のバッチの [直前の入力3つ; 入力 SPEC_T 個]。外れた下書きを捨てるとき hist を戻す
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
    best: P,       // u64。最後の行の最大の logits の (値, 位置) を並べたもの (softcap が書く)
    route: P,      // 生成の 20〜23層で、GPU で計算する枠 (CPU との受け渡しの route を写したもの、u32 x 12)
    rms: P,        // (T = 1) RMS の逆数: [0..3] 注意の入力、[3] FFN の入力、[4..52] ループ 12 層のメッセージ
    relb: P,       // (prefill) [T][24][EXTENT]。相対位置のバイアス
    q8: P,         // (prefill の Q8 の行列積と GGUF の生成の expert) int8 に量子化した活性 [T][cols] と、64 要素ごとのスケール (f32)
    aq: P,         // (SQ 形式の prefill) int8 にした down の入力 [T*8][FF] と、32 要素ごとのスケール (f32)
}

const QX: usize = 3072 + 384 + 3072 + 24;
/// (T <= SPEC_T) attn_part がキーの範囲を分ける数 (gpu.cu の NSPLIT と同じ)
const NSPLIT: usize = 16;

impl Bufs {
    /// t トークン分をとる。alloc(バイト数) が場所を返す。acc は主記憶の KV 用の途中結果をとるか
    /// sq (SQ 形式) の prefill では、gate/up の出力 (gu) は使わず、act は f16 なので半分でよい
    fn new(t: usize, acc: bool, sq: bool, mut alloc: impl FnMut(usize) -> P) -> Self {
        let sqp = sq && t > SPEC_T;
        let mut fz = |n: usize| alloc(n * 4);
        Bufs {
            cap: t,
            x: fz(t * D),
            pos: fz(1),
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
            best: fz(2),
            route: fz(16),
            rms: fz(64),
            relb: if t > SPEC_T { fz(t * 24 * EXTENT) } else { 0 },
            q8: fz(t * 3072 / 4 + t * 3072 / 64),
            aq: if sqp { fz(t * TOP_K * FF / 4 + t * TOP_K * FF / 32) } else { 0 },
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
    pos: usize,
    kv_pin: usize,   // KV を主記憶へ写すときに経由するページ固定メモリ (PIN バイト)
    kv_bytes: usize, // global 層の KV の 1 位置のバイト数 (K か V の片方)。bf16 なら 2048、FP8 なら 1024
    ctx: usize,
    // T トークン分の GPU の処理を、CPU で MoE を計算する所で区切って記録した CUDA Graph。(T, 検証か) ごと
    graphs: RefCell<HashMap<(usize, bool), Vec<CudaGraph>>>,
    recording: RefCell<Vec<CudaGraph>>,
    rewind_tab: P, // conv_rewind に渡す (seq, hist, ch) の表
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
    // 生成で、主記憶の KV への注意を CPU と受け渡す主記憶 (GPU 側, 主記憶側のアドレス)。スロットごとに HA バイト。KV が VRAM に載るなら使わない
    ha: (P, usize),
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
// 主記憶の KV への注意の受け渡し。[q 3072, r 384, sink 24] の f32、結果 [3072] の f32、旗
const HA: usize = 32768;
const HA_Q: usize = 0;
const HA_O: usize = 16384;
const HA_FQ: usize = 28672; // q, r, sink を書いた (GPU が立てる)
const HA_FO: usize = 28736; // 結果を書いた (CPU が立てる)
// 生成の入出力の受け渡しの場所の並び (バイト)
const HIO_X: usize = 0;
const HIO_POS: usize = 4 * D;
const HIO_DONE: usize = 4 * D + 64; // トークンの計算が終わった (GPU が立てる)
const HIO_BEST: usize = 4 * D + 128;
const HIO_LOGITS: usize = 16384;

/// 生成で、20〜23層 (MXFP8) のよく選ばれる expert を VRAM に置いておく枠。選ばれた expert が枠にあれば GPU で、なければ CPU で計算する。
/// 枠 j は base + j * XSLOT。先頭の 2 * GROUP 枠は prefill の置き場 (staging) と同じ場所なので、prefill で使ったら空にする
struct XCache {
    base: P,
    reserved: usize,                    // 先頭のこの数の枠は、prefill の置き場と作業領域を兼ねる
    owner: Vec<Option<(usize, usize)>>, // 枠 → (層 - 20, expert)
    slot: [[Option<usize>; N_EXP]; 4],
    cnt: [[f32; N_EXP]; 4],              // 選ばれた回数 (XDECAY で減らす)
    pending: Vec<(usize, usize, usize)>, // このトークンで入れ替えると決めた (層 - 20, expert, 枠)。23層のあとにまとめて送る
    ready: Vec<bool>,                    // 枠の中身が届いているか。入れ替えると決めた枠は、転送が終わるまで使わない
    issued: Vec<usize>,                  // 転送を出したが、届いたのをまだ確かめていない枠
}

/// GPU と CPU の分担を釣り合わせるための見積もり (秒)。expert 8個 (66 MB) を PCIe で送る時間と、CPU で割り当て1つを計算する時間。
/// 実測: PCIe 4.0 x8 で 14.3 GB/s、CPU は 512 トークンの1層 (4096 割り当て) で約 130 ms。別の機械では測り直す
const GPU_PER_GROUP: f64 = 4.6e-3;
const CPU_PER_ASSIGN: f64 = 32e-6;

const KERNELS: [&str; 94] = [
    "moe_tqb",
    "rot_tq",
    "mv_bf16",
    "gemm_bf16",
    "rmsnorm",
    "mix",
    "mix_p",
    "norm2",
    "control",
    "conv",
    "qkv_post",
    "attn_part",
    "attn_tc",
    "attn_fa",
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
    "mv3_bf16",
    "mv3_bf16_t",
    "qkv_conv_post",
    "router_topk",
    "router_topk_t",
    "stamp",
    "to_host",
    "wait_host",
    "add_host",
    "from_host",
    "done_host",
    "attn_to_host",
    "attn_from_host",
    "moe_up_mx_g",
    "moe_down_mx_g",
    "gemm_sk_grouped",
    "situ_sk",
    "f16_perm",
    "moe_skb",
    "mv_q8",
    "mv3_q8",
    "mv_q8_t",
    "mv3_q8_t",
    "quant_q8",
    "gemm_q8i",
    "gemm_q8i2",
    "mv_s6",
    "s6_to_bf16",
    "mv_iq4xs",
    "iq4xs_to_bf16",
    "gemm_sk_i8",
    "moe_up_gg",
    "moe_down_gg",
    "moe_up_gg_sorted",
    "moe_down_gg_sorted",
    "moe_gg_gemm",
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
    pub fn new(mut cpu: Model, n_ctx: usize) -> Self {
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
        let want_kvq = kv_format(n_ctx, false);
        let ptx = compile_ptx_with_opts(include_str!("gpu.cu"), cuda_opts(want_kvq)).unwrap_or_else(|e| panic!("CUDA カーネルのコンパイルに失敗: {e}"));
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
                GLayer {
                    global: l.global,
                    norms: f32s(&norms, &mut up),
                    attn_query: l.attn_query.map_or(0, |q| f32s(q, &mut up)),
                    mlp_query: f32s(l.mlp_query, &mut up),
                    msg_query: l.msg_query.as_ref().map_or(0, |q| f32s(q, &mut up)),
                    wq: mat(&[(l.q8[0], l.wq), (l.q8[1], l.wr), (l.q8[2], l.gate_attn), (None, l.sink)], D, &mut up),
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
                    ctrl: l.ctrl.iter().flatten().map(|c| GCtrl { down: up.bytes(as_bytes(c.down)), gf: bfs(&[c.gain, c.forget], &mut up) }).collect(),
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
                        GExperts::Sk { tab: up.bytes(as_bytes(&tab)), ixd: f32s(&im.ixd, &mut up), tq: trellis.contains(&true) }
                    } else if let Some(gg) = &e.gg {
                        let (r13, t13, n13) = gg.raw13();
                        let (r2, t2, n2) = gg.raw2();
                        if !gg_cpu && crate::gguf::gpu_supported(t13) && crate::gguf::gpu_supported(t2) {
                            // 量子化バイト列を VRAM に常駐させ、カーネルが直接 dequant する
                            GExperts::Gg { w13: up.bytes(r13), w2: up.bytes(r2), ty13: t13, ty2: t2, row13: n13 as i32, row2: n2 as i32 }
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
        // KV の置き場は VRAM の空きを見てから決めるので、まず hist/seq だけ確保する
        let slot_hist: Vec<[P; 4]> = (0..N_SLOT).map(|_| [1024, 1024, D, D].map(|ch| up.zeros(ch * 3 * 4))).collect();
        let slot_seq: Vec<[P; 4]> = (0..N_SLOT).map(|_| [1024, 1024, D, D].map(|ch| up.zeros(ch * (SPEC_T + 3) * 4))).collect();
        let small = Bufs::new(SPEC_T, false, false, |n| up.zeros(n));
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
        Bufs::new(TMAX, true, cpu.unembed_s6.is_some(), |n| {
            big_bytes += align(n);
            0
        });
        let reserved = (2 * GROUP * XSLOT + big_bytes).div_ceil(XSLOT);

        // KV の置き場を決める。文脈が長くても、VRAM に KV と最低限の expert の枠を置けるなら GPU に置く。
        // 主記憶に回すなら CPU が bf16 で読むので、希望が FP8 の場合だけ KVQ を付け替える。
        let want_bytes = if want_kvq == 1 { 1024 } else { 2048 };
        let (free, _) = result::mem_get_info().unwrap();
        let has_mx_or_gg = cpu.layers.iter().any(|l| l.experts.mx || l.experts.gg.is_some());
        let host = need_host_kv(n_ctx, has_mx_or_gg, free, want_bytes, reserved * XSLOT);
        if host {
            eprintln!(
                "VRAM が足りないので global 層の KV は主記憶に置く (GPU なら {:.2} GB 必要、空き {:.2} GB)",
                (kv_gpu_bytes(n_ctx, want_bytes) + reserved * XSLOT + VRAM_MARGIN + KV_HEADROOM) as f64 / 1e9,
                free as f64 / 1e9
            );
        }
        let kvq = kv_format(n_ctx, host);
        let kv_bytes = if kvq == 1 { 1024 } else { 2048 };
        if kvq != want_kvq {
            // 主記憶の KV は CPU が bf16 で読むので KVQ を 0 に付け替える
            let ptx = compile_ptx_with_opts(include_str!("gpu.cu"), cuda_opts(kvq)).unwrap_or_else(|e| panic!("CUDA カーネルのコンパイルに失敗: {e}"));
            module = ctx.load_module(ptx).unwrap();
            f = KERNELS.iter().map(|&n| (n, module.load_function(n).unwrap())).collect();
        }

        let slots: Vec<GSlot> = (0..N_SLOT)
            .map(|s| {
                let global = GLOBAL_LAYERS.contains(&phys(s));
                let rows = if global { n_ctx } else { RING };
                let ([kc, vc], host) = if global && host {
                    let [(kd, kh), (vd, vh)] = [0; 2].map(|_| mapped(rows * 1024 * 2));
                    ([kd, vd], Some([kh, vh]))
                } else {
                    ([0; 2].map(|_| up.zeros(rows * if global { kv_bytes } else { 2048 })), None)
                };
                GSlot { kc, vc, host, hist: slot_hist[s], seq: slot_seq[s] }
            })
            .collect();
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
        let big = Bufs::new(TMAX, host, cpu.unembed_s6.is_some(), |n| {
            let p = at;
            at += align(n) as u64;
            p
        });
        let tab: Vec<u64> = slots.iter().flat_map(|s: &GSlot| (0..4).flat_map(move |k| [s.seq[k], s.hist[k], [1024, 1024, D, D][k] as u64])).collect();
        let rewind_tab = up.bytes(as_bytes(&tab));
        let (free, _) = result::mem_get_info().unwrap();
        let kv_where = if host { "主記憶 (bf16)".to_string() } else { format!("GPU ({})", ["bf16", "FP8"][kvq as usize]) };
        eprintln!("GPU に {:.2} GB 載せた (expert の枠 {n_slots} 個、global 層の KV は {kv_where})。残り {:.2} GB", up.total as f64 / 1e9, free as f64 / 1e9);
        let ev = || ctx.new_event(None).unwrap();
        Self {
            cpu,
            copy: ctx.new_stream().unwrap(),
            staging,
            up_done: [ev(), ev()],
            comp_done: [ev(), ev()],
            xc: RefCell::new(XCache {
                base: xbase,
                reserved,
                owner: vec![None; n_slots],
                slot: [[None; N_EXP]; 4],
                cnt: [[0.0; N_EXP]; 4],
                pending: vec![],
                ready: vec![false; n_slots],
                issued: vec![],
            }),
            fill_done: ev(),
            hx: mapped(N_LAYER * HX),
            hio: mapped(HIO_LOGITS + VOCAB * 4),
            ha: if host { mapped(N_SLOT * HA) } else { (0, 0) },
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
            pos: 0,
            // SAFETY: 確保に失敗したら止まる。解放はしない
            kv_pin: unsafe { result::malloc_host(PIN, 0) }.expect("ページ固定メモリを確保できない") as usize,
            kv_bytes,
            ctx: n_ctx,
            graphs: RefCell::new(HashMap::new()),
            recording: RefCell::new(vec![]),
            rewind_tab,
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
        if name != "stamp" && self.capturing.get() && stamping() {
            self.stamp(KERNELS.iter().find(|k| **k == name).unwrap());
        }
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
    pub(crate) fn logits(&self, x: P, y: P, t: usize) {
        if self.unembed_iq4xs != 0 {
            // mv_iq4xs は 1 回に 8 トークンまで。1 ワープが 4 行 (gpu.cu の IQ4XS_R)
            for t0 in (0..t).step_by(SPEC_T) {
                let n = SPEC_T.min(t - t0) as i32;
                k!(self, "mv_iq4xs", (201024 / 4 * 32usize).div_ceil(256), 256, 0; self.unembed_iq4xs, self.gg_tab, x + f4(t0 * D), y + f4(t0 * 201024), 201024i32, n);
            }
            return;
        }
        if self.unembed_s6 == 0 {
            return self.gemm(self.unembed, x, y, 201024, D, t);
        }
        for t0 in (0..t).step_by(SPEC_T) {
            let n = SPEC_T.min(t - t0);
            k!(self, "mv_s6", 201024 / 32, 256, 0; self.unembed_s6, x + f4(t0 * D), y + f4(t0 * 201024), 201024i32, n as i32);
        }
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
            k!(self, "mv_q8", (rows * 32).div_ceil(256), 256, 0; m.p, x, y, rows as i32, cols as i32);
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
            k!(self, "mix", (nq, t), 768, 0; blocks, nb as i32, cur, queries, out, t as i32, nw, nws as i32, rms);
        } else {
            k!(self, "mix_p", (nq, t), 256, 0; blocks, nb as i32, cur, queries, out, t as i32, nw, nws as i32, rms);
        }
    }

    /// control cs[j] (j < 3) を、入力 j に メッセージ msg + slab(j) でかけて out + slab(j) に書く。並びは [j][T][D]。
    /// 入力 j は shared なら cur (全部共通)、そうでなければ cur + slab(j) で、out と同じでよい。T = 1 なら全部を1組の起動で計算する
    /// (T = 1) cur_rms, msg_rms は入力とメッセージの RMS の逆数 (mix が書いたもの)
    #[allow(clippy::too_many_arguments)]
    fn control(&self, cur: P, shared: bool, out: P, msg: P, cs: &[GCtrl], t: usize, cur_rms: P, msg_rms: P) {
        let b = self.bufs(t);
        let slab = |j: usize| f4(j * t * D);
        if t == 1 {
            let w = |j: usize, f: fn(&GCtrl) -> P| cs.get(j).map_or(0, f);
            let stride = if shared { 0 } else { D as i32 };
            k!(self, "ctrl_down", (8, cs.len()), 256, 0; cur, stride, msg, w(0, |c| c.down), w(1, |c| c.down), w(2, |c| c.down), b.g, cur_rms, msg_rms);
            k!(self, "ctrl_up", (D * 32).div_ceil(256), 256, 0;
                cur, stride, out, msg, w(0, |c| c.gf), w(1, |c| c.gf), w(2, |c| c.gf), b.g, cs.len() as i32);
            return;
        }
        if t <= SPEC_T {
            let w = |j: usize, f: fn(&GCtrl) -> P| cs.get(j).map_or(0, f);
            let stride = if shared { 0 } else { (t * D) as i32 };
            k!(self, "ctrl_down_t", (16, cs.len()), 256, 0; cur, stride, msg, w(0, |c| c.down), w(1, |c| c.down), w(2, |c| c.down), b.g, t as i32);
            k!(self, "ctrl_up_t", (D * 32).div_ceil(256), 256, 0;
                cur, stride, out, msg, w(0, |c| c.gf), w(1, |c| c.gf), w(2, |c| c.gf), b.g, cs.len() as i32, t as i32);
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
            self.gemm(c.down, b.cat, b.g, 64, 2 * D, t);
            self.gemm(c.gf, b.g, b.gf, 2 * D, 64, t);
            k!(self, "control", (D.div_ceil(256), t), 256, 0; o, m, b.gf);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&self, cur: P, cs: usize, w: P, dyn_: Option<usize>, hist: P, out: P, os: usize, ch: usize, cph: usize, t: usize, seq: P, res: P) {
        let d = dyn_.map_or(-1, |d| d as i32);
        assert!(t <= 16 || cur != out, "conv: T > CONV_T なら out と cur は別の場所");
        // 64 スレッドのブロックにして、ch = 1024 でも 16 個の SM に配る (256 では 4 個)
        k!(self, "conv", (ch.div_ceil(64), t.div_ceil(16)), 64, 0; cur, cs as i32, w, d, hist, out, os as i32, ch as i32, cph as i32, t as i32, seq, res);
    }

    /// トークンの埋め込みと先頭の位置を GPU に送る
    fn inputs(&self, tokens: &[u32]) {
        assert!(self.pos + tokens.len() <= self.ctx, "文脈長の上限 {} を超えた", self.ctx);
        let e: Vec<f32> = tokens
            .iter()
            .flat_map(|&tok| {
                let mut e = model::bf_row(self.cpu.embed, tok as usize, D);
                model::rmsnorm(&mut e, Some(self.cpu.embed_norm));
                e
            })
            .collect();
        if self.host_io(tokens.len()) {
            // SAFETY: hio は主記憶の受け渡しの場所。GPU はグラフの最初のカーネル (from_host) で読む
            unsafe {
                let p = self.hio.1;
                std::ptr::copy_nonoverlapping(e.as_ptr(), (p + HIO_X) as *mut f32, D);
                std::ptr::write_volatile((p + HIO_POS) as *mut i32, self.pos as i32);
                std::ptr::write_volatile((p + HIO_DONE) as *mut u32, 0);
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            }
            return;
        }
        let b = self.bufs(tokens.len());
        self.htod(b.x, &e);
        self.htod(b.pos, &[self.pos as i32]);
    }

    /// 生成 (1トークンの CUDA Graph) では、入出力を主記憶の hio で受け渡す
    fn host_io(&self, t: usize) -> bool {
        t == 1 && !model::tracing()
    }

    /// (host_io のとき) グラフが終わるのを待つ
    fn wait_done(&self) {
        let flag = (self.hio.1 + HIO_DONE) as *const u32;
        let t0 = Instant::now();
        // SAFETY: 旗は GPU が書くので volatile で読む
        while unsafe { std::ptr::read_volatile(flag) } == 0 {
            std::hint::spin_loop();
            assert!(t0.elapsed().as_secs() < 30, "GPU がトークンの計算を終えない");
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }

    /// 位置 self.pos から T トークンを処理する。T <= SPEC_T なら、最初の1回でカーネル列を CUDA Graph に記録し、
    /// 以降は再生する。それより多いときとトレース中は、毎回カーネルを投げる。
    /// verify なら全行の最大の logits の位置を b.amax に、そうでなければ最後の行の logits を b.logits に書く
    fn run(&self, t: usize, verify: bool) {
        let key = (t, verify);
        let small = t <= SPEC_T && !model::tracing();
        if small
            && !stamping()
            && let Some(gs) = self.graphs.borrow().get(&key)
        {
            if t == 1 {
                let moe_seq = self.moe_seq.borrow().clone();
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
            let moe_seq = self.moe_seq.borrow().clone();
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
        }
        self.capturing.set(small);
        if small {
            self.moe_seq.borrow_mut().clear();
        }
        if small && t == 1 {
            self.host_seq.borrow_mut().clear();
        }
        self.begin();
        self.record(t, verify);
        self.end();
        self.capturing.set(false);
        if small && t == 1 {
            self.serve_host();
        }
        if small {
            let gs = std::mem::take(&mut *self.recording.borrow_mut());
            self.graphs.borrow_mut().insert(key, gs);
        }
    }

    /// 1トークンを処理して、語彙の logits を返す。
    pub fn forward(&mut self, token: u32) -> Vec<f32> {
        self.inputs(&[token]);
        self.run(1, false);
        self.pos += 1;
        if self.host_io(1) {
            self.wait_done();
            // SAFETY: softcap が主記憶にも書いた logits。旗が立ったので書き終わっている
            return unsafe { std::slice::from_raw_parts((self.hio.1 + HIO_LOGITS) as *const f32, VOCAB) }.to_vec();
        }
        self.dtoh(self.small.logits, VOCAB)
    }

    /// 1トークンを処理して、logits の最大の位置 (貪欲法の次のトークン) を返す。logits は GPU で調べ、位置だけを読む
    pub fn forward_greedy(&mut self, token: u32) -> u32 {
        self.inputs(&[token]);
        self.run(1, false);
        if stamping() {
            self.report_stamps("stamp");
        }
        self.pos += 1;
        let best = if self.host_io(1) {
            self.wait_done();
            // SAFETY: done_host が書いた値
            unsafe { std::ptr::read_volatile((self.hio.1 + HIO_BEST) as *const u64) }
        } else {
            self.dtoh::<u64>(self.small.best, 1)[0]
        };
        0xffff_ffff - best as u32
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

    /// プロンプトを TMAX トークンずつまとめて処理し、最後のトークンの logits を返す。
    /// after(chunk の長さ) はチャンクごとに呼ばれ、その間 taps にそのチャンクの層出力がある
    pub fn prefill_with(&mut self, tokens: &[u32], mut after: impl FnMut(&Self, usize)) -> Vec<f32> {
        for chunk in tokens.chunks(TMAX) {
            self.inputs(chunk);
            self.run(chunk.len(), false);
            after(self, chunk.len());
            self.pos += chunk.len();
        }
        self.dtoh(self.bufs(tokens.len().saturating_sub(1) % TMAX + 1).logits, VOCAB)
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Vec<f32> {
        self.prefill_with(tokens, |_, _| {})
    }

    /// (投機的デコード) tokens を位置 self.pos から一度に処理し、各行の次のトークン (logits の最大の位置) を返す。
    /// 外れた下書きは rewind で捨てる
    pub fn verify(&mut self, tokens: &[u32]) -> Vec<u32> {
        assert!(tokens.len() <= SPEC_T);
        self.inputs(tokens);
        self.run(tokens.len(), true);
        if stamping() {
            self.stream.synchronize().unwrap();
            self.report_stamps(&format!("verify{}", tokens.len()));
        }
        self.pos += tokens.len();
        self.dtoh::<i32>(self.small.amax, tokens.len()).into_iter().map(|t| t as u32).collect()
    }

    /// 直前の verify の row 行目の logits。温度付きのサンプリングで使う
    pub fn verify_logits(&self, row: usize) -> Vec<f32> {
        let x = self.small.logits_all + f4(row * 201024);
        k!(self, "softcap", VOCAB.div_ceil(256), 256, 0; x, VOCAB as i32, self.small.best, 0u64);
        self.dtoh(x, VOCAB)
    }

    /// 直前の verify の t トークンのうち、先頭 keep 個だけを残す。畳み込みの状態を戻し、位置を下げる。
    /// KV キャッシュは位置で読むので、捨てた位置は次に書くときに上書きされる
    pub fn rewind(&mut self, keep: usize, t: usize) {
        if keep < t {
            k!(self, "conv_rewind", (D.div_ceil(256), self.slots.len() * 4), 256, 0; self.rewind_tab, keep as i32);
            self.pos -= t - keep;
        }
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

    /// 次に処理するトークンの位置 (= ここまでに処理したトークン数)
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// 文脈長の上限
    pub fn max_ctx(&self) -> usize {
        self.ctx
    }

    /// 文脈を捨てて位置 0 から始め直す。畳み込みが持つ直前3トークンの入力を 0 に戻す。
    /// KV キャッシュは、注意が今の文脈の位置しか読まないので消さなくてよい
    pub fn reset(&mut self) {
        for s in &self.slots {
            for (&h, ch) in s.hist.iter().zip([1024, 1024, D, D]) {
                // SAFETY: hist は ch * 3 個の f32 で確保してある
                unsafe { result::memset_d8_async(h, 0, ch * 3 * 4, self.stream.cu_stream()) }.unwrap();
            }
        }
        self.stream.synchronize().unwrap();
        self.pos = 0;
    }

    /// SQ 形式 (Strata の SQ-10) の重みか
    pub fn sq(&self) -> bool {
        self.unembed_s6 != 0
    }

    /// expert が GGUF の量子化のまま VRAM にある重みか
    pub fn gguf(&self) -> bool {
        self.gg_tab != 0
    }

    /// global 層の KV が主記憶にあるか
    pub fn host_kv(&self) -> bool {
        self.slots.iter().any(|s| s.host.is_some())
    }

    /// 文脈を作る VRAM の場所。(位置で読む global の KV, 丸ごと写す (場所, バイト数))
    fn kv_regions(&self, d: Option<&Drafter>) -> (Vec<P>, Vec<(P, usize)>) {
        let (mut rows, mut fixed) = (vec![], vec![]);
        for (i, s) in self.slots.iter().enumerate() {
            if GLOBAL_LAYERS.contains(&phys(i)) {
                rows.extend([s.kc, s.vc]);
            } else {
                fixed.extend([(s.kc, RING * 2048), (s.vc, RING * 2048)]);
            }
            fixed.extend(s.hist.iter().zip([1024, 1024, D, D]).map(|(&h, ch)| (h, ch * 3 * 4)));
        }
        fixed.extend(d.into_iter().flat_map(Drafter::kv_regions));
        (rows, fixed)
    }

    fn kv_read(&self, src: P, out: &mut [u8]) {
        for (i, c) in out.chunks_mut(PIN).enumerate() {
            // SAFETY: kv_pin は PIN バイトある。転送が終わってから写す
            unsafe {
                let pin = std::slice::from_raw_parts_mut(self.kv_pin as *mut u8, c.len());
                result::memcpy_dtoh_async(pin, src + (i * PIN) as u64, self.stream.cu_stream()).unwrap();
                self.stream.synchronize().unwrap();
                par_copy(pin, c.as_mut_ptr());
            }
        }
    }

    fn kv_write(&self, dst: P, src: &[u8]) {
        for (i, c) in src.chunks(PIN).enumerate() {
            // SAFETY: kv_pin は PIN バイトある。前の転送が終わってから上書きする
            unsafe {
                par_copy(c, self.kv_pin as *mut u8);
                let pin = std::slice::from_raw_parts(self.kv_pin as *const u8, c.len());
                result::memcpy_htod_async(dst + (i * PIN) as u64, pin, self.stream.cu_stream()).unwrap();
            }
            self.stream.synchronize().unwrap();
        }
    }

    /// 今の文脈を s に写す。s.tokens が tokens の先頭なら、global の KV はその続きだけを読む
    pub fn save_kv(&self, d: Option<&Drafter>, s: &mut KvSnap, tokens: &[u32]) {
        assert_eq!(tokens.len(), self.pos);
        let (rows, fixed) = self.kv_regions(d);
        let from = s.tokens.len() * self.kv_bytes;
        s.rows.resize_with(rows.len(), Vec::new);
        for (v, &p) in s.rows.iter_mut().zip(&rows) {
            v.resize(self.pos * self.kv_bytes, 0);
            self.kv_read(p + from as u64, &mut v[from..]);
        }
        s.fixed.resize(fixed.iter().map(|f| f.1).sum(), 0);
        let mut at = 0;
        for &(p, n) in &fixed {
            self.kv_read(p, &mut s.fixed[at..at + n]);
            at += n;
        }
        s.tokens.clear();
        s.tokens.extend_from_slice(tokens);
    }

    /// s の文脈に戻す。global の KV のうち、VRAM に同じものがある先頭 keep 位置は送らない
    pub fn load_kv(&mut self, d: Option<&mut Drafter>, s: &KvSnap, keep: usize) {
        let (rows, fixed) = self.kv_regions(d.as_deref());
        for (v, &p) in s.rows.iter().zip(&rows) {
            self.kv_write(p + (keep * self.kv_bytes) as u64, &v[keep * self.kv_bytes..]);
        }
        let mut at = 0;
        for &(p, n) in &fixed {
            self.kv_write(p, &s.fixed[at..at + n]);
            at += n;
        }
        self.pos = s.tokens.len();
        if let Some(d) = d {
            d.set_ctx_end(self.pos);
        }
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
            k!(self, "moe_sum", (t * D).div_ceil(256), 256, 0; b.yd, b.wts, b.y, t as i32);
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
            xc.cnt.iter_mut().flatten().for_each(|c| *c *= XDECAY);
            if !xc.issued.is_empty() && self.fill_done.is_complete() {
                for s in std::mem::take(&mut xc.issued) {
                    xc.ready[s] = true;
                }
            }
        }
    }

    /// CPU で計算した expert のうち選ばれた回数の多いものを、空いた枠か回数の最も少ない枠へ送ると決める。
    /// 転送は、GPU がまだ枠を読んでいるかもしれないので、token_done のあとにまとめて出す
    fn plan_fills(&self, xc: &mut XCache, li: usize, mut on_cpu: Vec<usize>) {
        on_cpu.sort_by(|&a, &c| xc.cnt[li][c].total_cmp(&xc.cnt[li][a]));
        for &ex in on_cpu.iter().take(XFILLS) {
            let score = |xc: &XCache, s: usize| xc.owner[s].map_or(-1.0, |(l2, e2)| xc.cnt[l2][e2]);
            let victim = (0..xc.owner.len()).min_by(|&a, &c| score(xc, a).total_cmp(&score(xc, c))).unwrap();
            if score(xc, victim) >= xc.cnt[li][ex] {
                break;
            }
            if let Some((l2, e2)) = xc.owner[victim] {
                xc.slot[l2][e2] = None;
            }
            xc.owner[victim] = Some((li, ex));
            xc.slot[li][ex] = Some(victim);
            xc.ready[victim] = false;
            xc.pending.push((li, ex, victim));
        }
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

    /// (生成、主記憶に KV がある global 層) GPU が書いた q, r, sink を待ち、KV 全体への注意を CPU で計算して返す
    fn host_attn(&self, slot: usize) {
        let at = self.ha.1 + slot * HA;
        let flag = (at + HA_FQ) as *mut u32;
        let [kh, vh] = self.slots[slot].host.unwrap();
        let rel = model::bf_vec(self.cpu.layers[phys(slot)].rel_proj);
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
            host_attn::attend(&qr[..3072], &qr[3072..3456], &qr[3456..], kh as *const u16, vh as *const u16, self.pos + 1, &rel, out);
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
        k!(self, "moe_sum", (t * D).div_ceil(256), 256, 0; b.yd, b.wts, b.y, t as i32);
        k!(self, "add", (t * D).div_ceil(256), 256, 0; b.y, b.a, b.y, (t * D) as i32);
    }

    /// T トークン分のカーネル列を投げる。logits は、verify なら全行の最大の位置だけ、そうでなければ最後の行を求める
    fn record(&self, t: usize, verify: bool) {
        let b = self.bufs(t);
        let io = t == 1 && self.capturing.get();
        if io {
            k!(self, "from_host", D.div_ceil(256), 256, 0; self.hio.0 + HIO_X as u64, self.hio.0 + HIO_POS as u64, b.x, b.pos);
        }
        let slab = |i: usize| f4(i * t * D); // [種類][T][D] の i 番目
        let mut nb = 0;
        for il in 0..CORE.0 {
            self.layer(il, il, il, &mut nb, None, t);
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
                        self.mix(b.bank, 1, b.bank + slab(1), self.msg_queries, 4 * (CORE.1 - CORE.0), b.msgs, t, None, if t == 1 { b.rms + f4(4) } else { 0 });
                    }
                    Some(b.msgs + slab(4 * (ip - CORE.0)))
                } else {
                    self.mix(b.bank, 1, b.bank + slab(1), self.layers[ip].msg_query, 4, b.msgs, t, None, 0);
                    Some(b.msgs)
                };
                self.layer(ip, ip, slot, &mut nb, msgs, t);
            }
        }
        for il in CORE.1..N_LAYER {
            self.layer(il, il, il, &mut nb, None, t);
        }
        self.mix(b.blocks, nb, b.x, self.output_query, 1, b.h, t, None, 0);
        // 正規化した最後の隠れ状態は、下書きモデルの4つ目の入力でもある
        let normed = b.taps + f4(3 * b.cap * D);
        k!(self, "rmsnorm", t, 256, 0; b.h, self.norm, normed, 0i32, t as i32);
        if verify {
            // softcap は単調なので、最大の位置は変わらない
            self.logits(normed, b.logits_all, t);
            k!(self, "argmax_rows", t, 1024, 0; b.logits_all, 201024i32, VOCAB as i32, b.amax);
        } else {
            self.logits(normed + f4((t - 1) * D), b.logits, 1);
            // SAFETY: best は 8 バイトある
            unsafe { result::memset_d8_async(b.best, 0, 8, self.stream.cu_stream()) }.unwrap();
            let host = if io { self.hio.0 + HIO_LOGITS as u64 } else { 0 };
            k!(self, "softcap", VOCAB.div_ceil(256), 256, 0; b.logits, VOCAB as i32, b.best, host);
            if io {
                k!(self, "done_host", 1, 32, 0; b.best, self.hio.0 + HIO_BEST as u64, self.hio.0 + HIO_DONE as u64);
            }
        }
    }

    /// (prefill、主記憶の KV) 位置 0..pos+t の KV を KB 位置ずつ置き場に送り、塊ごとに注意を足し込む。
    /// GPU が主記憶を直接読むと、クエリのタイルごとに同じ KV を読み直すことになり遅い
    fn attn_host(&self, host: [usize; 2], l: &GLayer, t: usize) {
        // 置き場 1 つ (65.7 MB) に K と V が入る位置数 (1 位置 2 KB ずつ)。16 の倍数に切り下げる
        const KB: usize = GROUP * (W13 + S13 + W2 + S2) / 4096 / 16 * 16;
        let (b, st, end) = (&self.big, self.staging[0], self.pos + t);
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

    #[allow(clippy::too_many_arguments)]
    /// msgs はループの 2 周目以降のメッセージ [4][T][D] の場所
    fn layer(&self, il: usize, ip: usize, slot: usize, nb: &mut usize, msg: Option<P>, t: usize) {
        let msgs = msg.is_some();
        let (l, s, b) = (&self.layers[il], &self.slots[slot], self.bufs(t));
        let slab = |i: usize| f4(i * t * D);
        let ti = t as i32;
        // attention の入力: SWA は1本、global は Q, K, V に1本ずつ
        // control がなければ、正規化も mix のカーネルでかける
        let wstride = if l.global { D } else { 0 };
        let fused = il > 0 && !msgs;
        if il > 0 {
            self.mix(
                b.blocks,
                *nb,
                b.x,
                l.attn_query,
                if l.global { 3 } else { 1 },
                b.inp,
                t,
                fused.then_some((l.norms, wstride)),
                if msgs && t == 1 { b.rms } else { 0 },
            );
        } else {
            self.copy(b.inp, b.x, t * D);
        }
        let separate = l.global || msgs;
        if msgs {
            // SWA は1本の入力から Q, K, V の3本を作る
            let mr = b.rms + f4(4 + 4 * (ip - CORE.0));
            self.control(b.inp, !l.global, b.inp, msg.unwrap(), &l.ctrl[..3], t, b.rms, mr);
        }
        let n_in = if separate { 3 } else { 1 };
        if !fused {
            k!(self, "rmsnorm", n_in * t, 256, 0; b.inp, l.norms, b.inp, wstride as i32, ti);
        }
        let (xq, xk, xv) = if separate { (b.inp, b.inp + slab(1), b.inp + slab(2)) } else { (b.inp, b.inp, b.inp) };

        let nk = if l.global { 1024 + 32 } else { 1024 };
        if t == 1 && l.wq.q8 && l.wk.q8 && l.wv.q8 {
            k!(self, "mv3_q8", ((QX + 2 * nk) * 32).div_ceil(256), 256, 0;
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
        // 小さいバッチ (生成と検証) では、外れた下書きを捨てられるよう畳み込みの入力を残す
        let seq = |k: usize| if t <= SPEC_T { s.seq[k] } else { 0 };
        let ring = if l.global { 0 } else { RING as i32 };
        if t == 1 {
            k!(self, "qkv_conv_post", 64, 128, 0; b.qx, b.kx, b.vx, l.k_conv, l.v_conv, dyn_.map_or(-1, |d| d as i32),
                s.hist[0], s.hist[1], s.seq[0], s.seq[1], l.q_clip, l.rel_clip, b.pos, ring, s.kc, s.vc, s.host.is_some() as i32);
        } else {
            self.conv(b.kx, nk, l.k_conv, dyn_, s.hist[0], b.kp, 1024, 1024, 128, t, seq(0), 0);
            self.conv(b.vx, nk, l.v_conv, dyn_, s.hist[1], b.vp, 1024, 1024, 128, t, seq(1), 0);
            k!(self, "qkv_post", (64, t), 128, 0; b.qx, b.kp, b.vp, l.q_clip, l.rel_clip, b.pos, ring, s.kc, s.vc);
        }
        if t == 1 && s.host.is_some() && self.capturing.get() {
            // 主記憶の KV は CPU が読んで注意を計算する (serve_host)
            let at = |off: usize| self.ha.0 + (slot * HA + off) as u64;
            self.host_seq.borrow_mut().push(HostEv::Attn(slot));
            k!(self, "attn_to_host", 1, 256, 0; b.qx, at(HA_Q), at(HA_FQ));
            k!(self, "wait_host", 1, 32, 0; at(HA_FO), 0u64, 0u64, 0i32);
            k!(self, "attn_from_host", 12, 256, 0; b.qx, at(HA_O), b.o);
        } else if t > 1 && t <= SPEC_T && s.host.is_none() {
            // 検証は、T トークン x 3 ヘッドの行をまとめてテンソルコアで計算する (KV を1回だけ読む)
            k!(self, "attn_tc", (8, NSPLIT), 128, 0; b.qx, s.kc, s.vc, l.rel_proj, b.part, b.pos, ring, b.o, b.done, ti);
        } else if t <= SPEC_T {
            k!(self, "attn_part", (8, NSPLIT * t), 128, 0; b.qx, s.kc, s.vc, l.rel_proj, b.part, b.pos, ring, b.o, b.done);
        } else if let Some(host) = s.host {
            self.attn_host(host, l, t);
        } else {
            k!(self, "rel_table", (t, 24), 256, 0; b.qx, l.rel_proj, b.relb, ti);
            k!(self, "attn_fa", (8, t.div_ceil(32)), 192, 0; b.qx, s.kc, s.vc, b.relb, b.o, b.pos, ring, ti);
        }
        self.gemm_m(l.wo, b.o, b.a, D, 3072, t);
        let start = ip.is_multiple_of(BLOCK);
        // 出力は、wo が読み終えた b.o に置く
        self.conv(b.a, D, l.attn_conv, None, s.hist[2], b.o, D, D, D, t, seq(2), if start { 0 } else { b.x });
        // ブロックの先頭層は残差を引き継がず、入力をブロック列に積む
        if start {
            self.copy(b.blocks + slab(*nb), b.x, t * D);
            *nb += 1;
            self.copy(b.x, b.o, t * D);
        }

        let mlp_fused = !msgs;
        self.mix(b.blocks, *nb, b.x, l.mlp_query, 1, b.h, t, mlp_fused.then_some((l.mlp_norm, 0)), if msgs && t == 1 { b.rms + f4(3) } else { 0 });
        if msgs {
            self.control(b.h, false, b.h, msg.unwrap() + slab(3), &l.ctrl[3..], t, b.rms + f4(3), b.rms + f4(4 + 4 * (ip - CORE.0) + 3));
        }
        if !mlp_fused {
            k!(self, "rmsnorm", t, 256, 0; b.h, l.mlp_norm, b.h, 0i32, ti);
        }
        if !matches!(l.experts, GExperts::Host) {
            if t == 1 {
                k!(self, "router_topk", 64, 256, 0; l.router, b.h, b.rl, l.router_bias, b.ids, b.wts, b.done + f4(SPEC_T * 24));
            } else if t <= SPEC_T {
                k!(self, "router_topk_t", 64, 256, 0; l.router, b.h, b.rl, l.router_bias, b.ids, b.wts, b.done + f4(SPEC_T * 24), ti);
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
            GExperts::Sk { tab, ixd, tq } => {
                // 活性は f16 にして並べ替えておく (置き場は、この後の down が書く yd)。トレリスの expert には回転した活性 hr も作る
                let hh = b.yd;
                let hr = if tq { b.yd + (t * D * 2) as u64 } else { hh };
                let n = (t * TOP_K) as i32;
                let [sg_d, q_d, sg_ff, q_ff] = self.rot;
                k!(self, "f16_perm", (t * D).div_ceil(256), 256, 0; b.h, hh, (t * D) as i32);
                if tq {
                    k!(self, "rot_tq", t, 256, 0; hh, hr, D as i32, sg_d, q_d, 0u64, 0u64);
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
                    k!(self, "moe_sum", (t * D).div_ceil(256), 256, 0; b.yd, b.wts, b.y, ti);
                } else {
                    k!(self, "moe_sort", 1, 1024, 0; b.ids, n, b.order, b.off);
                    // S_K の expert は gemm_sk_i8、SF4 は gemm_sk_grouped で計算する。gate/up の出力には、カーネルの中で SITU をかけて act (SF4) か aq (S_K) に書く
                    let (xq, xs) = (b.q8, b.q8 + (t * D) as u64);
                    let (aq, as_) = (b.aq, b.aq + (t * TOP_K * FF) as u64);
                    k!(self, "quant_q8", (t, (D / 64).div_ceil(8)), 256, 0; b.h, D as i32, xq, xs, 1i32);
                    k!(self, "gemm_sk_grouped", (2 * FF / 64, 128 * SKP), 128, 0; tab, 0i32, (2 * FF) as i32, D as i32, hh, hr, TOP_K as i32, b.order, b.off, b.gu, b.act, ixd);
                    k!(self, "gemm_sk_i8", (2 * FF / 64, 128 * SKI), 128, 0; tab, 0i32, (2 * FF) as i32, D as i32, xq, xs, TOP_K as i32, b.order, b.off, b.gu, aq, as_, ixd);
                    rot_act(self);
                    k!(self, "gemm_sk_grouped", (D / 64, 128 * SKP), 128, 0; tab, 1i32, D as i32, FF as i32, b.act, b.act, 1i32, b.order, b.off, b.yd, b.act, ixd);
                    k!(self, "gemm_sk_i8", (D / 64, 128 * SKI), 128, 0; tab, 1i32, D as i32, FF as i32, aq, as_, 1i32, b.order, b.off, b.yd, aq, as_, ixd);
                    k!(self, "moe_sum", (t * D).div_ceil(256), 256, 0; b.yd, b.wts, b.y, ti);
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
                    k!(self, "moe_sum", (t * D).div_ceil(256), 256, 0; b.yd, b.wts, b.y, ti);
                }
            }
            GExperts::Gg { w13, w2, ty13, ty2, row13, row2 } => {
                // GGUF の量子化重みは VRAM に常駐しているので、CPU を挟まず dequant しながら計算する
                let tab = self.gg_tab;
                let n = (t * TOP_K) as i32;
                // 活性を 64 要素ごとに int8 にして、up の格子の値が整数の形式は dp4a で掛ける
                let (xq, xs) = (b.q8, b.q8 + (t * D) as u64);
                k!(self, "quant_q8", (t, (D / 64).div_ceil(8)), 256, 0; b.h, D as i32, xq, xs, 0i32);
                if t > 1 {
                    // 検証と prefill では複数トークンが同じ expert を選ぶ。expert 順にまとめて
                    // dequant を共有し、yd に書いた寄与を moe_sum で重み付けして足す
                    k!(self, "moe_sort", 1, 1024, 0; b.ids, n, b.order, b.off);
                    // 使われる expert は多くても t * TOP_K 個。グリッドの y はその数だけにする
                    let ne = (t * TOP_K).min(N_EXP);
                    if t > SPEC_T && !gg_scalar() {
                        // prefill は重みのタイルを f16 にして、expert の割り当て 64 個ずつテンソルコアで掛ける。
                        // gate/up は gu に交互に並べて書き、situ_rows で act にする
                        k!(self, "moe_gg_gemm", (2 * FF / 64, ne), 128, 0;
                            w13, tab, ty13 as i32, row13, D as i32, (2 * FF) as i32, b.order, b.off, b.h, TOP_K as i32, b.gu, 1i32);
                        k!(self, "situ_rows", (t * TOP_K * FF).div_ceil(256), 256, 0; b.gu, b.act, n);
                        k!(self, "moe_gg_gemm", (D / 64, ne), 128, 0;
                            w2, tab, ty2 as i32, row2, FF as i32, D as i32, b.order, b.off, b.act, 1i32, b.yd, 0i32);
                    } else {
                        k!(self, "moe_up_gg_sorted", (FF / 64, ne), 256, 0;
                            w13, tab, ty13 as i32, row13, b.order, b.off, b.h, xq, xs, b.act);
                        k!(self, "moe_down_gg_sorted", (D / 4, ne), 128, 0;
                            w2, tab, ty2 as i32, row2, b.order, b.off, b.act, b.yd);
                    }
                    k!(self, "moe_sum", (t * D).div_ceil(256), 256, 0; b.yd, b.wts, b.y, n);
                } else {
                    k!(self, "moe_up_gg", (t * TOP_K * FF * 32).div_ceil(256 * 8), 256, 0;
                        w13, tab, ty13 as i32, row13, b.ids, b.h, xq, xs, b.act, t as i32);
                    k!(self, "moe_down_gg", (t * D * 32).div_ceil(256), 256, 0;
                        w2, tab, ty2 as i32, row2, b.ids, b.wts, b.act, b.y, t as i32);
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
        self.conv(b.y, D, l.mlp_conv, None, s.hist[3], b.a, D, D, D, t, seq(3), b.x);
        if let Some(j) = TAP_SLOTS.iter().position(|&s| s == slot) {
            self.copy(b.taps + f4(j * b.cap * D), b.x, t * D);
        }
        if model::tracing() && t == 1 {
            model::trace(slot, &self.dtoh(b.x, D));
        }
    }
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

/// 重みを全コアで写す。mmap のページフォルトも各スレッドに分かれる
///
/// # Safety
/// dst は src.len() バイト書き込めて、src と重ならない
unsafe fn par_copy(src: &[u8], dst: *mut u8) {
    if src.len() < 1 << 20 {
        // SAFETY: 呼び出し側の約束どおり
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
        return;
    }
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    let (size, dst) = (src.len().div_ceil(n), dst as usize);
    std::thread::scope(|s| {
        for (i, c) in src.chunks(size).enumerate() {
            // SAFETY: 各スレッドは dst の重ならない範囲に書く
            s.spawn(move || unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), (dst + i * size) as *mut u8, c.len()) });
        }
    });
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

    fn kv_regions(&self) -> Vec<(P, usize)> {
        match self {
            Self::DSpark(d) => d.kv_regions(),
            Self::DFlash2(d) => d.kv_regions(),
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

    /// カーネルが NVRTC でコンパイルでき、KERNELS の名前がどれも gpu.cu にある (GPU がなくても確かめられる)
    #[test]
    fn kernels_compile() {
        for kvq in 0..2 {
            let src = compile_ptx_with_opts(include_str!("gpu.cu"), cuda_opts(kvq)).unwrap_or_else(|e| panic!("{e}")).to_src();
            for k in KERNELS {
                assert!(src.contains(&format!(".entry {k}(")), "{k} がない");
            }
        }
    }
}

//! Inkling 2 Mini のテキスト部の順伝播。1トークンずつ処理する。
//! 仕様は llama.cpp の src/models/inkling2.cpp と inkling2-loop.cpp に合わせている。

use crate::kernels::{dequant_mxfp8, dot_2x4, dot_4x4, dot_bf16, dot_mxfp8, dot_nvfp4};
use crate::st::SafeTensors;

pub const D: usize = 2304;
pub(crate) const N_LAYER: usize = 24;
pub(crate) const N_HEAD: usize = 24;
pub(crate) const N_KV: usize = 8;
pub(crate) const HD: usize = 128;
pub(crate) const N_REL: usize = 16;
pub(crate) const EXTENT: usize = 1024; // 相対位置表の長さ。SWA の窓幅も同じ 1024
pub(crate) const N_EXP: usize = 128;
pub(crate) const TOP_K: usize = 8;
pub(crate) const FF: usize = 1152;
pub(crate) const RANK: usize = 64;
pub(crate) const CORE: (usize, usize) = (6, 18);
pub(crate) const PASSES: usize = 3;
pub(crate) const BLOCK: usize = 6; // attention residual の1ブロックの層数
pub(crate) const N_SLOT: usize = N_LAYER + (PASSES - 1) * (CORE.1 - CORE.0);
pub(crate) const VOCAB: usize = 200058;
pub(crate) const EPS: f32 = 1e-6;
pub(crate) const QK_CLIP: f32 = 22.627416997969522;
pub(crate) const REL_CLIP: f32 = 8.0;
pub(crate) const ROUTE_SCALE: f32 = 8.0;
pub(crate) const SITU_BETA: f32 = 4.0;
pub(crate) const SITU_LINEAR: f32 = 25.0;
pub(crate) const SOFTCAP: f32 = 30.0;
pub(crate) const MXFP8_FROM: usize = 20; // 20〜23層の expert は MXFP8
pub(crate) const GLOBAL_LAYERS: [usize; 4] = [5, 11, 17, 23];

pub(crate) type W = &'static [u16]; // BF16 の行優先行列 [out, in]

pub(crate) struct Experts {
    pub(crate) mx: bool, // true なら MXFP8、false なら NVFP4
    /// GGUF の量子化済み expert。w13/w2 は生のブロック列で、使う行だけ dequant する
    pub(crate) gg: Option<&'static crate::gguf::GgufExperts>,
    pub(crate) w13: &'static [u8],
    pub(crate) s13: &'static [u8],
    pub(crate) a13: &'static [f32],
    pub(crate) w2: &'static [u8],
    pub(crate) s2: &'static [u8],
    pub(crate) a2: &'static [f32],
    pub(crate) sk: Option<crate::strata::SkLayer>,          // SQ 形式なら上の欄は空で、こちらを使う
    pub(crate) tq: Option<(&'static crate::tq::Tq, usize)>, // (実験) OCTO_TQ のトレリスの expert と層の番号。量子化した expert はこちらで計算する
}

pub(crate) struct Ctrl {
    pub(crate) down: W,
    pub(crate) gain: W,
    pub(crate) forget: W,
}

pub(crate) struct Layer {
    pub(crate) global: bool,
    pub(crate) attn_query: Option<&'static [f32]>, // 1本 (SWA) か 3本 (global)
    pub(crate) mlp_query: &'static [f32],
    pub(crate) norms: [W; 3], // SWA は3つとも attn_norm
    pub(crate) wq: W,
    pub(crate) wk: W,
    pub(crate) wv: W,
    pub(crate) wo: W,
    pub(crate) wr: W,
    pub(crate) gate_attn: W,
    pub(crate) sink: W,
    pub(crate) q_clip: W,
    pub(crate) rel_clip: W,
    pub(crate) rel_proj: W,           // [EXTENT, N_REL] (距離が外側。全形式でこの並びに統一する)
    pub(crate) k_conv: Vec<[f32; 4]>, // [ch][k]、k=3 が現在のトークン
    pub(crate) v_conv: Vec<[f32; 4]>,
    pub(crate) k_dyn: Option<W>,
    pub(crate) v_dyn: Option<W>,
    pub(crate) attn_conv: Vec<[f32; 4]>,
    pub(crate) mlp_conv: Vec<[f32; 4]>,
    pub(crate) mlp_norm: W,
    pub(crate) router: W,
    pub(crate) router_bias: &'static [f32],
    pub(crate) experts: Experts,
    pub(crate) ctrl: Option<[Ctrl; 4]>,     // q, k, v, mlp
    pub(crate) msg_query: Option<Vec<f32>>, // [4, D]
    /// (SQ 形式) wq, wr, gate_attn, wk, wv, wo が Q8_ROW なら、その生のバイト列。GPU は BF16 に広げずに使う
    pub(crate) q8: [Option<&'static [u8]>; 6],
}

pub struct Model {
    pub(crate) embed: W,
    pub(crate) embed_norm: W,
    pub(crate) norm: W,
    pub(crate) unembed: W,
    /// (SQ 形式) 出力層の S6_K を並べ直したもの (Pack::s6)。GPU の T <= 8 の logits はこれで計算する
    pub(crate) unembed_s6: Option<&'static [u8]>,
    /// (GGUF) 出力層が IQ4_XS なら、そのバイト列。GPU は BF16 に広げずにこれを読む
    pub(crate) unembed_iq4xs: Option<&'static [u8]>,
    pub(crate) output_query: &'static [f32],
    pub(crate) layers: Vec<Layer>,
    /// Qwen Sparse Attention (QSA Indexer)。指定時または重みディレクトリに QSAW v1 があるときに使う
    pub(crate) qsa: Option<&'static crate::qsa::QsaIndexer>,
}

#[derive(Default, Clone)]
struct Slot {
    k: Vec<f32>, // [pos, N_KV*HD]
    v: Vec<f32>,
    hist: [Vec<[f32; 3]>; 4], // k, v, attn 出力, mlp 出力 の直前3トークン分の入力
    qsa: crate::qsa::QsaCpuLayerState,
}

pub struct State {
    pos: usize,
    slots: Vec<Slot>,
}

impl State {
    pub fn new() -> Self {
        let s = Slot { hist: [vec![[0.0; 3]; N_KV * HD], vec![[0.0; 3]; N_KV * HD], vec![[0.0; 3]; D], vec![[0.0; 3]; D]], ..Default::default() };
        Self { pos: 0, slots: vec![s; N_SLOT] }
    }
}

impl Default for State {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) fn cast<T>(b: &'static [u8]) -> &'static [T] {
    // SAFETY: u16/f32 はどのビット列も有効。整列は下で検査する
    let (pre, mid, post) = unsafe { b.align_to::<T>() };
    assert!(pre.is_empty() && post.is_empty(), "テンソルが整列していない");
    mid
}

/// GGUF の注意の行列を Q8_ROW に量子化し直す (GPU が BF16 の代わりに int8 で読む)。名前の対応は gguf_tensor と同じ
fn gguf_q8(g: &'static crate::gguf::Gguf, name: &str) -> Option<&'static [u8]> {
    let (li, tail) = name.strip_prefix("model.llm.layers.")?.split_once('.')?;
    let gn = match tail {
        "attn.wq_du.weight" => "attn_q",
        "attn.wr_du.weight" => "attn_rel",
        "attn.gate_attn.weight" => "attn_gate",
        "attn.wk_dv.weight" => "attn_k",
        "attn.wv_dv.weight" => "attn_v",
        "attn.wo_ud.weight" => "attn_output",
        _ => return None,
    };
    Some(g.q8_row(&format!("blk.{li}.{gn}.weight")))
}

/// GGUF のテンソル名は safetensors と異なるので、build() が要求する名前を対応付ける。
/// 2D テンソルは ggml の [in, out] をそのまま [out, in] として読めるが、clip/conv/router の
/// ように座標軸が入れ替わっているものだけ transpose する。
fn gguf_tensor(g: &'static crate::gguf::Gguf, name: &str, dtype: &str, shape: &[usize]) -> &'static [u8] {
    let short = name.strip_prefix("model.llm.").unwrap_or(name);
    let simple = |gn: &str| g.tensor(gn, dtype, shape);
    match short {
        "embed.weight" => simple("token_embd.weight"),
        "embed_norm.weight" => simple("token_embd_norm.weight"),
        "norm.weight" => simple("output_norm.weight"),
        "unembed.weight" => simple("output.weight"),
        "attn_res.output_query" => simple("output_res_query.weight"),
        _ if short.starts_with("attn_res.attn_queries.") => {
            let i: usize = short.rsplit('.').next().unwrap().parse().unwrap();
            // 3面 (global) か1面 (SWA) かは次の層の種類で決まる。build() が渡す shape をそのまま使う
            simple(&format!("blk.{}.attn_res_query.weight", i + 1))
        }
        _ if short.starts_with("attn_res.mlp_queries.") => {
            let i: usize = short.rsplit('.').next().unwrap().parse().unwrap();
            simple(&format!("blk.{i}.ffn_res_query.weight"))
        }
        _ if short.starts_with("layers.") => {
            let rest = short.strip_prefix("layers.").unwrap();
            let (li_s, tail) = rest.split_once('.').unwrap();
            let prefix = format!("blk.{li_s}.");
            let gn = |s: &str| format!("{prefix}{s}");
            let li: usize = li_s.parse().unwrap();
            let gl = GLOBAL_LAYERS.contains(&li);
            match tail {
                "attn_norm.weight" if !gl => simple(&gn("attn_norm.weight")),
                "q_input_norm.weight" => simple(&gn("attn_q_inp_norm.weight")),
                "k_input_norm.weight" => simple(&gn("attn_k_inp_norm.weight")),
                "v_input_norm.weight" => simple(&gn("attn_v_inp_norm.weight")),
                "attn.wq_du.weight" => simple(&gn("attn_q.weight")),
                "attn.wr_du.weight" => simple(&gn("attn_rel.weight")),
                "attn.gate_attn.weight" => simple(&gn("attn_gate.weight")),
                "attn.wk_dv.weight" => simple(&gn("attn_k.weight")),
                "attn.wv_dv.weight" => simple(&gn("attn_v.weight")),
                "attn.wo_ud.weight" => simple(&gn("attn_output.weight")),
                "attn.q_l2_clip.scale" => simple(&gn("attn_q_clip.weight")),
                "attn.rel_l2_clip.scale" => simple(&gn("attn_rel_clip.weight")),
                "attn.rel_logits_proj.proj" => simple(&gn("attn_rel_bias.weight")),
                "attn.attn_sink_proj.weight" => simple(&gn("attn_sink_proj.weight")),
                "attn.k_sconv.weight" => simple(&gn("attn_k_conv.weight")),
                "attn.v_sconv.weight" => simple(&gn("attn_v_conv.weight")),
                "attn.k_sconv.static_w" => simple(&gn("attn_k_conv.weight")),
                "attn.v_sconv.static_w" => simple(&gn("attn_v_conv.weight")),
                "attn.k_sconv.weight_proj" => simple(&gn("attn_k_conv_proj.weight")),
                "attn.v_sconv.weight_proj" => simple(&gn("attn_v_conv_proj.weight")),
                "attn_sconv.weight" => simple(&gn("attn_post_conv.weight")),
                "mlp_sconv.weight" => simple(&gn("ffn_post_conv.weight")),
                "mlp_norm.weight" => simple(&gn("ffn_norm.weight")),
                "mlp.gate.weight" => simple(&gn("ffn_gate_inp.weight")),
                "mlp.gate.bias" => simple(&gn("exp_probs_b.bias")),
                _ if tail.starts_with("controllers.") => {
                    let c = tail.strip_prefix("controllers.").unwrap().split('.').next().unwrap();
                    let c = match c {
                        "attn" => "q",
                        "mlp" => "ffn",
                        x => x,
                    };
                    if tail.ends_with("down_weight") {
                        simple(&gn(&format!("loop_{c}_ctrl_down.weight")))
                    } else if tail.ends_with("gain_weight") {
                        simple(&gn(&format!("loop_{c}_ctrl_gain.weight")))
                    } else {
                        simple(&gn(&format!("loop_{c}_ctrl_forget.weight")))
                    }
                }
                _ => panic!("GGUF に {name} の対応がない"),
            }
        }
        _ => panic!("GGUF に {name} の対応がない"),
    }
}

fn load_qsa(dir: &std::path::Path, qsa_override: Option<&std::path::Path>, cfg: crate::qsa::QsaConfig) -> Option<&'static crate::qsa::QsaIndexer> {
    if let Some(p) = qsa_override {
        let q = crate::qsa::QsaIndexer::open(p, cfg).unwrap_or_else(|e| panic!("{e}"));
        return Some(Box::leak(Box::new(q)));
    }
    if let Ok(v) = std::env::var("OCTO_QSA") {
        let trimmed = v.trim();
        if trimmed.is_empty() || matches!(trimmed, "0" | "off" | "none" | "false" | "OFF" | "NONE" | "FALSE") {
            return None;
        }
        let q = crate::qsa::QsaIndexer::open(std::path::Path::new(trimmed), cfg).unwrap_or_else(|e| panic!("{e}"));
        return Some(Box::leak(Box::new(q)));
    }
    let found = crate::qsa::find_in_dir(dir)?;
    let q = crate::qsa::QsaIndexer::open(&found, cfg).unwrap_or_else(|e| panic!("{e}"));
    Some(Box::leak(Box::new(q)))
}

impl Model {
    pub fn load(st: SafeTensors) -> Self {
        let st: &'static SafeTensors = Box::leak(Box::new(st));
        let get = |name: &str, dtype: &str, shape: &[usize]| -> &'static [u8] {
            let t = st.get(name).unwrap_or_else(|| panic!("{name} がない"));
            assert_eq!((t.dtype.as_str(), t.shape.as_slice()), (dtype, shape), "{name}");
            t.data
        };
        // moe() は分母を 2688 と決め打ちしている
        for i in 0..MXFP8_FROM {
            for w in ["w13", "w2"] {
                let d: &[f32] = cast(get(&format!("model.llm.layers.{i}.mlp.experts.{w}_weight_outer_scale_denominator"), "F32", &[1]));
                assert_eq!(d[0], 2688.0);
            }
        }
        let experts = |i: usize| {
            let e = |w: &str| format!("model.llm.layers.{i}.mlp.experts.{w}");
            let f32s = |name: &str, shape: &[usize]| -> &'static [f32] { cast(get(name, "F32", shape)) };
            if i >= MXFP8_FROM {
                Experts {
                    mx: true,
                    gg: None,
                    w13: get(&e("w13_weight"), "F8_E4M3", &[N_EXP, 2 * FF, D]),
                    s13: get(&e("w13_weight_scale"), "U8", &[N_EXP, 2 * FF, D / 32]),
                    a13: &[],
                    w2: get(&e("w2_weight"), "F8_E4M3", &[N_EXP, D, FF]),
                    s2: get(&e("w2_weight_scale"), "U8", &[N_EXP, D, FF / 32]),
                    a2: &[],
                    sk: None,
                    tq: None,
                }
            } else {
                Experts {
                    mx: false,
                    gg: None,
                    w13: get(&e("w13_weight"), "U8", &[N_EXP, 2 * FF, D / 2]),
                    s13: get(&e("w13_weight_scale"), "F8_E4M3", &[N_EXP, 2 * FF, D / 16]),
                    a13: f32s(&e("w13_weight_amax"), &[N_EXP]),
                    w2: get(&e("w2_weight"), "U8", &[N_EXP, D, FF / 2]),
                    s2: get(&e("w2_weight_scale"), "F8_E4M3", &[N_EXP, D, FF / 16]),
                    a2: f32s(&e("w2_weight_amax"), &[N_EXP]),
                    sk: None,
                    tq: None,
                }
            }
        };
        Self::build(&get, &experts, &|_| None, None, None)
    }

    /// dir の公式の重み (safetensors)、GSQ-RCO GGUF、または .strata を読む。
    /// `OCTO_QSA` が指定されていればその `QSAW` v1 を、`OCTO_QSA` 未指定なら `dir` 内の `QSAW` v1 を自動検出して読み込む (`OCTO_QSA=0` で無効化)
    pub fn open(dir: &std::path::Path) -> Self {
        Self::open_with_qsa(dir, None, crate::qsa::QsaConfig::from_env())
    }

    /// `open` に加えて QSA Indexer のパスと設定を明示指定して開く。
    /// `qsa_override` が `Some(path)` なら環境変数より優先してそのパスを読む (`None` なら `OCTO_QSA` 環境変数 → `dir` 自動検出の順)。
    pub fn open_with_qsa(dir: &std::path::Path, qsa_override: Option<&std::path::Path>, qsa_cfg: crate::qsa::QsaConfig) -> Self {
        let mut m = Self::open_weights(dir);
        m.qsa = load_qsa(dir, qsa_override, qsa_cfg);
        m
    }

    pub fn qsa(&self) -> Option<&'static crate::qsa::QsaIndexer> {
        self.qsa
    }

    fn open_weights(dir: &std::path::Path) -> Self {
        let st = dir.join("model-00001-of-00001.safetensors");
        if st.exists() {
            return Self::load(SafeTensors::open(st).expect("重みを開けない"));
        }
        if let Some(path) = std::fs::read_dir(dir)
            .expect("重みのディレクトリを読めない")
            .filter_map(|e| Some(e.ok()?.path()))
            .find(|p| p.extension().is_some_and(|x| x == "gguf") && !p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("dspark-")))
        {
            let g: &'static crate::gguf::Gguf = Box::leak(Box::new(crate::gguf::Gguf::open(&path).unwrap_or_else(|e| panic!("{e}"))));
            let mut m = Self::build(
                &|name, dtype, shape| gguf_tensor(g, name, dtype, shape),
                &|i| g.experts(i),
                &|name| gguf_q8(g, name),
                None,
                Some(&|j| cast(g.tensor(&format!("blk.{}.loop_msg_query.weight", CORE.0 + j), "F32", &[4, D]))),
            );
            let (out, ty) = g.raw("output.weight", &[201024, D]);
            m.unembed_iq4xs = (ty == 23).then_some(out);
            return m;
        }
        let pack = std::fs::read_dir(dir)
            .expect("重みのディレクトリを読めない")
            .filter_map(|e| Some(e.ok()?.path()))
            .find(|p| p.extension().is_some_and(|x| x == "strata"))
            .unwrap_or_else(|| panic!("{} に safetensors も .gguf も .strata もない", dir.display()));
        let pack = crate::strata::Pack::open(&pack).unwrap_or_else(|e| panic!("{e}"));
        let pack: &'static crate::strata::Pack = Box::leak(Box::new(pack));
        let mut m = Self::build(
            &|name, dtype, shape| pack.tensor(name, dtype, shape),
            &|i| pack.experts(i),
            &|name| pack.q8(name),
            pack.s6("model.llm.unembed.weight"),
            None,
        );
        // 同じディレクトリに experts.tq があれば、そこにある expert はトレリスの重みで計算する
        let tq_path = dir.join("experts.tq");
        let tq = tq_path.exists().then(|| &*Box::leak(Box::new(crate::tq::Tq::open(&tq_path).unwrap_or_else(|e| panic!("{e}")))));
        for (il, l) in m.layers.iter_mut().enumerate() {
            l.experts.tq = tq.map(|t| (t, il));
            let sk = l.experts.sk.as_ref().unwrap();
            for ex in 0..N_EXP {
                let has = [0, 1].map(|w| tq.is_some_and(|t| t.mat(il, ex, w).is_some()));
                assert!(has[0] == has[1], "experts.tq の層 {il} expert {ex} が gate/up と down の片方だけ");
                assert!(has[0] || sk.has_body(ex), "層 {il} expert {ex} の重みが .strata にも experts.tq にもない");
            }
        }
        m
    }

    fn build(
        get: &dyn Fn(&str, &str, &[usize]) -> &'static [u8],
        experts: &dyn Fn(usize) -> Experts,
        q8: &dyn Fn(&str) -> Option<&'static [u8]>,
        unembed_s6: Option<&'static [u8]>,
        // GGUF は loop_msg_query.weight を 1 テンソル [4, D] で持つ。None なら safetensors の
        // middle_cycle_cross_pass_queries から組み立てる
        loop_msg: Option<&dyn Fn(usize) -> &'static [f32]>,
    ) -> Self {
        let bf = |name: &str, shape: &[usize]| -> W { cast(get(name, "BF16", shape)) };
        let f32s = |name: &str, shape: &[usize]| -> &'static [f32] { cast(get(name, "F32", shape)) };
        let bf_f32 = |name: &str, shape: &[usize]| -> Vec<f32> { bf(name, shape).iter().map(|&x| bf16(x)).collect() };
        let conv = |name: &str, ch: usize| -> Vec<[f32; 4]> { bf_f32(name, &[ch, 1, 4]).chunks(4).map(|c| c.try_into().unwrap()).collect() };
        // static_w は [lag, ch] で lag=0 が現在のトークン
        let static_conv = |name: &str, ch: usize| -> Vec<[f32; 4]> {
            let w = bf_f32(name, &[4, ch]);
            (0..ch).map(|c| [w[3 * ch + c], w[2 * ch + c], w[ch + c], w[c]]).collect()
        };
        let (q, kvq): (&[f32], &[f32]) = if loop_msg.is_some() {
            (&[], &[])
        } else {
            (f32s("model.llm.middle_cycle_cross_pass_queries", &[24, D]), f32s("model.llm.middle_cycle_cross_pass_kv_queries", &[24, D]))
        };

        let layers = (0..N_LAYER)
            .map(|i| {
                let p = format!("model.llm.layers.{i}.");
                let global = GLOBAL_LAYERS.contains(&i);
                let n = |s: &str| format!("{p}{s}");
                let in_core = (CORE.0..CORE.1).contains(&i);
                let ctrl = |c: &str| Ctrl {
                    down: bf(&n(&format!("controllers.{c}.down_weight")), &[RANK, 2 * D]),
                    gain: bf(&n(&format!("controllers.{c}.gain_weight")), &[D, RANK]),
                    forget: bf(&n(&format!("controllers.{c}.forget_weight")), &[D, RANK]),
                };
                let norms = if global {
                    [bf(&n("q_input_norm.weight"), &[D]), bf(&n("k_input_norm.weight"), &[D]), bf(&n("v_input_norm.weight"), &[D])]
                } else {
                    let w = bf(&n("attn_norm.weight"), &[D]);
                    [w, w, w]
                };
                let (k_conv, v_conv, k_dyn, v_dyn) = if global {
                    (
                        static_conv(&n("attn.k_sconv.static_w"), N_KV * HD),
                        static_conv(&n("attn.v_sconv.static_w"), N_KV * HD),
                        Some(bf(&n("attn.k_sconv.weight_proj"), &[4 * N_KV, D])),
                        Some(bf(&n("attn.v_sconv.weight_proj"), &[4 * N_KV, D])),
                    )
                } else {
                    (conv(&n("attn.k_sconv.weight"), N_KV * HD), conv(&n("attn.v_sconv.weight"), N_KV * HD), None, None)
                };
                // GGUF は元から距離が外側。safetensors / strata は [N_REL][EXTENT] なので並べ直す
                let rp = bf(&n("attn.rel_logits_proj.proj"), &[N_REL, EXTENT]);
                let rp = if loop_msg.is_some() { rp } else { rel_distance_major(rp) };
                Layer {
                    global,
                    attn_query: (i > 0).then(|| {
                        let name = format!("model.llm.attn_res.attn_queries.{}", i - 1);
                        if global { f32s(&name, &[3, D]) } else { f32s(&name, &[D]) }
                    }),
                    mlp_query: f32s(&format!("model.llm.attn_res.mlp_queries.{i}"), &[D]),
                    norms,
                    wq: bf(&n("attn.wq_du.weight"), &[N_HEAD * HD, D]),
                    wk: bf(&n("attn.wk_dv.weight"), &[N_KV * HD, D]),
                    wv: bf(&n("attn.wv_dv.weight"), &[N_KV * HD, D]),
                    wo: bf(&n("attn.wo_ud.weight"), &[D, N_HEAD * HD]),
                    wr: bf(&n("attn.wr_du.weight"), &[N_REL * N_HEAD, D]),
                    gate_attn: bf(&n("attn.gate_attn.weight"), &[N_HEAD * HD, D]),
                    sink: bf(&n("attn.attn_sink_proj.weight"), &[N_HEAD, D]),
                    q8: ["attn.wq_du.weight", "attn.wr_du.weight", "attn.gate_attn.weight", "attn.wk_dv.weight", "attn.wv_dv.weight", "attn.wo_ud.weight"]
                        .map(|s| q8(&n(s))),
                    q_clip: bf(&n("attn.q_l2_clip.scale"), &[N_HEAD, HD]),
                    rel_clip: bf(&n("attn.rel_l2_clip.scale"), &[N_HEAD, N_REL]),
                    rel_proj: rp,
                    k_conv,
                    v_conv,
                    k_dyn,
                    v_dyn,
                    attn_conv: conv(&n("attn_sconv.weight"), D),
                    mlp_conv: conv(&n("mlp_sconv.weight"), D),
                    mlp_norm: bf(&n("mlp_norm.weight"), &[D]),
                    router: bf(&n("mlp.gate.weight"), &[N_EXP, D]),
                    router_bias: f32s(&n("mlp.gate.bias"), &[N_EXP]),
                    experts: experts(i),
                    ctrl: in_core.then(|| [ctrl("attn"), ctrl("k"), ctrl("v"), ctrl("mlp")]),
                    msg_query: in_core.then(|| match loop_msg {
                        Some(f) => f(i - CORE.0).to_vec(),
                        None => {
                            let j = i - CORE.0;
                            [&q[2 * j * D..], &kvq[2 * j * D..], &kvq[(2 * j + 1) * D..], &q[(2 * j + 1) * D..]]
                                .iter()
                                .flat_map(|r| r[..D].iter().copied())
                                .collect()
                        }
                    }),
                }
            })
            .collect();
        Self {
            embed: bf("model.llm.embed.weight", &[201024, D]),
            embed_norm: bf("model.llm.embed_norm.weight", &[D]),
            norm: bf("model.llm.norm.weight", &[D]),
            unembed: bf("model.llm.unembed.weight", &[201024, D]),
            unembed_s6,
            unembed_iq4xs: None,
            output_query: f32s("model.llm.attn_res.output_query", &[D]),
            layers,
            qsa: None,
        }
    }

    /// 1トークンを処理して、語彙の logits を返す。
    pub fn forward(&self, st: &mut State, token: u32) -> Vec<f32> {
        let pos = st.pos;
        let mut x = bf_row(self.embed, token as usize, D);
        rmsnorm(&mut x, Some(self.embed_norm));
        let mut blocks: Vec<Vec<f32>> = vec![];
        for il in 0..CORE.0 {
            x = self.layer(il, il, il, &mut st.slots[il], pos, x, &mut blocks, None);
            trace(il, &x);
        }
        let prelude = x.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..PASSES {
            let mut bank = vec![];
            if pass > 0 {
                bank = blocks[prelude_blocks.len() + 1..].to_vec();
                bank.push(std::mem::replace(&mut x, prelude.clone()));
                blocks = prelude_blocks.clone();
            }
            for ip in CORE.0..CORE.1 {
                let slot = if pass == 0 { ip } else { N_LAYER + (pass - 1) * (CORE.1 - CORE.0) + ip - CORE.0 };
                let msgs = (pass > 0).then(|| mix(&bank, self.layers[ip].msg_query.as_ref().unwrap()));
                x = self.layer(ip, ip, slot, &mut st.slots[slot], pos, x, &mut blocks, msgs.as_deref());
                trace(slot, &x);
            }
        }
        for il in CORE.1..N_LAYER {
            x = self.layer(il, il, il, &mut st.slots[il], pos, x, &mut blocks, None);
            trace(il, &x);
        }
        blocks.push(x);
        let mut h = mix(&blocks, self.output_query).pop().unwrap();
        rmsnorm(&mut h, Some(self.norm));
        let mut logits = vec![0.0; VOCAB];
        matvec(self.unembed, &h, &mut logits);
        for l in &mut logits {
            *l = SOFTCAP * (*l / SOFTCAP).tanh();
        }
        st.pos += 1;
        logits
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        il: usize,
        ip: usize,
        slot_idx: usize,
        slot: &mut Slot,
        pos: usize,
        cur: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        msgs: Option<&[Vec<f32>]>,
    ) -> Vec<f32> {
        let l = &self.layers[il];
        let mut inputs = [cur.clone(), cur.clone(), cur.clone()];
        if let Some(q) = l.attn_query {
            let mut states = blocks.clone();
            states.push(cur.clone());
            let mixed = mix(&states, q);
            for (j, inp) in inputs.iter_mut().enumerate() {
                *inp = mixed[if l.global { j } else { 0 }].clone();
            }
        }
        if let Some(m) = msgs {
            let c = l.ctrl.as_ref().unwrap();
            for j in 0..3 {
                inputs[j] = control(&inputs[j], &m[j], &c[j]);
            }
        }
        for (inp, w) in inputs.iter_mut().zip(l.norms) {
            rmsnorm(inp, Some(w));
        }
        let [xq, xk, xv] = &inputs;

        let mut q = mv(l.wq, xq);
        let mut r = mv(l.wr, xq);
        let gate = mv(l.gate_attn, xq);
        let sinks = mv(l.sink, xq);
        let k = mv(l.wk, xk);
        let v = mv(l.wv, xv);
        let mut k = convolve(&k, &l.k_conv, l.k_dyn.map(|w| mv(w, xk)).as_deref(), &mut slot.hist[0]);
        let mut v = convolve(&v, &l.v_conv, l.v_dyn.map(|w| mv(w, xv)).as_deref(), &mut slot.hist[1]);
        let qc = bf_vec(l.q_clip);
        let rc = bf_vec(l.rel_clip);
        for h in 0..N_HEAD {
            clip(&mut q[h * HD..][..HD], Some(&qc[h * HD..][..HD]), QK_CLIP);
            clip(&mut r[h * N_REL..][..N_REL], Some(&rc[h * N_REL..][..N_REL]), REL_CLIP);
        }
        for h in 0..N_KV {
            clip(&mut k[h * HD..][..HD], None, QK_CLIP);
            rmsnorm(&mut v[h * HD..][..HD], None);
        }
        if l.global {
            let tau = 1.0 + 0.1 * ((pos as f32 + 1.0) / 8192.0).max(1.0).ln();
            q.iter_mut().chain(r.iter_mut()).for_each(|x| *x *= tau);
        }
        // GPU の KV キャッシュと同じ丸めを CPU 参照にもかけて差を切り分ける (OCTO_CPU_KV_F16 / OCTO_CPU_KV_BF16)
        if KV_F16.0 {
            k.iter_mut().for_each(|x| *x = round_f16(*x));
        }
        if KV_F16.1 {
            v.iter_mut().for_each(|x| *x = round_f16(*x));
        }
        if KV_BF16.0 {
            k.iter_mut().for_each(|x| *x = round_bf16(*x));
        }
        if KV_BF16.1 {
            v.iter_mut().for_each(|x| *x = round_bf16(*x));
        }
        slot.k.extend_from_slice(&k);
        slot.v.extend_from_slice(&v);

        let n = pos + 1;
        let first = if l.global { 0 } else { n.saturating_sub(EXTENT) };
        let qsa_positions: Option<Vec<usize>> = if l.global
            && let Some(qsa) = self.qsa
            && let Some(fidx) = qsa.full_idx(slot_idx)
        {
            qsa.update_k_cpu(fidx, &mut slot.qsa, pos, xk);
            qsa.select_blocks_cpu(fidx, &slot.qsa, pos, xq).map(|blks| {
                let n_full_blk = n / qsa.blk_sz;
                let mut js = Vec::with_capacity(blks.len() * qsa.blk_sz + (n - n_full_blk * qsa.blk_sz));
                for b in blks {
                    for sub in 0..qsa.blk_sz {
                        js.push(b * qsa.blk_sz + sub);
                    }
                }
                for j in n_full_blk * qsa.blk_sz..n {
                    js.push(j);
                }
                js
            })
        } else {
            None
        };
        let rel_proj = bf_vec(l.rel_proj);
        let scale = 1.0 / (HD as f32).sqrt();
        let mut o = vec![0.0; N_HEAD * HD];
        crate::pool::chunks_mut(&mut o, HD, |h, oh| {
            let qh = &q[h * HD..][..HD];
            let rh = &r[h * N_REL..][..N_REL];
            let kvh = h / (N_HEAD / N_KV);
            // 距離 d の相対位置バイアス。d >= EXTENT は 0
            // GGUF の attn_rel_bias.weight は [N_REL, EXTENT] (ne0=N_REL) なので d が外側
            let rel: Vec<f32> = (0..EXTENT).map(|d| (0..N_REL).map(|i| rh[i] * rel_proj[d * N_REL + i]).sum()).collect();
            let dense_js;
            let js: &[usize] = match &qsa_positions {
                Some(v) => v,
                None => {
                    dense_js = (first..n).collect::<Vec<_>>();
                    &dense_js
                }
            };
            let s: Vec<f32> = js
                .iter()
                .map(|&j| {
                    let kj = &slot.k[(j * N_KV + kvh) * HD..][..HD];
                    let d = pos - j;
                    dot(qh, kj) * scale + if d < EXTENT { rel[d] } else { 0.0 }
                })
                .collect();
            // sink のロジットは sinks[h]、値はゼロベクトル
            let m = s.iter().copied().fold(sinks[h], f32::max);
            let mut denom = (sinks[h] - m).exp();
            for (&j, &sj) in js.iter().zip(&s) {
                let p = (sj - m).exp();
                denom += p;
                let vj = &slot.v[(j * N_KV + kvh) * HD..][..HD];
                oh.iter_mut().zip(vj).for_each(|(o, v)| *o += p * v);
            }
            oh.iter_mut().for_each(|o| *o /= denom);
        });
        o.iter_mut().zip(&gate).for_each(|(o, g)| *o *= sigmoid(*g));
        let a = convolve(&mv(l.wo, &o), &l.attn_conv, None, &mut slot.hist[2]);

        // ブロックの先頭層は残差を引き継がず、入力をブロック列に積む
        let cur = if ip.is_multiple_of(BLOCK) {
            blocks.push(cur);
            a
        } else {
            add(&cur, &a)
        };

        let mut states = blocks.clone();
        states.push(cur.clone());
        let mut h = mix(&states, l.mlp_query).pop().unwrap();
        if let Some(m) = msgs {
            h = control(&h, &m[3], &l.ctrl.as_ref().unwrap()[3]);
        }
        rmsnorm(&mut h, Some(l.mlp_norm));
        if DUMP.is_some() {
            let (sel, wts) = self.route(l, &h);
            dump(il, &h, &sel, &wts);
        }
        let m = convolve(&self.moe(l, &h), &l.mlp_conv, None, &mut slot.hist[3]);
        add(&cur, &m)
    }

    /// ルーター: 上位8個の expert と、正規化して route_scale を掛けた重み
    pub(crate) fn route(&self, l: &Layer, x: &[f32]) -> ([usize; TOP_K], [f32; TOP_K]) {
        let p: Vec<f32> = mv(l.router, x).iter().map(|&z| sigmoid(z)).collect();
        let mut idx: Vec<usize> = (0..N_EXP).collect();
        idx.sort_by(|&a, &b| (p[b] + l.router_bias[b]).total_cmp(&(p[a] + l.router_bias[a])));
        let sel: [usize; TOP_K] = idx[..TOP_K].try_into().unwrap();
        let sum: f32 = sel.iter().map(|&e| p[e]).sum::<f32>() + 1e-20;

        // OCTO_ROUTE_TAIL_SKIP (opt-in, default off): Strata 0.2.23 の route tail skip —
        // rank >= first_rank (1-based; 7 = ranks 7,8) の sigmoid share (p / sum of 8) が
        // 0.05 以下なら drop（weight=0）し、残りは route_scale へ re-normalize。
        let tail = std::env::var("OCTO_ROUTE_TAIL_SKIP").ok();
        if let Some(v) = tail {
            let rank = v.parse::<usize>().ok().unwrap_or(0);
            if rank == 0 || rank > TOP_K {
                return (sel, sel.map(|e| p[e] / sum * ROUTE_SCALE));
            }
            let mut wts = [0.0f32; TOP_K];
            let mut kept = [0usize; TOP_K];
            let mut cum = 0.0f32;
            for (i, &e) in sel.iter().enumerate() {
                let rank_pos = i + 1;
                let share = p[e] / sum;
                if rank_pos >= rank && share <= 0.05 && cum + share <= 0.08 {
                    cum += share;
                    kept[i] = 0;
                    wts[i] = 0.0;
                } else {
                    kept[i] = e;
                    wts[i] = p[e] / sum * ROUTE_SCALE;
                }
            }
            let kept_sum: f32 = wts.iter().sum::<f32>() + 1e-20;
            for w in wts.iter_mut() {
                if *w > 0.0 {
                    *w = *w / kept_sum * ROUTE_SCALE;
                }
            }
            return (kept, wts);
        }

        (sel, sel.map(|e| p[e] / sum * ROUTE_SCALE))
    }

    pub(crate) fn moe(&self, l: &Layer, x: &[f32]) -> Vec<f32> {
        let (sel, wts) = self.route(l, x);
        self.moe_some(l, x, &sel, &wts)
    }

    /// 1トークンの MoE のうち、expert sel (重み wts、route_scale 込み) の分の和
    pub(crate) fn moe_some(&self, l: &Layer, x: &[f32], sel: &[usize], wts: &[f32]) -> Vec<f32> {
        let keep: Vec<usize> = (0..sel.len()).filter(|&k| wts[k] > 0.0).collect();
        let sel: Vec<usize> = keep.iter().map(|&k| sel[k]).collect();
        let wts: Vec<f32> = keep.iter().map(|&k| wts[k]).collect();
        let n = keep.len();
        let e = &l.experts;
        let tq = |ex: usize, m: usize| e.tq.and_then(|(t, il)| t.mat(il, ex, m));
        let xr = e.tq.map(|(t, _)| t.rotate(x));
        // 選ばれた expert の行をまとめて分割し、全スレッドに配る
        let mut gu = vec![0.0; n * 2 * FF];
        crate::pool::chunks_mut(&mut gu, 64, |c, o| {
            for (i, o) in o.iter_mut().enumerate() {
                let r = c * 64 + i;
                let ex = sel[r / (2 * FF)];
                *o = match tq(ex, 0) {
                    Some(m) => m.dot(r % (2 * FF), xr.as_deref().unwrap()),
                    None => e.up(ex, r % (2 * FF), x),
                };
            }
        });
        let mut act = vec![0.0; n * FF];
        if e.gg.is_some() {
            // GGUF の gate_up は前半 FF 行が gate、後半 FF 行が up
            crate::pool::chunks_mut(&mut act, FF, |k, o| o.copy_from_slice(&situ_split(&gu[k * 2 * FF..][..2 * FF])));
        } else {
            crate::pool::chunks_mut(&mut act, 256, |c, o| o.copy_from_slice(&situ_pairs(&gu[c * 512..][..2 * o.len()])));
        }
        let ar: Vec<Option<Vec<f32>>> = (0..n).map(|k| tq(sel[k], 1).map(|_| e.tq.unwrap().0.rotate(&act[k * FF..][..FF]))).collect();
        let mut y = vec![0.0; D];
        crate::pool::chunks_mut(&mut y, 64, |c, o| {
            for (i, o) in o.iter_mut().enumerate() {
                let row = c * 64 + i;
                *o = (0..n)
                    .map(|k| match tq(sel[k], 1) {
                        Some(m) => m.dot(row, ar[k].as_deref().unwrap()),
                        None => e.down(sel[k], row, &act[k * FF..][..FF]),
                    } * wts[k])
                    .sum();
            }
        });
        y
    }

    /// T トークンぶんの MoE のうち、mine(expert) が真の expert の分。expert ごとに割り当てられたトークンをまとめ、
    /// 重みの行を読むあいだに全トークンへ掛ける。割り当て a = トークン * 8 + k の expert は ids[a]、重みは wts[a]
    /// (route_scale 込み)。ルーティングは GPU が求めたものを受け取り、GPU と CPU で expert の分担が食い違わないようにする。
    pub(crate) fn moe_batch(&self, l: &Layer, xs: &[f32], ids: &[i32], wts: &[f32], mine: impl Fn(usize) -> bool) -> Vec<f32> {
        let t = xs.len() / D;
        let e = &l.experts;
        let mut lists = vec![vec![]; N_EXP];
        for (a, &ex) in ids.iter().enumerate() {
            if wts[a] > 0.0 && mine(ex as usize) {
                lists[ex as usize].push(a);
            }
        }
        let used: Vec<usize> = (0..N_EXP).filter(|&ex| !lists[ex].is_empty()).collect();
        let n_assign = t * TOP_K;

        let mut gu = vec![0.0; n_assign * 2 * FF];
        let out = Shared(gu.as_mut_ptr());
        let chunks = 2 * FF / 64;
        crate::pool::run(used.len() * chunks, &|task| {
            let ex = used[task / chunks];
            let r0 = (task % chunks) * 64;
            block_gemm(
                e,
                e.w13,
                e.s13,
                ex * 2 * FF + r0,
                D,
                lists[ex].as_slice(),
                |a| &xs[a / TOP_K * D..][..D],
                |a, r, v| {
                    // SAFETY: (expert, 行) ごとに書く場所は重ならない
                    unsafe { *out.at(a * 2 * FF + r0 + r) = v * e.g13(ex) };
                },
            );
        });
        let mut act = vec![0.0; n_assign * FF];
        if e.gg.is_some() {
            crate::pool::chunks_mut(&mut act, FF, |a, o| o.copy_from_slice(&situ_split(&gu[a * 2 * FF..][..2 * FF])));
        } else {
            crate::pool::chunks_mut(&mut act, FF, |a, o| o.copy_from_slice(&situ_pairs(&gu[a * 2 * FF..][..2 * FF])));
        }

        let mut yd = vec![0.0; n_assign * D];
        let out = Shared(yd.as_mut_ptr());
        let chunks = D / 64;
        crate::pool::run(used.len() * chunks, &|task| {
            let ex = used[task / chunks];
            let r0 = (task % chunks) * 64;
            block_gemm(
                e,
                e.w2,
                e.s2,
                ex * D + r0,
                FF,
                lists[ex].as_slice(),
                |a| &act[a * FF..][..FF],
                |a, r, v| {
                    // SAFETY: 同上
                    unsafe { *out.at(a * D + r0 + r) = v * e.g2(ex) * wts[a] };
                },
            );
        });
        let mut y = vec![0.0; t * D];
        crate::pool::chunks_mut(&mut y, D, |tok, o| {
            for k in 0..TOP_K {
                o.iter_mut().zip(&yd[(tok * TOP_K + k) * D..][..D]).for_each(|(o, v)| *o += v);
            }
        });
        y
    }
}

/// expert の重みの 64 行 (row0 から) と、list の各割り当ての入力 x(a) (長さ k) の積を out(a, 行, 値) に渡す。
/// 64 行を f32 に展開し、列を KB ずつに区切って 2行 x 4トークン (または OCTO_DOT_X4 設定時は 4行 x 4トークン) の組で積和する。
/// 4トークン分の x の区間 (4 x KB x 4 バイト) が L1 に残り、重みの行は L2 から読む。
fn block_gemm<'a>(
    e: &Experts,
    w: &[u8],
    s: &[u8],
    row0: usize,
    k: usize,
    list: &[usize],
    x: impl Fn(usize) -> &'a [f32],
    mut out: impl FnMut(usize, usize, f32),
) {
    const ROWS: usize = 64;
    const KB: usize = 1152;
    // 割り当てが少ない (検証の小さいバッチ) と、行を f32 に展開する手間のほうが重いので、量子化のまま内積をとる
    if list.len() < 8 {
        for r in 0..ROWS {
            for &a in list {
                out(a, r, e.dot(w, s, row0 + r, x(a)));
            }
        }
        return;
    }
    let mut wb = vec![0.0; ROWS * k];
    for (r, o) in wb.chunks_mut(k).enumerate() {
        e.dequant(w, s, row0 + r, o);
    }
    // 4 の倍数になるよう最後の割り当てを繰り返す (余りの結果は捨てる)
    let mut l4 = list.to_vec();
    while !l4.len().is_multiple_of(4) {
        l4.push(*list.last().unwrap());
    }
    let n4 = l4.len();
    let mut acc = vec![0.0; ROWS * n4];
    // 4-row CPU expert (STRATA_DOT_X4 相当, OCTO_DOT_X4) — 8 以上の割り当て で 4 行 × 4 トークン の組で積和。
    let use_x4 = std::env::var_os("OCTO_DOT_X4").is_some();
    for kb in (0..k).step_by(KB) {
        let kl = KB.min(k - kb);
        for (g, tg) in l4.chunks(4).enumerate() {
            let xs = [0, 1, 2, 3].map(|j| &x(tg[j])[kb..kb + kl]);
            if use_x4 {
                for r in (0..ROWS).step_by(4) {
                    let w0 = &wb[r * k + kb..][..kl];
                    let w1 = &wb[(r + 1) * k + kb..][..kl];
                    let w2 = &wb[(r + 2) * k + kb..][..kl];
                    let w3 = &wb[(r + 3) * k + kb..][..kl];
                    let v = dot_4x4([w0, w1, w2, w3], xs);
                    for j in 0..4 {
                        for r_ in 0..4 {
                            acc[(r + r_) * n4 + g * 4 + j] += v[r_][j];
                        }
                    }
                }
            } else {
                for r in (0..ROWS).step_by(2) {
                    let v = dot_2x4([&wb[r * k + kb..][..kl], &wb[(r + 1) * k + kb..][..kl]], xs);
                    for j in 0..4 {
                        acc[r * n4 + g * 4 + j] += v[0][j];
                        acc[(r + 1) * n4 + g * 4 + j] += v[1][j];
                    }
                }
            }
        }
    }
    for r in 0..ROWS {
        for (j, &a) in list.iter().enumerate() {
            out(a, r, acc[r * n4 + j]);
        }
    }
}

/// スレッド間で、重ならない場所に書くためのポインタ
struct Shared(*mut f32);
unsafe impl Sync for Shared {}
impl Shared {
    fn at(&self, i: usize) -> *mut f32 {
        // SAFETY: 呼び出し側が範囲内を指定する
        unsafe { self.0.add(i) }
    }
}

/// gate と up が交互に並ぶ列に SITU をかける (strata / mxfp8 / nvfp4)
fn situ_pairs(gu: &[f32]) -> Vec<f32> {
    gu.chunks(2).map(|c| situ(c[0], c[1])).collect()
}

/// gate が前半、up が後半に並ぶ列に SITU をかける (GGUF)
fn situ_split(gu: &[f32]) -> Vec<f32> {
    let (g, u) = gu.split_at(gu.len() / 2);
    g.iter().zip(u).map(|(&g, &u)| situ(g, u)).collect()
}

/// situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
fn situ(g: f32, u: f32) -> f32 {
    SITU_BETA * (g / SITU_BETA).tanh() * sigmoid(g) * SITU_LINEAR * (u / SITU_LINEAR).tanh()
}

fn bf16(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// [N_REL][EXTENT] の BF16 行列を [EXTENT][N_REL] に並べ直す
fn rel_distance_major(w: W) -> W {
    assert_eq!(w.len(), N_REL * EXTENT);
    let mut out = vec![0u16; w.len()];
    for (d, row) in out.as_chunks_mut::<N_REL>().0.iter_mut().enumerate() {
        for (i, o) in row.iter_mut().enumerate() {
            *o = w[i * EXTENT + d];
        }
    }
    Box::leak(out.into_boxed_slice())
}

pub(crate) fn bf_vec(w: W) -> Vec<f32> {
    w.iter().map(|&x| bf16(x)).collect()
}

pub(crate) fn bf_row(w: W, row: usize, n: usize) -> Vec<f32> {
    bf_vec(&w[row * n..][..n])
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn matvec(w: W, x: &[f32], out: &mut [f32]) {
    let n = x.len();
    crate::pool::chunks_mut(out, 64, |c, o| {
        for (i, o) in o.iter_mut().enumerate() {
            *o = dot_bf16(&w[(c * 64 + i) * n..][..n], x);
        }
    });
}

fn mv(w: W, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; w.len() / x.len()];
    matvec(w, x, &mut out);
    out
}

impl Experts {
    /// gate/up と down の大域スケール。MXFP8 は 1
    fn g13(&self, ex: usize) -> f32 {
        if self.mx || self.gg.is_some() { 1.0 } else { self.a13[ex] / 2688.0 }
    }

    fn g2(&self, ex: usize) -> f32 {
        if self.mx || self.gg.is_some() { 1.0 } else { self.a2[ex] / 2688.0 }
    }

    /// expert ex の gate/up の行 r と x の内積
    fn up(&self, ex: usize, r: usize, x: &[f32]) -> f32 {
        if let Some(g) = self.gg {
            return g.up(ex, r, x);
        }
        match &self.sk {
            Some(s) => s.up(ex, r, x),
            None => self.dot(self.w13, self.s13, ex * 2 * FF + r, x) * self.g13(ex),
        }
    }

    /// expert ex の down の行 r と活性の内積
    fn down(&self, ex: usize, r: usize, act: &[f32]) -> f32 {
        if let Some(g) = self.gg {
            return g.down(ex, r, act);
        }
        match &self.sk {
            Some(s) => s.down(ex, r, act),
            None => self.dot(self.w2, self.s2, ex * D + r, act) * self.g2(ex),
        }
    }

    /// 行 row を f32 に展開する。NVFP4 は amax の大域スケールを掛ける前の値
    fn dequant(&self, w: &[u8], s: &[u8], row: usize, out: &mut [f32]) {
        let n = out.len();
        if let Some(g) = self.gg {
            if n == D {
                let ex = row / (2 * FF);
                g.dequant13(ex, row % (2 * FF), out);
            } else {
                let ex = row / D;
                g.dequant2(ex, row % D, out);
            }
            return;
        }
        if self.mx {
            dequant_mxfp8(&w[row * n..][..n], &s[row * n / 32..][..n / 32], out)
        } else {
            crate::nvfp4::dequant_row(&w[row * n / 2..][..n / 2], &s[row * n / 16..][..n / 16], 1.0, out)
        }
    }

    /// 行 row と x の内積。NVFP4 は amax の大域スケールを掛ける前の値を返す。
    fn dot(&self, w: &[u8], s: &[u8], row: usize, x: &[f32]) -> f32 {
        let n = x.len();
        if self.gg.is_some() {
            let mut v = vec![0.0; n];
            self.dequant(w, s, row, &mut v);
            return v.iter().zip(x).map(|(v, x)| v * x).sum();
        }
        if self.mx {
            dot_mxfp8(&w[row * n..][..n], &s[row * n / 32..][..n / 32], x)
        } else {
            dot_nvfp4(&w[row * n / 2..][..n / 2], &s[row * n / 16..][..n / 16], x)
        }
    }
}

pub(crate) fn rmsnorm(x: &mut [f32], w: Option<W>) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let k = 1.0 / (ms + EPS).sqrt();
    match w {
        Some(w) => x.iter_mut().zip(w).for_each(|(x, &w)| *x *= k * bf16(w)),
        None => x.iter_mut().for_each(|x| *x *= k),
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

/// 行の L2 ノルムを threshold 以下に縮める。scale があれば先に掛ける。
fn clip(x: &mut [f32], scale: Option<&[f32]>, threshold: f32) {
    if let Some(s) = scale {
        x.iter_mut().zip(s).for_each(|(x, s)| *x *= s);
    }
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt() + 1e-6;
    let f = (threshold / norm).clamp(0.0, 1.0);
    x.iter_mut().for_each(|v| *v *= f);
}

/// 深さ方向の注意。各状態を RMS 正規化し、query ごとに softmax で重み付けした和を返す。
fn mix(states: &[Vec<f32>], queries: &[f32]) -> Vec<Vec<f32>> {
    let normed: Vec<Vec<f32>> = states
        .iter()
        .map(|s| {
            let mut s = s.clone();
            rmsnorm(&mut s, None);
            s
        })
        .collect();
    let scale = 1.0 / (D as f32).sqrt();
    queries
        .chunks(D)
        .map(|q| {
            let sc: Vec<f32> = normed.iter().map(|s| dot(s, q) * scale).collect();
            let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
            let z: f32 = e.iter().sum();
            let mut out = vec![0.0; D];
            for (s, p) in normed.iter().zip(&e) {
                out.iter_mut().zip(s).for_each(|(o, s)| *o += p / z * s);
            }
            out
        })
        .collect()
}

/// 因果的な短い畳み込みと残差。dynamic はヘッドごとの入力依存タップ [head][lag]。
fn convolve(cur: &[f32], w: &[[f32; 4]], dynamic: Option<&[f32]>, hist: &mut [[f32; 3]]) -> Vec<f32> {
    let heads = dynamic.map_or(1, |d| d.len() / 4);
    let ch_per_head = cur.len() / heads;
    let k = if dynamic.is_some() { 9.0f32 } else { 5.0 };
    let out = cur
        .iter()
        .enumerate()
        .map(|(c, &x)| {
            let h = &hist[c];
            let win = [h[0], h[1], h[2], x]; // t-3, t-2, t-1, t
            let mut o: f32 = (0..4).map(|i| w[c][i] * win[i]).sum();
            if let Some(d) = dynamic {
                let head = c / ch_per_head;
                o += (0..4).map(|lag| d[head * 4 + lag] * win[3 - lag]).sum::<f32>();
            }
            (x + o) / k.sqrt()
        })
        .collect();
    for (h, &x) in hist.iter_mut().zip(cur) {
        *h = [h[1], h[2], x];
    }
    out
}

/// ループの2周目以降で、前の周からのメッセージを入力に混ぜる。
fn control(cur: &[f32], msg: &[f32], c: &Ctrl) -> Vec<f32> {
    // llama.cpp は cur と message を繋いだ [2D] をまとめて RMS 正規化する
    let mut a = cur.to_vec();
    a.extend_from_slice(msg);
    rmsnorm(&mut a, None);
    let g = mv(c.down, &a);
    let gain = mv(c.gain, &g);
    let forget = mv(c.forget, &g);
    (0..D).map(|i| cur[i] - forget[i].tanh() * cur[i] + gain[i].tanh() * msg[i]).collect()
}

/// (デバッグ) GPU の KV キャッシュ (f16) と同じ丸めを CPU にもかける。"k"/"v" で片方だけ、"1" で両方
static KV_F16: std::sync::LazyLock<(bool, bool)> = std::sync::LazyLock::new(|| {
    let v = std::env::var("OCTO_CPU_KV_F16").unwrap_or_default();
    (v == "1" || v == "k", v == "1" || v == "v")
});

/// f32 の下位13ビットを最近偶数に丸める (f16 の仮数10ビットと同じ精度)。指数は f32 のままなので値は f16 と等しい
fn round_f16(x: f32) -> f32 {
    let u = x.to_bits();
    if u & 0x7f80_0000 == 0x7f80_0000 {
        return x; // NaN / Inf はそのまま
    }
    let u = u.wrapping_add(0x1000 + ((u >> 13) & 1));
    f32::from_bits(u & 0xffff_e000)
}

/// GPU の KV キャッシュ (bf16) と同じ丸め。CUDA 側の f2bf と同じ最近偶数
static KV_BF16: std::sync::LazyLock<(bool, bool)> = std::sync::LazyLock::new(|| {
    let v = std::env::var("OCTO_CPU_KV_BF16").unwrap_or_default();
    (v == "1" || v == "k", v == "1" || v == "v")
});

fn round_bf16(x: f32) -> f32 {
    let u = x.to_bits();
    if u & 0x7f80_0000 == 0x7f80_0000 {
        return x; // NaN / Inf はそのまま
    }
    let u = u.wrapping_add(0x7fff + ((u >> 16) & 1));
    f32::from_bits(u & 0xffff_0000)
}

static TRACE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("OCTO_TRACE").is_some());

/// OCTO_TRACE を設定すると、各キャッシュスロットの層出力を llama.cpp の l_out-N と比べられる形で出す。
pub(crate) fn trace(slot: usize, x: &[f32]) {
    if *TRACE {
        eprintln!("l_out-{slot} [{:.4} {:.4} {:.4}] sum {:.6}", x[0], x[1], x[2], x.iter().sum::<f32>());
    }
}

static DUMP: std::sync::LazyLock<Option<std::sync::Mutex<std::io::BufWriter<std::fs::File>>>> = std::sync::LazyLock::new(|| {
    std::env::var_os("OCTO_DUMP").map(|p| std::sync::Mutex::new(std::io::BufWriter::new(std::fs::File::create(p).expect("OCTO_DUMP のファイルを作れない"))))
});

/// OCTO_DUMP を設定すると (CPU の順伝播で)、MoE の入力を1件ずつ書き出す: 層 (u32)、入力 [D] (f32)、expert [8] (u32)、重み [8] (f32)。
/// ループ部分の層は3回出る。量子化の誤差を実際の活性で測るのに使う
fn dump(il: usize, h: &[f32], sel: &[usize], wts: &[f32]) {
    use std::io::Write;
    let mut f = DUMP.as_ref().unwrap().lock().unwrap();
    let mut b = (il as u32).to_le_bytes().to_vec();
    h.iter().for_each(|x| b.extend(x.to_le_bytes()));
    sel.iter().for_each(|&e| b.extend((e as u32).to_le_bytes()));
    wts.iter().for_each(|x| b.extend(x.to_le_bytes()));
    f.write_all(&b).unwrap();
    f.flush().unwrap();
}

pub(crate) fn tracing() -> bool {
    *TRACE
}

#[cfg(test)]
mod tests {
    use super::round_bf16;

    #[test]
    fn kv_bf16_rounding_matches_cuda_f2bf() {
        assert_eq!(round_bf16(1.0), 1.0);
        assert_eq!(round_bf16(1.003), 1.0);
        assert_eq!(round_bf16(1.006), 1.0078125);
        assert_eq!(round_bf16(-1.006), -1.0078125);
        assert_eq!(round_bf16(f32::INFINITY), f32::INFINITY);
    }
}

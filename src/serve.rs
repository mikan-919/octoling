//! チャットの組み立て、サンプリング、OpenAI 互換の HTTP API。
//! テンプレートは models/official/chat_template.jinja のうち、文章とツール呼び出しを扱う部分を Rust で書いたもの。
//! 画像は扱わない。

use crate::gpu::{Drafter, Gpu, KvSnap, SPEC_T};
use crate::kv_cache::{KvStore, KvTier, PausedKv};
use crate::suffix::SuffixDrafter;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::rc::Rc;
use std::sync::{LazyLock, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;

pub const MODEL_ID: &str = "inkling-2-mini";

#[derive(Default)]
pub struct Msg {
    pub role: String,
    pub content: Vec<String>,
    pub reasoning: Option<String>,
    pub name: Option<String>,             // role が tool のとき、結果を返すツールの名前
    pub tool_calls: Vec<(String, Value)>, // (ツール名, 引数のオブジェクト)
}

#[derive(Clone)]
pub struct Params {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
    /// 最初のトークンをこの中から選ぶ。tool_choice の required で、本文ではなく関数名から書き始めさせる
    pub first_tokens: Option<Vec<u32>>,
    /// stop になったら生成をやめる。文字列または配列はすべて。空の文字列は除く
    pub stop: Vec<String>,
    /// 各トークン位置の対数確率を返すか
    pub logprobs: bool,
    /// 各トークン位置で返す上位候補の数 (0〜20)
    pub top_logprobs: usize,
    /// 既に出現した生成トークンへの一律ペナルティ (-2.0〜2.0)
    pub presence_penalty: f32,
    /// 既に出現した生成トークンへの出現回数比例ペナルティ (-2.0〜2.0)
    pub frequency_penalty: f32,
    /// 特定トークン ID のロジットに加算するバイアス (-100.0〜100.0、ID 昇順)
    pub logit_bias: Vec<(u32, f32)>,
}

impl Params {
    pub fn has_penalties(&self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }

    pub fn has_logit_mods(&self) -> bool {
        self.has_penalties() || !self.logit_bias.is_empty()
    }
}

/// 1 トークン候補の文字列・UTF-8 バイト列・対数確率
#[derive(Clone, Debug, PartialEq)]
pub struct TokenCandidate {
    pub id: u32,
    pub token: String,
    pub bytes: Option<Vec<u8>>,
    pub logprob: f64,
}

impl TokenCandidate {
    pub fn to_json(&self) -> Value {
        json!({
            "token": self.token,
            "logprob": self.logprob,
            "bytes": self.bytes,
        })
    }
}

/// 生成した 1 トークン位置の対数確率と上位候補
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    pub chosen: TokenCandidate,
    pub top: Vec<TokenCandidate>,
}

impl TokenLogprob {
    pub fn to_json(&self) -> Value {
        let top: Vec<Value> = self.top.iter().map(TokenCandidate::to_json).collect();
        json!({
            "token": self.chosen.token,
            "logprob": self.chosen.logprob,
            "bytes": self.chosen.bytes,
            "top_logprobs": top,
        })
    }
}

/// tool_choice の指定
enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

fn parse_tool_choice(v: &Value) -> Result<ToolChoice, String> {
    match v {
        Value::Null => Ok(ToolChoice::Auto),
        Value::String(s) => match s.as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" => Ok(ToolChoice::Required),
            _ => Err(format!("tool_choice {s} は使えない")),
        },
        v => match v["function"]["name"].as_str() {
            Some(name) if !name.is_empty() => Ok(ToolChoice::Named(name.to_string())),
            _ => Err("tool_choice は auto・none・required・関数の指定".into()),
        },
    }
}

/// stop の指定。文字列または配列。空の文字列は除く
fn parse_stop(v: &Value) -> Result<Vec<String>, String> {
    match v {
        Value::Null => Ok(Vec::new()),
        Value::String(s) if !s.is_empty() => Ok(vec![s.as_str().to_string()]),
        Value::String(_) => Ok(Vec::new()),
        Value::Array(items) => {
            let mut out = Vec::new();
            for item in items {
                match item {
                    Value::String(s) if !s.is_empty() => out.push(s.as_str().to_string()),
                    Value::String(_) => {}
                    _ => return Err("stop は文字列または文字列の配列".into()),
                }
            }
            Ok(out)
        }
        _ => Err("stop は文字列または文字列の配列".into()),
    }
}

/// response_format の指定。json_schema は無視せず明示的にエラーにする
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResponseFormat {
    Text,
    JsonObject,
}

fn parse_response_format(v: &Value) -> Result<ResponseFormat, String> {
    match v {
        Value::Null => Ok(ResponseFormat::Text),
        Value::Object(map) => match map.get("type").and_then(Value::as_str) {
            Some("text") => Ok(ResponseFormat::Text),
            Some("json_object") => Ok(ResponseFormat::JsonObject),
            Some("json_schema") => Err("response_format の json_schema は未対応 (type は text か json_object)".into()),
            Some(other) => Err(format!("response_format の type {other} は使えない")),
            None => Err("response_format に type がない".into()),
        },
        _ => Err("response_format はオブジェクト".into()),
    }
}

/// response_format が json_object のとき、生成した本文を JSON オブジェクトとして検証する
fn validate_json_object(text: &str) -> Result<(), String> {
    match serde_json::from_str::<Value>(text) {
        Ok(Value::Object(_)) => Ok(()),
        Ok(_) => Err("invalid JSON: JSON オブジェクトではない".into()),
        Err(e) => Err(format!("invalid JSON: {e}")),
    }
}

const MAX_N: u64 = 128;

/// n (生成する候補数) の指定。既定は 1
fn parse_n(v: &Value) -> Result<usize, String> {
    match v {
        Value::Null => Ok(1),
        Value::Number(num) => match num.as_u64() {
            Some(n) if (1..=MAX_N).contains(&n) => Ok(n as usize),
            _ => Err(format!("n は 1〜{MAX_N} の整数")),
        },
        _ => Err(format!("n は 1〜{MAX_N} の整数")),
    }
}

/// 基準の seed と候補番号 index から独立な seed を派生する (index == 0 は元の seed を維持)
fn derive_seed(base_seed: u64, index: usize) -> u64 {
    if index == 0 {
        return base_seed;
    }
    let mut z = base_seed.wrapping_add((index as u64).wrapping_mul(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

const MAX_TOP_LOGPROBS: u64 = 20;

/// logprobs と top_logprobs の指定を読む
fn parse_logprobs(v_lp: &Value, v_top: &Value) -> Result<(bool, usize), String> {
    let logprobs = match v_lp {
        Value::Null => false,
        Value::Bool(b) => *b,
        _ => return Err("logprobs は真偽値".into()),
    };
    let top_logprobs = match v_top {
        Value::Null => 0,
        Value::Number(num) => match num.as_u64() {
            Some(k) if k <= MAX_TOP_LOGPROBS => {
                if !logprobs && k > 0 {
                    return Err("top_logprobs を使うには logprobs を true にする".into());
                }
                k as usize
            }
            _ => return Err(format!("top_logprobs は 0〜{MAX_TOP_LOGPROBS} の整数")),
        },
        _ => return Err(format!("top_logprobs は 0〜{MAX_TOP_LOGPROBS} の整数")),
    };
    Ok((logprobs, top_logprobs))
}

const MAX_PENALTY: f64 = 2.0;
const MAX_LOGIT_BIAS: f64 = 100.0;

/// presence_penalty / frequency_penalty の指定を読む (-2.0〜2.0、既定 0.0)
fn parse_penalty(v: &Value, name: &str) -> Result<f32, String> {
    match v {
        Value::Null => Ok(0.0),
        Value::Number(num) => match num.as_f64() {
            Some(x) if x.is_finite() && (-MAX_PENALTY..=MAX_PENALTY).contains(&x) => Ok(x as f32),
            _ => Err(format!("{name} は -{MAX_PENALTY:.1}〜{MAX_PENALTY:.1} の数")),
        },
        _ => Err(format!("{name} は -{MAX_PENALTY:.1}〜{MAX_PENALTY:.1} の数")),
    }
}

/// logit_bias の指定を読む (`{"<token_id>": -100.0..=100.0}`、ID は 0..VOCAB)
fn parse_logit_bias(v: &Value) -> Result<Vec<(u32, f32)>, String> {
    match v {
        Value::Null => Ok(Vec::new()),
        Value::Object(map) => {
            let mut out = Vec::with_capacity(map.len());
            for (k, val) in map {
                let id: u32 = k.parse().map_err(|_| format!("logit_bias のトークン ID {k} は 0〜{} の整数", crate::model::VOCAB - 1))?;
                if (id as usize) >= crate::model::VOCAB {
                    return Err(format!("logit_bias のトークン ID {id} が語彙数 {} を超えている", crate::model::VOCAB));
                }
                let bias = val
                    .as_f64()
                    .filter(|x| x.is_finite() && (-MAX_LOGIT_BIAS..=MAX_LOGIT_BIAS).contains(x))
                    .ok_or_else(|| format!("logit_bias[{k}] は -{MAX_LOGIT_BIAS:.1}〜{MAX_LOGIT_BIAS:.1} の数"))? as f32;
                if bias != 0.0 {
                    out.push((id, bias));
                }
            }
            out.sort_unstable_by_key(|&(id, _)| id);
            Ok(out)
        }
        _ => Err("logit_bias はオブジェクト".into()),
    }
}

/// 生成済みトークン出現回数に応じた反復ペナルティと logit_bias を有限ロジットに適用する。
/// `mask_logits` 等で `-inf` にマスクされたトークンは変更しない
fn apply_logit_mods(logits: &mut [f32], p: &Params, counts: &HashMap<u32, u32>) {
    if p.has_penalties() {
        for (&id, &cnt) in counts {
            if cnt > 0
                && let Some(l) = logits.get_mut(id as usize)
                && l.is_finite()
            {
                *l -= (cnt as f32) * p.frequency_penalty + p.presence_penalty;
            }
        }
    }
    for &(id, bias) in &p.logit_bias {
        if let Some(l) = logits.get_mut(id as usize)
            && l.is_finite()
        {
            *l += bias;
        }
    }
}

/// GPT-2 ByteLevel BPE の文字 → 元バイト逆引き表
static GPT2_CHAR_TO_BYTE: LazyLock<HashMap<char, u8>> = LazyLock::new(|| {
    let mut map = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for b in 0u8..=255 {
        let direct = (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || b >= 0xAE;
        let ch = if direct {
            char::from(b)
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        map.insert(ch, b);
    }
    map
});

fn decode_token_repr(tok: Option<&Tokenizer>, id: u32) -> (String, Option<Vec<u8>>) {
    let Some(tok) = tok else {
        return (format!("tok_{id}"), None);
    };
    if id >= 199998 {
        let s = tok.id_to_token(id).unwrap_or_else(|| format!("<|{id}|>"));
        return (s, None);
    }
    if let Some(piece) = tok.id_to_token(id) {
        let mut raw = Vec::with_capacity(piece.len());
        let mut all_mapped = true;
        for ch in piece.chars() {
            if let Some(&b) = GPT2_CHAR_TO_BYTE.get(&ch) {
                raw.push(b);
            } else {
                all_mapped = false;
                break;
            }
        }
        if all_mapped {
            let text = match std::str::from_utf8(&raw) {
                Ok(s) => s.to_string(),
                Err(_) => raw.iter().map(|b| format!("\\x{b:02x}")).collect(),
            };
            return (text, Some(raw));
        }
    }
    let s = tok.decode(&[id], false).unwrap_or_default();
    let bytes = s.as_bytes().to_vec();
    (s, Some(bytes))
}

/// softcap 後の logits から log_softmax を計算し、選ばれたトークンと上位 top_k 個の対数確率を返す
pub fn compute_token_logprob(tok: Option<&Tokenizer>, logits: &[f32], chosen_id: u32, top_k: usize) -> TokenLogprob {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_z = if max_l.is_finite() {
        let max_d = max_l as f64;
        let sum_exp: f64 = logits.iter().map(|&x| if x.is_finite() { (x as f64 - max_d).exp() } else { 0.0 }).sum();
        max_d + sum_exp.ln()
    } else {
        f64::NAN
    };
    let lp_of = |id: u32| -> f64 {
        let v = logits.get(id as usize).copied().unwrap_or(f32::NEG_INFINITY);
        if v.is_finite() && log_z.is_finite() {
            let lp = (v as f64) - log_z;
            if lp.is_finite() { lp } else { -9999.0 }
        } else {
            -9999.0
        }
    };
    let make_cand = |id: u32| -> TokenCandidate {
        let (token, bytes) = decode_token_repr(tok, id);
        TokenCandidate { id, token, bytes, logprob: lp_of(id) }
    };
    let k = top_k.min(logits.len());
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    if k > 0 {
        for (i, &x) in logits.iter().enumerate() {
            if best.len() < k || x > best[best.len() - 1].1 {
                let pos = best.iter().position(|&(_, bx)| x > bx).unwrap_or(best.len());
                best.insert(pos, (i as u32, x));
                if best.len() > k {
                    best.pop();
                }
            }
        }
    }
    TokenLogprob { chosen: make_cand(chosen_id), top: best.into_iter().map(|(id, _)| make_cand(id)).collect() }
}

fn pick_with_logprob(tok: &Tokenizer, logits: &[f32], p: &Params, greedy: bool, rng: &mut u64) -> (u32, Option<TokenLogprob>) {
    let id = if greedy { argmax(logits) } else { sample(logits, p, rng) };
    let lp = p.logprobs.then(|| compute_token_logprob(Some(tok), logits, id, p.top_logprobs));
    (id, lp)
}

/// 生成した文章の断片。思考 (reasoning_content) と本文 (content) を分けて返す
pub enum Piece {
    Thinking(String),
    Text(String),
    Tool(String), // ツール呼び出し1つの JSON ({"name": ..., "args": {...}})
}

struct Special {
    user: u32,
    model: u32,
    system: u32,
    text: u32,
    thinking: u32,
    end_message: u32,
    end_sampling: u32,
    tool: u32,
    xml: u32,
    invoke_tool: u32,
}

pub struct Engine {
    gpu: Gpu,
    tok: Tokenizer,
    sp: Special,
    /// GPU の各ストリームスロットに入っているトークン。次のプロンプトがこれの続きなら、続きの分だけ prefill する
    cached: Vec<Vec<u32>>,
    /// 各スロットの現在の `cached[si]` が既に RAM/SSD キャッシュまたは退避済みセッションへ保存済みか
    slot_saved: Vec<bool>,
    /// 退避・再開で使い回す `KvSnap::fixed` バッファ (毎回の巨大 mmap / ページフォルトを避ける)
    fixed_pool: Vec<Vec<u8>>,
    /// RAM + SSD の 2 階層 KV キャッシュ。上限は OCTO_KV_GB / OCTO_KV_DISK_GB で変えられる
    kv: KvStore,
    draft: Option<Drafter>,
    /// OCTO_SUFFIX=1 のとき、重みも VRAM も使わない SuffixDrafter (Strata 0.2.23) で投機的デコードする
    suffix: Option<SuffixDrafter>,
    /// 下書きモデルが現在保持している文脈 (ストリーム番号, 位置)。複数ストリーム同時生成に入ると無効になる
    draft_owner: Option<(usize, usize)>,
}

/// 下書きモデル (DFlash2 ~0.65 GB / DSpark ~0.50 GB) + 作業領域と VRAM_MARGIN を安全に確保できる最小空き VRAM
const DRAFT_VRAM_FLOOR: usize = 800 << 20;

impl Engine {
    /// dir の tokenizer.json を読む。下書きモデル (dflash2.safetensors か mtp.safetensors) があれば読み、生成を投機的デコードにする。
    /// SQ 形式と GGUF では既定で使い (OCTO_DRAFT=0 で止める)、公式の重みでは検証が遅く下書きの時間を取り返せないことが多いので OCTO_DRAFT=1 のときだけ使う
    pub fn new(gpu: Gpu, dir: &std::path::Path) -> Self {
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer.json を読めない");
        let suffix_on = std::env::var("OCTO_SUFFIX").is_ok_and(|v| v != "0");
        let draft_env = std::env::var("OCTO_DRAFT").ok();
        let explicit_on = draft_env.as_deref().is_some_and(|v| v != "0");
        let file = Drafter::file(dir);
        let mut want = !suffix_on && file.is_some() && draft_env.as_deref().map_or(gpu.sq() || gpu.gguf(), |v| v != "0");
        if want && gpu.host_kv() {
            eprintln!("global 層の KV が主記憶にあるので下書きモデルは使わない");
            want = false;
        } else if want && !explicit_on {
            // Strata 0.2.23 ink_draft_rule.hpp Principle 1 (Residency First): 空き VRAM が足りないときは OOM を避けて下書きなしで起動する
            let free = gpu.vram_free();
            if free < DRAFT_VRAM_FLOOR {
                eprintln!("VRAM の空きが {:.2} GB のため下書きモデルを読まない (OCTO_DRAFT=1 で強制読み込み)", free as f64 / 1e9);
                want = false;
            }
        }
        let draft = file.filter(|_| want).map(|f| Drafter::load(&gpu, &f));
        let suffix = (suffix_on && !gpu.host_kv()).then(SuffixDrafter::default);
        let kv = KvStore::from_env(gpu.kv_sig(draft.as_ref()));
        let id = |s: &str| tok.token_to_id(s).unwrap_or_else(|| panic!("{s} がない"));
        let sp = Special {
            user: id("<|message_user|>"),
            model: id("<|message_model|>"),
            system: id("<|message_system|>"),
            text: id("<|content_text|>"),
            thinking: id("<|content_thinking|>"),
            end_message: id("<|end_message|>"),
            end_sampling: id("<|content_model_end_sampling|>"),
            tool: id("<|message_tool|>"),
            xml: id("<|content_xml|>"),
            invoke_tool: id("<|content_invoke_tool_json|>"),
        };
        let n_streams = gpu.n_streams();
        Self { gpu, tok, sp, cached: vec![vec![]; n_streams], slot_saved: vec![false; n_streams], fixed_pool: Vec::new(), kv, draft, suffix, draft_owner: None }
    }

    fn encode(&self, s: &str) -> Vec<u32> {
        // 特殊トークンの文字列を本文に書かれても、特殊トークンにはしない
        self.tok.encode_fast(s, false).unwrap().get_ids().iter().copied().filter(|&t| t < 199998).collect()
    }

    /// メッセージ列をトークン列にする。最初の system 以外のメッセージの前に思考の量 (reasoning_effort) を書く
    pub fn prompt(&self, msgs: &[Msg], tools: &[Value], effort: f32) -> Result<Vec<u32>, String> {
        let sp = &self.sp;
        let mut out = vec![];
        if !tools.is_empty() {
            // serde_json の Map はキーの順に並ぶので、テンプレートの sort_keys と同じ文字列になる
            let specs: Vec<Value> = tools
                .iter()
                .map(|t| {
                    let f = t.get("function").unwrap_or(t);
                    let parameters = if f["parameters"].is_null() { json!({}) } else { f["parameters"].clone() };
                    json!({"description": f["description"].as_str().unwrap_or(""), "name": f["name"], "parameters": parameters, "type": t["type"].as_str().unwrap_or("function")})
                })
                .collect();
            out.push(sp.system);
            out.extend(self.encode("tool_declare"));
            out.push(sp.xml);
            out.extend(self.encode(&Value::from(specs).to_string()));
            out.push(sp.end_message);
        }
        let effort_msg = |out: &mut Vec<u32>| {
            let num = if effort == 0.0 { "0".to_string() } else { format!("{effort}") };
            out.extend([sp.system, sp.text]);
            out.extend(self.encode(&format!("Thinking effort level: {num}")));
            out.push(sp.end_message);
        };
        let mut emitted = false;
        for m in msgs {
            let role = match m.role.as_str() {
                "user" => sp.user,
                "assistant" => sp.model,
                "system" | "developer" => sp.system,
                "tool" => sp.tool,
                r => return Err(format!("扱えない role: {r}")),
            };
            if !emitted && role != sp.system {
                effort_msg(&mut out);
                emitted = true;
            }
            let reasoning = m.reasoning.as_deref().filter(|r| !r.is_empty() && role == sp.model);
            if let Some(r) = reasoning {
                out.extend([role, sp.thinking]);
                out.extend(self.encode(r));
                out.push(sp.end_message);
            }
            let skip_empty = role == sp.model && (reasoning.is_some() || !m.tool_calls.is_empty());
            let parts: &[String] = if m.content.is_empty() && !skip_empty { &[String::new()] } else { &m.content };
            let header: Vec<u32> = std::iter::once(role).chain(m.name.iter().filter(|_| role == sp.tool).flat_map(|n| self.encode(n))).collect();
            for p in parts.iter().filter(|p| !(skip_empty && p.is_empty())) {
                out.extend(&header);
                out.push(sp.text);
                out.extend(self.encode(p));
                out.push(sp.end_message);
            }
            for (name, args) in &m.tool_calls {
                out.push(sp.model);
                out.extend(self.encode(name));
                out.push(sp.invoke_tool);
                out.extend(self.encode(&format!("{{\"name\":{},\"args\":{args}}}", Value::from(name.as_str()))));
                out.push(sp.end_message);
            }
            if role == sp.model {
                out.push(sp.end_sampling);
            }
        }
        if !emitted {
            effort_msg(&mut out);
        }
        Ok(out)
    }

    /// tool_choice の強制。プロンプトの末尾に、モデルが tool 呼び出しを書き始めた所までを足す。
    /// name が None なら関数名はモデルに選ばせ、返り値で最初のトークンを関数名の先頭に絞る
    pub fn force_tool_call(&self, prompt: &mut Vec<u32>, tools: &[Value], name: Option<&str>) -> Option<Vec<u32>> {
        prompt.push(self.sp.model);
        if let Some(name) = name {
            prompt.extend(self.encode(name));
            prompt.push(self.sp.invoke_tool);
            return None;
        }
        let first: Vec<u32> = tools
            .iter()
            .filter_map(|t| {
                let f = t.get("function").unwrap_or(t);
                self.encode(f["name"].as_str()?).first().copied()
            })
            .collect();
        (!first.is_empty()).then_some(first)
    }

    /// 上書きされる前の GPU スロット si の文脈 (生成済み応答を含む) を RAM/SSD キャッシュへオフロードする
    fn evict_slot(&mut self, si: usize) {
        if self.slot_saved[si] || !self.kv.enabled() || self.cached[si].len() < 16 {
            return;
        }
        let tokens = self.cached[si].clone();
        if self.kv.has_exact(&tokens) {
            self.slot_saved[si] = true;
            return;
        }
        self.remember_stream(si, &tokens, false);
    }

    /// ストリーム si を prompt の先頭に合わせて初期化する (GPU スロット再利用 / RAM・SSD KV 復元 / リセット)。
    /// allow_draft が true のときだけ下書きモデルも同期する。(再利用できたトークン数, 復元元の階層) を返す
    fn prepare_slot(&mut self, si: usize, prompt: &[u32], allow_draft: bool) -> (usize, Option<KvTier>) {
        let live = if prompt.len() > self.cached[si].len() && prompt.starts_with(&self.cached[si]) { self.cached[si].len() } else { 0 };
        if let Some((snap, tier)) = self.kv.lookup(prompt, live) {
            if live == 0 {
                self.evict_slot(si);
            }
            let keep = self.cached[si].iter().zip(&snap.tokens).take_while(|(a, b)| a == b).count();
            let restored = self.gpu.load_kv_stream(si, if allow_draft { self.draft.as_mut() } else { None }, &snap, keep);
            self.cached[si].clone_from(&snap.tokens);
            self.slot_saved[si] = true;
            if allow_draft {
                self.draft_owner = restored.then_some((si, snap.tokens.len()));
            } else if self.draft_owner.is_some_and(|(o, _)| o == si) {
                self.draft_owner = None;
            }
            return (self.cached[si].len(), Some(tier));
        }
        if live == 0 {
            self.evict_slot(si);
            self.gpu.reset_stream(si);
            self.cached[si].clear();
            self.slot_saved[si] = false;
            if allow_draft {
                if let Some(d) = &mut self.draft {
                    d.reset();
                    self.draft_owner = Some((si, 0));
                } else {
                    self.draft_owner = None;
                }
            } else if self.draft_owner.is_some_and(|(o, _)| o == si) {
                self.draft_owner = None;
            }
        } else if allow_draft && self.draft_owner != Some((si, live)) {
            self.draft_owner = None;
        }
        (self.cached[si].len(), None)
    }

    /// プロンプトの続きを生成し、断片ができるたびに on に渡す。on が false を返したら止める。
    /// 返り値は (終わった理由 "stop" か "length", 生成したトークン数)
    pub fn generate(&mut self, prompt: &[u32], p: &Params, mut on: impl FnMut(Piece) -> bool) -> Result<(&'static str, usize), String> {
        self.generate_with_logprobs(prompt, p, |piece, _| on(piece))
    }

    /// プロンプトの続きを生成し、断片とその区間に対応するトークンごとの対数確率 (p.logprobs が true のとき) を on に渡す。
    /// 投機的デコード経路でも、確定した各トークン位置の対数確率を 1 トークンずつの経路と同じ形で計算する
    pub fn generate_with_logprobs(
        &mut self,
        prompt: &[u32],
        p: &Params,
        mut on: impl FnMut(Piece, Vec<TokenLogprob>) -> bool,
    ) -> Result<(&'static str, usize), String> {
        let max_ctx = self.gpu.max_ctx();
        if prompt.len() >= max_ctx {
            return Err(format!("プロンプトが {} トークンあり、文脈長の上限 {max_ctx} を超えている", prompt.len()));
        }
        let (reused, reused_tier) = self.prepare_slot(0, prompt, true);
        let t0 = Instant::now();
        // tools と system は会話が変わっても同じことが多いので、最初の user の前までを別に残す
        let head = prompt.iter().position(|&t| t == self.sp.user).unwrap_or(0);
        if head > reused {
            self.prefill_stream(0, &prompt[reused..head]);
            self.cached[0].extend_from_slice(&prompt[reused..head]);
            self.slot_saved[0] = false;
            self.remember_stream(0, &prompt[..head], true);
        }
        let done = self.cached[0].len();
        let mut logits = self.prefill_stream(0, &prompt[done..]);
        if let Some(allowed) = &p.first_tokens {
            mask_logits(&mut logits, allowed);
        }
        let mut gen_counts: HashMap<u32, u32> = HashMap::new();
        let has_mods = p.has_logit_mods();
        if has_mods {
            apply_logit_mods(&mut logits, p, &gen_counts);
        }
        let t_prefill = t0.elapsed().as_secs_f64();
        self.cached[0] = prompt.to_vec();
        self.slot_saved[0] = false;
        self.remember_stream(0, prompt, false);
        let t0 = Instant::now();

        let mut out = Out::new(if prompt.last() == Some(&self.sp.invoke_tool) { Mode::Tool } else { Mode::None }, p.stop.clone());
        let (mut n, mut steps, mut t_draft, mut t_verify) = (0, 0, 0f64, 0f64);
        let greedy = p.temperature <= 0.0 || p.top_k == 1;
        let mut rng = p.seed | 1;
        let use_model_draft = self.draft.is_some() && self.draft_owner == Some((0, self.gpu.stream_pos(0)));
        let use_suffix = !use_model_draft && self.suffix.is_some();
        if use_suffix && let Some(sfx) = self.suffix.as_mut() {
            sfx.reset();
            let hist: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
            sfx.append(&hist);
        }
        // if let で self.draft を借りたままにすると、中の self.emit を呼べない
        #[allow(clippy::unnecessary_unwrap)]
        let mut finish = if use_model_draft || use_suffix {
            // 投機的デコード: 下書きをまとめて検証し、本体の分布から選んだトークンと一致した先頭までを受け入れる。
            // 1行ごとの選び方は1トークンずつ生成するときと同じなので、出力の分布は変わらない
            let (mut next, mut next_lp) = pick_with_logprob(&self.tok, &logits, p, greedy, &mut rng);
            loop {
                if n >= p.max_tokens || self.gpu.stream_pos(0) >= max_ctx {
                    break "length";
                }
                if next == self.sp.end_sampling {
                    n += 1;
                    break "stop";
                }
                let room = (p.max_tokens - n).min(max_ctx - self.gpu.stream_pos(0)).min(SPEC_T);
                let mut chunk = vec![next];
                let mut chunk_lps: Vec<Option<TokenLogprob>> = Vec::with_capacity(SPEC_T);
                chunk_lps.push(next_lp.take());
                let tm = Instant::now();
                if use_model_draft {
                    chunk.extend(self.draft.as_mut().unwrap().draft(&self.gpu, next, room - 1));
                } else if let Some(sfx) = self.suffix.as_mut() {
                    sfx.append(&[next as i32]);
                    chunk.extend(sfx.propose(room - 1).into_iter().map(|t| t as u32));
                }
                t_draft += tm.elapsed().as_secs_f64();
                let tm = Instant::now();
                let amax = self.gpu.verify_stream(0, &chunk);
                let mut a = 0;
                next = loop {
                    a += 1;
                    if p.has_penalties() && chunk[a - 1] != self.sp.end_sampling {
                        *gen_counts.entry(chunk[a - 1]).or_insert(0) += 1;
                    }
                    let (pick, pick_lp) = if !greedy || p.logprobs || has_mods {
                        // verify_logits は GPU バッファに in-place で softcap を掛けるので、行ごとに 1 回だけ読む
                        let mut l = self.gpu.verify_logits(a - 1);
                        if has_mods {
                            apply_logit_mods(&mut l, p, &gen_counts);
                        }
                        let id = if greedy { if has_mods { argmax(&l) } else { amax[a - 1] } } else { sample(&l, p, &mut rng) };
                        let lp = p.logprobs.then(|| compute_token_logprob(Some(&self.tok), &l, id, p.top_logprobs));
                        (id, lp)
                    } else {
                        (amax[a - 1], None)
                    };
                    if a == chunk.len() || pick != chunk[a] || chunk[a - 1] == self.sp.end_sampling {
                        next_lp = pick_lp;
                        break pick;
                    }
                    chunk_lps.push(pick_lp);
                };
                t_verify += tm.elapsed().as_secs_f64();
                self.gpu.rewind_stream(0, a, chunk.len());
                if use_model_draft {
                    self.draft.as_mut().unwrap().add_ctx(&self.gpu, a);
                    self.draft_owner = Some((0, self.gpu.stream_pos(0)));
                } else if let Some(sfx) = self.suffix.as_mut() {
                    let acc: Vec<i32> = chunk[1..a].iter().map(|&t| t as i32).collect();
                    sfx.append(&acc);
                }
                self.cached[0].extend_from_slice(&chunk[..a]);
                self.slot_saved[0] = false;
                steps += 1;
                let mut stop = false;
                for (&t, lp) in chunk[..a].iter().zip(chunk_lps) {
                    n += 1;
                    if t == self.sp.end_sampling || !self.emit(t, lp, &mut out, &mut on) {
                        stop = true;
                        break;
                    }
                }
                if stop {
                    break "stop";
                }
            }
        } else {
            // 貪欲法で logprobs / ペナルティ / logit_bias 不要なら、次のトークンは GPU が logits から選ぶ
            let mut cur = Some(pick_with_logprob(&self.tok, &logits, p, greedy, &mut rng));
            loop {
                if n == p.max_tokens || self.gpu.stream_pos(0) >= max_ctx {
                    break "length";
                }
                let (t, lp) = cur.take().unwrap();
                n += 1;
                if t == self.sp.end_sampling || !self.emit(t, lp, &mut out, &mut on) {
                    break "stop";
                }
                if p.has_penalties() {
                    *gen_counts.entry(t).or_insert(0) += 1;
                }
                cur = if greedy && !p.logprobs && !has_mods {
                    Some((self.gpu.forward_greedy_stream(0, t), None))
                } else {
                    logits = self.gpu.forward_stream(0, t);
                    if has_mods {
                        apply_logit_mods(&mut logits, p, &gen_counts);
                    }
                    Some(pick_with_logprob(&self.tok, &logits, p, greedy, &mut rng))
                };
                self.cached[0].push(t);
                self.slot_saved[0] = false;
            }
        };
        if out.stop_matched {
            out.clear_unemitted();
        }
        self.flush(&mut out, true, &mut on);
        if out.stop_matched {
            finish = "stop";
        }
        let dt = t0.elapsed().as_secs_f64();
        let spec = if steps > 0 {
            let k = 1e3 / steps as f64;
            format!(", {:.2} tokens per verify, draft {:.1} ms + verify {:.1} ms per step", n as f64 / steps as f64, t_draft * k, t_verify * k)
        } else {
            String::new()
        };
        let from = reused_tier.map_or(String::new(), |t| format!(" from {}", t.label()));
        eprintln!(
            "prompt {} tokens ({reused} reused{from}, prefill {:.0} ms), generated {n} tokens ({:.1} tok/s{spec}), {finish}",
            prompt.len(),
            t_prefill * 1e3,
            n as f64 / dt
        );
        Ok((finish, n))
    }

    /// ストリーム si の本体と (同期中なら) 下書きモデルの文脈を tokens の分だけ進め、最後の logits を返す
    fn prefill_stream(&mut self, si: usize, tokens: &[u32]) -> Vec<f32> {
        let sync_draft = self.draft.is_some() && self.draft_owner == Some((si, self.gpu.stream_pos(si)));
        let draft = &mut self.draft;
        let out = self.gpu.prefill_stream_with(si, tokens, |g, n| {
            if sync_draft && let Some(d) = draft {
                d.add_ctx(g, n);
            }
        });
        if sync_draft {
            self.draft_owner = Some((si, self.gpu.stream_pos(si)));
        }
        out
    }

    /// ストリーム si の文脈を RAM キャッシュ (溢れたら非同期に SSD キャッシュ) へ残す
    fn remember_stream(&mut self, si: usize, tokens: &[u32], head: bool) {
        if !self.kv.enabled() || tokens.is_empty() {
            return;
        }
        let want_draft = self.draft.is_some() && self.draft_owner == Some((si, tokens.len()));
        if self.kv.has_exact_for(tokens, head, want_draft) {
            if tokens == self.cached[si].as_slice() {
                self.slot_saved[si] = true;
            }
            return;
        }
        let mut s = self.kv.take_base(tokens);
        if s.fixed.is_empty()
            && let Some(buf) = self.fixed_pool.pop()
        {
            s.fixed = buf;
        }
        s.head = head;
        let d = self.draft.as_ref().filter(|_| want_draft);
        self.gpu.save_kv_stream(si, d, &mut s, tokens);
        self.kv.put(s);
        if tokens == self.cached[si].as_slice() {
            self.slot_saved[si] = true;
        }
    }

    /// 生成したトークン t を断片として渡す。特殊トークンで、思考と本文のどちらを書いているかが切り替わる。
    /// 受け手が止めたら false。stop に当て付けられたら false
    fn emit(&self, t: u32, lp: Option<TokenLogprob>, out: &mut Out, on: &mut impl FnMut(Piece, Vec<TokenLogprob>) -> bool) -> bool {
        if t >= 199998 {
            let ok = if matches!(out.mode, Mode::Tool) {
                let s = self.tok.decode(&out.pending, false).unwrap();
                let lps = std::mem::take(&mut out.pending_lps);
                out.clear_unemitted();
                on(Piece::Tool(s), lps)
            } else {
                self.flush(out, true, on)
            };
            out.mode = match t {
                _ if t == self.sp.thinking => Mode::Thinking,
                _ if t == self.sp.invoke_tool => Mode::Tool,
                _ if t == self.sp.end_message || t == self.sp.model => Mode::None,
                _ => Mode::Text, // <|content_text|> と、本文として扱うその他の内容
            };
            ok
        } else {
            out.pending.push(t);
            if !matches!(out.mode, Mode::None)
                && let Some(lp) = lp
            {
                out.pending_lps.push(lp);
            }
            matches!(out.mode, Mode::Tool) || self.flush(out, false, on)
        }
    }

    /// まだ渡していないトークンと hold の文字列を文字列にして渡す。UTF-8 途中の切れは待つ (force でなければ)。
    /// stop に当て付けたら止める (戻り値 false)
    fn flush(&self, out: &mut Out, force: bool, on: &mut impl FnMut(Piece, Vec<TokenLogprob>) -> bool) -> bool {
        if matches!(out.mode, Mode::Tool) {
            return true; // Tool モードの途中の断片は溜めておき、特殊トークン到達時に emit がまとめて送る
        }
        let ok = if out.pending.is_empty() {
            if force && !out.hold.is_empty() {
                let s = std::mem::take(&mut out.hold);
                let lps: Vec<TokenLogprob> = std::mem::take(&mut out.hold_lps).into_iter().map(|(_, lp)| lp).collect();
                match out.mode {
                    Mode::Thinking => on(Piece::Thinking(s), lps),
                    Mode::Text => on(Piece::Text(s), lps),
                    Mode::None | Mode::Tool => true,
                }
            } else {
                true
            }
        } else {
            let s = self.tok.decode(&out.pending, false).unwrap();
            if !force && s.contains('\u{FFFD}') {
                return true;
            }
            out.pending.clear();
            let hold_len = out.hold.len();
            let mut combined_lps = std::mem::take(&mut out.hold_lps);
            let mut cursor = hold_len;
            for lp in std::mem::take(&mut out.pending_lps) {
                let step = lp.chosen.bytes.as_ref().map_or_else(|| lp.chosen.token.len(), Vec::len);
                combined_lps.push((cursor, lp));
                cursor += step;
            }
            let (emitted, new_hold, matched) = flush_piece(&out.hold, &s, &out.stops, force);
            out.stop_matched |= matched;
            out.hold = new_hold;
            let emit_len = emitted.len();
            let mut emit_lps = Vec::new();
            for (off, lp) in combined_lps {
                if off < emit_len {
                    emit_lps.push(lp);
                } else if !matched {
                    out.hold_lps.push((off - emit_len, lp));
                }
            }
            let mode = out.mode;
            if !emitted.is_empty() {
                match mode {
                    Mode::Thinking => on(Piece::Thinking(emitted), emit_lps),
                    Mode::Text => on(Piece::Text(emitted), emit_lps),
                    Mode::None | Mode::Tool => true,
                }
            } else {
                true
            }
        };
        if out.stop_matched { false } else { ok }
    }
}
/// デコード済みの断片を Stop に当てるために返す: (emitted, new_hold, stop_matched)
/// force でないとき、FFFD を含む断片は何も出さない（途中の UTF-8 は待つ）
fn flush_piece(hold: &str, decoded: &str, stops: &[String], force: bool) -> (String, String, bool) {
    if !force && decoded.contains('\u{FFFD}') {
        // 途中で切れた UTF-8 のまま待たせる
        return (String::new(), hold.to_string(), false);
    }
    let s = hold.to_string() + decoded;
    // いずれかの stop に当たる場合: 当たる位置までの文字列を出し、stop_matched にする
    let mut pos = usize::MAX;
    for stop in stops {
        if let Some(p) = s.find(stop)
            && p < pos
        {
            pos = p;
        }
    }
    if pos < usize::MAX {
        return (s[..pos].to_string(), String::new(), true);
    }
    if force {
        return (s, String::new(), false);
    }
    // stop の途中の部分を待たせる: stop の前半分に当たる末尾の部分を hold に留す
    let mut cut = 0;
    for stop in stops {
        for k in 1..stop.len() {
            if stop.is_char_boundary(k) && s.ends_with(&stop[..k]) {
                cut = cut.max(k);
            }
        }
    }
    if cut == 0 {
        return (s, String::new(), false);
    }
    (s[..s.len() - cut].to_string(), s[s.len() - cut..].to_string(), false)
}

struct Out {
    mode: Mode,
    pending: Vec<u32>,
    pending_lps: Vec<TokenLogprob>,
    hold: String,
    hold_lps: Vec<(usize, TokenLogprob)>,
    stops: Vec<String>,
    stop_matched: bool,
}

impl Out {
    fn new(mode: Mode, stops: Vec<String>) -> Self {
        Self { mode, pending: Vec::new(), pending_lps: Vec::new(), hold: String::new(), hold_lps: Vec::new(), stops, stop_matched: false }
    }

    fn clear_unemitted(&mut self) {
        self.pending.clear();
        self.pending_lps.clear();
        self.hold.clear();
        self.hold_lps.clear();
    }
}

/// allowed にない位置を -∞ にして、最初のトークンを allowed の中から選ばせる
fn mask_logits(logits: &mut [f32], allowed: &[u32]) {
    for (i, l) in logits.iter_mut().enumerate() {
        if !allowed.contains(&(i as u32)) {
            *l = f32::NEG_INFINITY;
        }
    }
}

/// 最大の値の位置。同じ値なら小さい位置 (GPU の argmax_rows と同じ決め方)
fn argmax(l: &[f32]) -> u32 {
    let mut b = 0;
    for (i, &x) in l.iter().enumerate() {
        if x > l[b] {
            b = i;
        }
    }
    b as u32
}

#[derive(Clone, Copy)]
enum Mode {
    None,
    Thinking,
    Text,
    Tool,
}

fn next_rand(s: &mut u64) -> f32 {
    // xorshift64*
    *s ^= *s >> 12;
    *s ^= *s << 25;
    *s ^= *s >> 27;
    (s.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32 / (1u64 << 24) as f32
}

/// temperature、top_k、top_p でトークンを1つ選ぶ。temperature が 0 なら最大のもの。
/// ponytail: top_p だけ指定されたときは上位 1000 個の中で切る。それより外の確率は捨てる
fn sample(logits: &[f32], p: &Params, rng: &mut u64) -> u32 {
    if p.temperature <= 0.0 || p.top_k == 1 {
        return argmax(logits);
    }
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    let limit = if p.top_k > 0 {
        p.top_k
    } else if p.top_p < 1.0 {
        1000
    } else {
        0
    };
    if limit > 0 && limit < idx.len() {
        idx.select_nth_unstable_by(limit, |&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
        idx.truncate(limit);
        idx.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    }
    let m = idx.iter().map(|&i| logits[i as usize]).fold(f32::NEG_INFINITY, f32::max);
    let mut w: Vec<f32> = idx.iter().map(|&i| ((logits[i as usize] - m) / p.temperature).exp()).collect();
    if p.top_p < 1.0 {
        let z: f32 = w.iter().sum();
        let mut acc = 0.0;
        let keep = w.iter().position(|&x| {
            acc += x / z;
            acc >= p.top_p
        });
        w.truncate(keep.map_or(w.len(), |k| k + 1));
    }
    let mut r = next_rand(rng) * w.iter().sum::<f32>();
    for (i, &x) in w.iter().enumerate() {
        r -= x;
        if r <= 0.0 {
            return idx[i];
        }
    }
    idx[w.len() - 1]
}

/// reasoning_effort は文字列 (none, minimal, low, medium, high, xhigh, max) か 0〜0.99 の数。既定は 0.9
pub fn effort(v: &Value) -> Result<f32, String> {
    let n = match v {
        Value::Null => 0.9,
        Value::String(s) => match s.trim() {
            "none" => 0.0,
            "minimal" => 0.1,
            "low" => 0.2,
            "medium" => 0.7,
            "high" => 0.9,
            "xhigh" | "max" => 0.99,
            s => return Err(format!("reasoning_effort {s} は使えない")),
        },
        v => v.as_f64().ok_or("reasoning_effort は文字列か数")? as f32,
    };
    if (0.0..=0.99).contains(&n) { Ok(n) } else { Err("reasoning_effort は 0〜0.99".into()) }
}

fn parse_messages(v: &Value) -> Result<Vec<Msg>, String> {
    let arr = v.as_array().ok_or("messages は配列")?;
    let mut names = HashMap::new(); // tool_call_id → ツール名
    arr.iter()
        .map(|m| {
            let role = m["role"].as_str().ok_or("role がない")?.to_string();
            let content = match &m["content"] {
                Value::Null => vec![],
                Value::String(s) => vec![s.clone()],
                Value::Array(parts) => parts
                    .iter()
                    .map(|p| match p {
                        Value::String(s) => Ok(s.clone()),
                        p if matches!(p["type"].as_str(), None | Some("text" | "input_text")) => Ok(p["text"].as_str().unwrap_or("").to_string()),
                        p => Err(format!("扱えない内容: {}", p["type"])),
                    })
                    .collect::<Result<_, _>>()?,
                _ => return Err("content は文字列か配列".into()),
            };
            let reasoning = m["reasoning_content"].as_str().map(str::to_string);
            let mut tool_calls = vec![];
            for tc in m["tool_calls"].as_array().into_iter().flatten() {
                let f = &tc["function"];
                let name = f["name"].as_str().ok_or("ツール呼び出しに名前がない")?.to_string();
                let args = match &f["arguments"] {
                    Value::Null => json!({}),
                    Value::String(s) if s.trim().is_empty() => json!({}),
                    Value::String(s) => serde_json::from_str(s).map_err(|e| format!("{name} の引数が JSON ではない: {e}"))?,
                    v => v.clone(),
                };
                if !args.is_object() {
                    return Err(format!("{name} の引数がオブジェクトではない"));
                }
                if let Some(id) = tc["id"].as_str() {
                    names.insert(id.to_string(), name.clone());
                }
                tool_calls.push((name, args));
            }
            let name = m["name"].as_str().map(str::to_string).or_else(|| m["tool_call_id"].as_str().and_then(|id| names.get(id).cloned()));
            Ok(Msg { role, content, reasoning, name, tool_calls })
        })
        .collect()
}

/// ブラウザで開くチャットの画面。GET / で返す
const CHAT_HTML: &str = include_str!("chat.html");

/// OpenAI 互換の HTTP サーバーと、チャットの画面。
/// 接続ごとのスレッドがリクエストを読み、生成の要るものだけをこのスレッドに渡す。
/// 複数ストリームが同時に来たときは連続バッチ (Continuous Batching) で並列に生成し、1 本だけのときは下書きモデルで投機的デコードを行う
pub fn serve(engine: &mut Engine, addr: &str) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    eprintln!(
        "http://{addr}/ でチャットの画面、http://{addr}/v1 で API を待ち受け中 (POST /v1/chat/completions, GET /v1/models、最大 {} ストリーム同時)",
        engine.gpu.n_streams()
    );
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let s = match conn {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("接続を受けられない: {e}");
                    continue;
                }
            };
            let tx = tx.clone();
            std::thread::spawn(move || match handle(s, &tx) {
                // 何も送らないまま時間切れになった接続は、先読みの接続のことが多いので黙って閉じる
                Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {}
                Err(e) => eprintln!("接続のエラー: {e}"),
                Ok(()) => {}
            });
        }
    });
    serve_loop(engine, rx);
    Ok(())
}

const MAX_BODY: usize = 8 << 20;
const MAX_HEAD: usize = 64 << 10;
// 生成は1つずつなので、読まない接続が残ると後のリクエストが止まる。
// 読むのは接続ごとのスレッドなので、何も送らない接続 (ブラウザの先読みの接続など) は他を止めない
const IO_TIMEOUT: Duration = Duration::from_secs(30);

/// リクエストを読み、生成の要らないものはここで返す。chat/completions は tx で生成のスレッドに渡す
fn handle(mut s: TcpStream, tx: &mpsc::Sender<(TcpStream, Value)>) -> std::io::Result<()> {
    s.set_read_timeout(Some(IO_TIMEOUT))?;
    s.set_write_timeout(Some(IO_TIMEOUT))?;
    let Some((method, path, body)) = read_request(&s)? else {
        return respond(&mut s, 413, &err_json("本文が大きすぎる"));
    };
    if method.is_empty() {
        return Ok(()); // 何も送らずに閉じた接続 (ブラウザの先読みの接続など)
    }
    let route = path.split('?').next().unwrap_or("").trim_end_matches('/');
    match (method.as_str(), route) {
        ("GET", "" | "/index.html") => respond_raw(&mut s, 200, "text/html; charset=utf-8", CHAT_HTML),
        ("GET", "/v1/models") => respond(&mut s, 200, &json!({"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "octoling"}]})),
        ("POST", "/v1/chat/completions") => match serde_json::from_slice::<Value>(&body) {
            // 生成のスレッドが終わっていれば、接続は閉じるだけ
            Ok(req) => {
                _ = tx.send((s, req));
                Ok(())
            }
            Err(e) => respond(&mut s, 400, &err_json(&format!("JSON を読めない: {e}"))),
        },
        _ => respond(&mut s, 404, &err_json(&format!("{method} {path} はない"))),
    }
}

/// メソッド、パス、本文を読む。本文が MAX_BODY を超えるときは None。
/// 読む量はヘッダーと本文を合わせて MAX_HEAD + MAX_BODY までに抑える
fn read_request(s: &TcpStream) -> std::io::Result<Option<(String, String, Vec<u8>)>> {
    let mut r = BufReader::new(s.try_clone()?.take((MAX_HEAD + MAX_BODY) as u64));
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut it = line.split_whitespace();
    let (method, path) = (it.next().unwrap_or("").to_string(), it.next().unwrap_or("").to_string());
    let mut len = 0;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 || h.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':')
            && k.eq_ignore_ascii_case("content-length")
        {
            len = v.trim().parse().unwrap_or(0);
        }
    }
    if len > MAX_BODY {
        return Ok(None);
    }
    let mut body = vec![0; len];
    r.read_exact(&mut body)?;
    Ok(Some((method, path, body)))
}

fn err_json(msg: &str) -> Value {
    json!({"error": {"message": msg, "type": "invalid_request_error"}})
}

fn respond(s: &mut TcpStream, status: u16, v: &Value) -> std::io::Result<()> {
    respond_raw(s, status, "application/json", &v.to_string())
}

fn respond_raw(s: &mut TcpStream, status: u16, content_type: &str, body: &str) -> std::io::Result<()> {
    write!(s, "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", reason(status), body.len())
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        _ => "Error",
    }
}

/// モデルが書いたツール呼び出しの JSON を OpenAI の形にする。読めなければ None。
/// name が Some なら、JSON の name ではなくその名前を使う (tool_choice で関数を指定したとき)
fn tool_call(text: &str, id: String, index: usize, name: Option<&str>) -> Option<Value> {
    let v: Value = serde_json::from_str(text).ok()?;
    let args = v.get("args").filter(|a| a.is_object())?;
    Some(json!({"index": index, "id": id, "type": "function", "function": {"name": name.or_else(|| v["name"].as_str())?, "arguments": args.to_string()}}))
}

struct ParsedReq {
    prompt: Vec<u32>,
    params: Params,
    n: usize,
    forced: Option<String>,
    response_format: ResponseFormat,
    stream: bool,
    include_usage: bool,
    created: u64,
    id: String,
}

fn parse_chat_request(engine: &Engine, req: &Value) -> Result<ParsedReq, String> {
    let response_format = parse_response_format(&req["response_format"])?;
    let n = parse_n(&req["n"])?;
    let (logprobs, top_logprobs) = parse_logprobs(&req["logprobs"], &req["top_logprobs"])?;
    let presence_penalty = parse_penalty(&req["presence_penalty"], "presence_penalty")?;
    let frequency_penalty = parse_penalty(&req["frequency_penalty"], "frequency_penalty")?;
    let logit_bias = parse_logit_bias(&req["logit_bias"])?;
    let choice = parse_tool_choice(&req["tool_choice"])?;
    let mut tools = req["tools"].as_array().cloned().unwrap_or_default();
    match &choice {
        ToolChoice::None => tools.clear(),
        ToolChoice::Required if tools.is_empty() => return Err("tool_choice が required だが tools がない".into()),
        ToolChoice::Named(name) => {
            tools.retain(|t| t.get("function").unwrap_or(t)["name"].as_str() == Some(name.as_str()));
            if tools.is_empty() {
                return Err(format!("tool_choice の関数 {name} が tools にない"));
            }
        }
        _ => {}
    }
    let msgs = parse_messages(&req["messages"])?;
    let eff = effort(&req["reasoning_effort"])?;
    let mut prompt = engine.prompt(&msgs, &tools, eff)?;
    let first_tokens = match &choice {
        ToolChoice::Required => engine.force_tool_call(&mut prompt, &tools, None),
        ToolChoice::Named(name) => {
            engine.force_tool_call(&mut prompt, &tools, Some(name));
            None
        }
        _ => None,
    };
    let forced = match &choice {
        ToolChoice::Named(name) => Some(name.clone()),
        _ => None,
    };
    let max_ctx = engine.gpu.max_ctx();
    if prompt.is_empty() {
        return Err("プロンプトが空".into());
    }
    if prompt.len() >= max_ctx {
        return Err(format!("プロンプトが {} トークンあり、文脈長の上限 {max_ctx} を超えている", prompt.len()));
    }
    let num = |k: &str| req[k].as_f64();
    let stop = parse_stop(&req["stop"])?;
    let seed = req["seed"].as_u64().unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64);
    let params = Params {
        max_tokens: num("max_completion_tokens").or(num("max_tokens")).map_or(max_ctx, |n| n as usize),
        temperature: num("temperature").unwrap_or(1.0) as f32,
        top_p: num("top_p").unwrap_or(1.0) as f32,
        top_k: num("top_k").unwrap_or(0.0) as usize,
        seed,
        first_tokens,
        stop,
        logprobs,
        top_logprobs,
        presence_penalty,
        frequency_penalty,
        logit_bias,
    };
    let created = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
    let id = format!("chatcmpl-{created}{:x}", seed & 0xffffff);
    Ok(ParsedReq {
        prompt,
        params,
        n,
        forced,
        response_format,
        stream: req["stream"].as_bool() == Some(true),
        include_usage: req["stream_options"]["include_usage"].as_bool() == Some(true),
        created,
        id,
    })
}

enum Phase {
    Prefill { prompt: Vec<u32>, head: usize, head_saved: bool, t0: Instant },
    Decode { next: u32, next_lp: Option<TokenLogprob>, t0: Instant, steps: usize, t_draft: f64, t_verify: f64 },
}

const SSE_HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";

fn format_choice_logprobs(content: &[TokenLogprob], reasoning: &[TokenLogprob]) -> Value {
    let mut obj = json!({
        "content": content.iter().map(TokenLogprob::to_json).collect::<Vec<_>>(),
    });
    if !reasoning.is_empty() {
        obj["reasoning_content"] = json!(reasoning.iter().map(TokenLogprob::to_json).collect::<Vec<_>>());
    }
    obj
}

fn format_stream_logprobs(is_thinking: bool, lps: &[TokenLogprob]) -> Value {
    if is_thinking {
        json!({
            "content": Value::Null,
            "reasoning_content": lps.iter().map(TokenLogprob::to_json).collect::<Vec<_>>(),
        })
    } else {
        json!({
            "content": lps.iter().map(TokenLogprob::to_json).collect::<Vec<_>>(),
        })
    }
}

struct FinishedChoice {
    thinking: String,
    text: String,
    calls: Vec<Value>,
    content_lps: Vec<TokenLogprob>,
    reasoning_lps: Vec<TokenLogprob>,
    finish: String,
}

/// n > 1 のとき複数の候補セッションが共有する返答先
struct MultiReply {
    s: TcpStream,
    id: String,
    created: u64,
    include_usage: bool,
    stream: bool,
    want_logprobs: bool,
    response_format: ResponseFormat,
    n_total: usize,
    done: usize,
    completion_tokens: usize,
    broken: bool,
    choices: Vec<Option<FinishedChoice>>,
    stream_texts: Vec<(usize, String)>,
    deferred: Vec<Value>,
}

impl MultiReply {
    fn open(
        mut s: TcpStream,
        id: String,
        created: u64,
        n_total: usize,
        include_usage: bool,
        stream: bool,
        want_logprobs: bool,
        response_format: ResponseFormat,
    ) -> std::io::Result<Rc<RefCell<Self>>> {
        let mut deferred = Vec::new();
        if stream {
            if response_format != ResponseFormat::JsonObject {
                write!(s, "{SSE_HEAD}")?;
            }
            for idx in 0..n_total {
                let mut choice = json!({"index": idx, "delta": {"role": "assistant", "content": ""}, "finish_reason": Value::Null});
                if want_logprobs {
                    choice["logprobs"] = Value::Null;
                }
                let first = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                    "choices": [choice]});
                if response_format == ResponseFormat::JsonObject {
                    deferred.push(first);
                } else {
                    write!(s, "data: {first}\n\n")?;
                }
            }
            if response_format != ResponseFormat::JsonObject {
                s.flush()?;
            }
        }
        Ok(Rc::new(RefCell::new(Self {
            s,
            id,
            created,
            include_usage,
            stream,
            want_logprobs,
            response_format,
            n_total,
            done: 0,
            completion_tokens: 0,
            broken: false,
            choices: (0..n_total).map(|_| None).collect(),
            stream_texts: vec![(0, String::new()); n_total],
            deferred,
        })))
    }
}

enum Sink {
    Stream {
        s: TcpStream,
        id: String,
        created: u64,
        seed_low: u64,
        include_usage: bool,
        want_logprobs: bool,
        response_format: ResponseFormat,
        text: String,
        deferred: Vec<Value>,
        calls: usize,
    },
    Buffered {
        s: TcpStream,
        id: String,
        created: u64,
        seed_low: u64,
        want_logprobs: bool,
        response_format: ResponseFormat,
        thinking: String,
        text: String,
        calls: Vec<Value>,
        content_lps: Vec<TokenLogprob>,
        reasoning_lps: Vec<TokenLogprob>,
    },
    MultiChoice {
        choice_index: usize,
        seed_low: u64,
        thinking: String,
        text: String,
        calls: Vec<Value>,
        content_lps: Vec<TokenLogprob>,
        reasoning_lps: Vec<TokenLogprob>,
        stream_calls: usize,
        shared: Rc<RefCell<MultiReply>>,
    },
}

impl Sink {
    fn open_stream(
        mut s: TcpStream,
        id: String,
        created: u64,
        seed_low: u64,
        include_usage: bool,
        want_logprobs: bool,
        response_format: ResponseFormat,
    ) -> std::io::Result<Self> {
        let mut choice = json!({"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": Value::Null});
        if want_logprobs {
            choice["logprobs"] = Value::Null;
        }
        let first = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
            "choices": [choice]});
        let mut deferred = Vec::new();
        if response_format == ResponseFormat::JsonObject {
            deferred.push(first);
        } else {
            write!(s, "{SSE_HEAD}data: {first}\n\n")?;
            s.flush()?;
        }
        Ok(Self::Stream { s, id, created, seed_low, include_usage, want_logprobs, response_format, text: String::new(), deferred, calls: 0 })
    }

    fn new_multi_choice(choice_index: usize, seed_low: u64, shared: Rc<RefCell<MultiReply>>) -> Self {
        Self::MultiChoice {
            choice_index,
            seed_low,
            thinking: String::new(),
            text: String::new(),
            calls: Vec::new(),
            content_lps: Vec::new(),
            reasoning_lps: Vec::new(),
            stream_calls: 0,
            shared,
        }
    }

    fn emit_piece(&mut self, piece: Piece, lps: Vec<TokenLogprob>, forced: Option<&str>) -> bool {
        match self {
            Self::Stream { s, id, created, seed_low, want_logprobs, response_format, text, deferred, calls, .. } => {
                let mut is_thinking = false;
                let delta = match piece {
                    Piece::Thinking(t) => {
                        is_thinking = true;
                        json!({"reasoning_content": t})
                    }
                    Piece::Text(t) => {
                        if *response_format == ResponseFormat::JsonObject {
                            *text += &t;
                        }
                        json!({"content": t})
                    }
                    Piece::Tool(t) => {
                        let cid = format!("call_{created:x}{seed_low:x}_{calls}");
                        match tool_call(&t, cid, *calls, forced) {
                            Some(c) => {
                                *calls += 1;
                                json!({"tool_calls": [c]})
                            }
                            None => {
                                if *response_format == ResponseFormat::JsonObject {
                                    *text += &t;
                                }
                                json!({"content": t})
                            }
                        }
                    }
                };
                let mut choice = json!({"index": 0, "delta": delta, "finish_reason": Value::Null});
                if *want_logprobs {
                    choice["logprobs"] = format_stream_logprobs(is_thinking, &lps);
                }
                let chunk = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                    "choices": [choice]});
                if *response_format == ResponseFormat::JsonObject {
                    deferred.push(chunk);
                    true
                } else {
                    write!(s, "data: {chunk}\n\n").and_then(|_| s.flush()).is_ok()
                }
            }
            Self::Buffered { created, seed_low, want_logprobs, thinking, text, calls, content_lps, reasoning_lps, .. } => {
                match piece {
                    Piece::Thinking(t) => {
                        *thinking += &t;
                        if *want_logprobs {
                            reasoning_lps.extend(lps);
                        }
                    }
                    Piece::Text(t) => {
                        *text += &t;
                        if *want_logprobs {
                            content_lps.extend(lps);
                        }
                    }
                    Piece::Tool(t) => {
                        let cid = format!("call_{created:x}{seed_low:x}_{}", calls.len());
                        match tool_call(&t, cid, calls.len(), forced) {
                            Some(c) => calls.push(c),
                            None => *text += &t,
                        }
                        if *want_logprobs {
                            content_lps.extend(lps);
                        }
                    }
                }
                true
            }
            Self::MultiChoice { choice_index, seed_low, thinking, text, calls, content_lps, reasoning_lps, stream_calls, shared } => {
                let mut sh = shared.borrow_mut();
                if sh.broken {
                    return false;
                }
                if sh.stream {
                    let mut is_thinking = false;
                    let delta = match piece {
                        Piece::Thinking(t) => {
                            is_thinking = true;
                            json!({"reasoning_content": t})
                        }
                        Piece::Text(t) => {
                            if sh.response_format == ResponseFormat::JsonObject {
                                *text += &t;
                            }
                            json!({"content": t})
                        }
                        Piece::Tool(t) => {
                            let cid = format!("call_{:x}{seed_low:x}_{choice_index}_{stream_calls}", sh.created);
                            match tool_call(&t, cid, *stream_calls, forced) {
                                Some(c) => {
                                    *stream_calls += 1;
                                    json!({"tool_calls": [c]})
                                }
                                None => {
                                    if sh.response_format == ResponseFormat::JsonObject {
                                        *text += &t;
                                    }
                                    json!({"content": t})
                                }
                            }
                        }
                    };
                    let mut choice = json!({"index": *choice_index, "delta": delta, "finish_reason": Value::Null});
                    if sh.want_logprobs {
                        choice["logprobs"] = format_stream_logprobs(is_thinking, &lps);
                    }
                    let chunk = json!({"id": sh.id, "object": "chat.completion.chunk", "created": sh.created, "model": MODEL_ID,
                        "choices": [choice]});
                    if sh.response_format == ResponseFormat::JsonObject {
                        sh.deferred.push(chunk);
                        true
                    } else if write!(sh.s, "data: {chunk}\n\n").and_then(|_| sh.s.flush()).is_ok() {
                        true
                    } else {
                        sh.broken = true;
                        false
                    }
                } else {
                    match piece {
                        Piece::Thinking(t) => {
                            *thinking += &t;
                            if sh.want_logprobs {
                                reasoning_lps.extend(lps);
                            }
                        }
                        Piece::Text(t) => {
                            *text += &t;
                            if sh.want_logprobs {
                                content_lps.extend(lps);
                            }
                        }
                        Piece::Tool(t) => {
                            let cid = format!("call_{:x}{seed_low:x}_{choice_index}_{}", sh.created, calls.len());
                            match tool_call(&t, cid, calls.len(), forced) {
                                Some(c) => calls.push(c),
                                None => *text += &t,
                            }
                            if sh.want_logprobs {
                                content_lps.extend(lps);
                            }
                        }
                    }
                    true
                }
            }
        }
    }

    fn finish(self, finish: &str, n_prompt: usize, n_gen: usize) {
        let usage = json!({"prompt_tokens": n_prompt, "completion_tokens": n_gen, "total_tokens": n_prompt + n_gen});
        match self {
            Self::Stream { mut s, id, created, include_usage, want_logprobs, response_format, text, deferred, calls, .. } => {
                if response_format == ResponseFormat::JsonObject && (calls == 0 || !text.trim().is_empty()) {
                    if let Err(msg) = validate_json_object(&text) {
                        let _ = respond(&mut s, 400, &err_json(&msg));
                        return;
                    }
                    let _ = write!(s, "{SSE_HEAD}");
                    for chunk in deferred {
                        let _ = write!(s, "data: {chunk}\n\n");
                    }
                }
                let finish = if calls > 0 && finish == "stop" { "tool_calls" } else { finish };
                let mut choice = json!({"index": 0, "delta": {}, "finish_reason": finish});
                if want_logprobs {
                    choice["logprobs"] = Value::Null;
                }
                let end = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                    "choices": [choice]});
                let _ = write!(s, "data: {end}\n\n");
                if include_usage {
                    let u = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID, "choices": [], "usage": usage});
                    let _ = write!(s, "data: {u}\n\n");
                }
                let _ = write!(s, "data: [DONE]\n\n");
                let _ = s.flush();
            }
            Self::Buffered { mut s, id, created, want_logprobs, response_format, thinking, text, calls, content_lps, reasoning_lps, .. } => {
                if response_format == ResponseFormat::JsonObject
                    && (calls.is_empty() || !text.trim().is_empty())
                    && let Err(msg) = validate_json_object(&text)
                {
                    let _ = respond(&mut s, 400, &err_json(&msg));
                    return;
                }
                let mut msg = json!({"role": "assistant", "content": text});
                if !thinking.is_empty() {
                    msg["reasoning_content"] = json!(thinking);
                }
                let finish = if calls.is_empty() || finish != "stop" { finish } else { "tool_calls" };
                if !calls.is_empty() {
                    msg["tool_calls"] = json!(calls);
                }
                let mut choice = json!({"index": 0, "message": msg, "finish_reason": finish});
                if want_logprobs {
                    choice["logprobs"] = format_choice_logprobs(&content_lps, &reasoning_lps);
                }
                let _ = respond(
                    &mut s,
                    200,
                    &json!({"id": id, "object": "chat.completion", "created": created, "model": MODEL_ID,
                    "choices": [choice], "usage": usage}),
                );
            }
            Self::MultiChoice { choice_index, thinking, text, calls, content_lps, reasoning_lps, stream_calls, shared, .. } => {
                let mut sh = shared.borrow_mut();
                sh.completion_tokens += n_gen;
                sh.done += 1;
                if sh.stream {
                    let finish_reason = if stream_calls > 0 && finish == "stop" { "tool_calls" } else { finish };
                    let mut choice = json!({"index": choice_index, "delta": {}, "finish_reason": finish_reason});
                    if sh.want_logprobs {
                        choice["logprobs"] = Value::Null;
                    }
                    let end = json!({"id": sh.id, "object": "chat.completion.chunk", "created": sh.created, "model": MODEL_ID,
                        "choices": [choice]});
                    if sh.response_format == ResponseFormat::JsonObject {
                        sh.stream_texts[choice_index] = (stream_calls, text);
                        sh.deferred.push(end);
                    } else if !sh.broken && write!(sh.s, "data: {end}\n\n").and_then(|_| sh.s.flush()).is_err() {
                        sh.broken = true;
                    }
                    if sh.done == sh.n_total && !sh.broken {
                        if sh.response_format == ResponseFormat::JsonObject {
                            for (c_count, c_text) in &sh.stream_texts {
                                if (*c_count == 0 || !c_text.trim().is_empty())
                                    && let Err(msg) = validate_json_object(c_text)
                                {
                                    let _ = respond(&mut sh.s, 400, &err_json(&msg));
                                    return;
                                }
                            }
                            let _ = write!(sh.s, "{SSE_HEAD}");
                            let deferred = std::mem::take(&mut sh.deferred);
                            for chunk in deferred {
                                let _ = write!(sh.s, "data: {chunk}\n\n");
                            }
                        }
                        if sh.include_usage {
                            let total_usage = json!({
                                "prompt_tokens": n_prompt,
                                "completion_tokens": sh.completion_tokens,
                                "total_tokens": n_prompt + sh.completion_tokens,
                            });
                            let u = json!({"id": sh.id, "object": "chat.completion.chunk", "created": sh.created, "model": MODEL_ID, "choices": [], "usage": total_usage});
                            let _ = write!(sh.s, "data: {u}\n\n");
                        }
                        let _ = write!(sh.s, "data: [DONE]\n\n");
                        let _ = sh.s.flush();
                    }
                } else {
                    sh.choices[choice_index] = Some(FinishedChoice { thinking, text, calls, content_lps, reasoning_lps, finish: finish.to_string() });
                    if sh.done == sh.n_total {
                        if sh.response_format == ResponseFormat::JsonObject {
                            for ch in sh.choices.iter().flatten() {
                                if (ch.calls.is_empty() || !ch.text.trim().is_empty())
                                    && let Err(msg) = validate_json_object(&ch.text)
                                {
                                    let _ = respond(&mut sh.s, 400, &err_json(&msg));
                                    return;
                                }
                            }
                        }
                        let want_lp = sh.want_logprobs;
                        let mut out_choices = Vec::with_capacity(sh.n_total);
                        for (idx, item) in sh.choices.iter_mut().enumerate() {
                            let ch = item.take().expect("候補が欠けている");
                            let mut msg = json!({"role": "assistant", "content": ch.text});
                            if !ch.thinking.is_empty() {
                                msg["reasoning_content"] = json!(ch.thinking);
                            }
                            let finish_reason = if ch.calls.is_empty() || ch.finish != "stop" { ch.finish.as_str() } else { "tool_calls" };
                            if !ch.calls.is_empty() {
                                msg["tool_calls"] = json!(ch.calls);
                            }
                            let mut c_obj = json!({"index": idx, "message": msg, "finish_reason": finish_reason});
                            if want_lp {
                                c_obj["logprobs"] = format_choice_logprobs(&ch.content_lps, &ch.reasoning_lps);
                            }
                            out_choices.push(c_obj);
                        }
                        let total_usage = json!({
                            "prompt_tokens": n_prompt,
                            "completion_tokens": sh.completion_tokens,
                            "total_tokens": n_prompt + sh.completion_tokens,
                        });
                        let body = json!({"id": sh.id, "object": "chat.completion", "created": sh.created, "model": MODEL_ID,
                            "choices": out_choices, "usage": total_usage});
                        let _ = respond(&mut sh.s, 200, &body);
                    }
                }
            }
        }
    }
}

struct SiblingSpec {
    params: Params,
    forced: Option<String>,
    tool_mode: bool,
    sink: Sink,
}

struct SharedPrefill {
    tokens: Vec<u32>,
    snap: KvSnap,
    logits: Vec<f32>,
}

struct ReadySibling {
    base: Rc<SharedPrefill>,
    spec: SiblingSpec,
}

struct Session {
    si: usize,
    params: Params,
    forced: Option<String>,
    n_prompt: usize,
    reused: usize,
    reused_tier: Option<KvTier>,
    t_prefill: f64,
    out: Out,
    rng: u64,
    greedy: bool,
    n_gen: usize,
    tokens_since_resume: usize,
    /// GPU KV (`engine.cached[si][n_prompt..]`) に確定済みの生成トークンの出現回数 (`Phase::Decode::next` は未加算)
    gen_counts: HashMap<u32, u32>,
    /// 前回退避したスナップショットの global KV / QSA 増分ベース (`fixed` は空)
    saved_snap: Option<KvSnap>,
    phase: Phase,
    siblings: Vec<SiblingSpec>,
    sink: Sink,
}

struct PausedSession {
    sess: Session,
    tokens: Vec<u32>,
    kv: PausedKv,
    /// 退避した時点の `decode_step` (待ちステップ数を測ってバケツリレー退避を防ぐ)
    paused_at: u64,
}

impl Session {
    fn set_next(&mut self, tok: u32, lp: Option<TokenLogprob>) {
        if let Phase::Decode { next, next_lp, .. } = &mut self.phase {
            *next = tok;
            *next_lp = lp;
        }
    }

    fn record_token(&mut self, tok: u32) {
        if self.params.has_penalties() {
            *self.gen_counts.entry(tok).or_insert(0) += 1;
        }
    }

    fn pick(&mut self, tok: &Tokenizer, logits: &[f32]) -> (u32, Option<TokenLogprob>) {
        pick_with_logprob(tok, logits, &self.params, self.greedy, &mut self.rng)
    }

    fn pick_modified(&mut self, tok: &Tokenizer, logits: &mut [f32]) -> (u32, Option<TokenLogprob>) {
        if self.params.has_logit_mods() {
            apply_logit_mods(logits, &self.params, &self.gen_counts);
        }
        self.pick(tok, logits)
    }

    fn sample(&mut self, logits: &[f32]) -> u32 {
        sample(logits, &self.params, &mut self.rng)
    }
}

fn pick_free_slot(engine: &Engine, active: &[Session], target: &[u32], allow_exact: bool) -> usize {
    let mut used = [false; SPEC_T];
    for s in active {
        used[s.si] = true;
    }
    (0..engine.gpu.n_streams())
        .filter(|&si| !used[si])
        .max_by_key(|&si| {
            let cached = &engine.cached[si];
            let live = if allow_exact {
                if cached == target { target.len() } else { 0 }
            } else if target.len() > cached.len() && target.starts_with(cached) {
                cached.len()
            } else {
                0
            };
            let common = cached.iter().zip(target).take_while(|(a, b)| a == b).count();
            let not_draft_owner = usize::from(!engine.draft_owner.is_some_and(|(o, _)| o == si));
            (live, common, not_draft_owner, usize::MAX - si)
        })
        .expect("空きスロットがない")
}

/// 退避 (preemption) すべきアクティブセッションのインデックスを返す。
/// - `pending` (新規待機) があるときは `tokens_since_resume >= swap_quantum` のうち最大のものを選ぶ。
/// - `pending` が空で `paused` (退避済み) だけがあるときは、最も古い `paused` が少なくとも
///   `swap_quantum` デコードステップ待ってから入れ替え、複数スロットが 1 ステップおきに連鎖退避するのを防ぐ。
fn pick_preempt_victim(
    active_decode_tokens: impl Iterator<Item = (usize, usize)>,
    active_len: usize,
    max_streams: usize,
    has_pending: bool,
    oldest_paused_at: Option<u64>,
    decode_step: u64,
    swap_quantum: usize,
) -> Option<usize> {
    if swap_quantum == 0 || active_len < max_streams {
        return None;
    }
    let need_swap = has_pending || oldest_paused_at.is_some_and(|at| decode_step.saturating_sub(at) >= swap_quantum as u64);
    if !need_swap {
        return None;
    }
    active_decode_tokens.filter(|&(_, tok)| tok >= swap_quantum).max_by_key(|&(_, tok)| tok).map(|(i, _)| i)
}

fn finalize_session(engine: &Engine, mut sess: Session, mut finish: &'static str) {
    if sess.out.stop_matched {
        sess.out.clear_unemitted();
    }
    let forced = sess.forced.as_deref();
    let sink = &mut sess.sink;
    engine.flush(&mut sess.out, true, &mut |p, lps| sink.emit_piece(p, lps, forced));
    if sess.out.stop_matched {
        finish = "stop";
    }
    let (dt, spec) = match sess.phase {
        Phase::Decode { t0, steps, t_draft, t_verify, .. } => {
            let dt = t0.elapsed().as_secs_f64();
            let spec = if steps > 0 {
                let k = 1e3 / steps as f64;
                format!(", {:.2} tokens per verify, draft {:.1} ms + verify {:.1} ms per step", sess.n_gen as f64 / steps as f64, t_draft * k, t_verify * k)
            } else {
                String::new()
            };
            (dt, spec)
        }
        Phase::Prefill { .. } => (0.0, String::new()),
    };
    let slot_tag = if engine.gpu.n_streams() > 1 { format!("[slot {}] ", sess.si) } else { String::new() };
    let rate = if dt > 0.0 { sess.n_gen as f64 / dt } else { 0.0 };
    let from = sess.reused_tier.map_or(String::new(), |t| format!(" from {}", t.label()));
    eprintln!(
        "{slot_tag}prompt {} tokens ({} reused{from}, prefill {:.0} ms), generated {} tokens ({rate:.1} tok/s{spec}), {finish}",
        sess.n_prompt,
        sess.reused,
        sess.t_prefill * 1e3,
        sess.n_gen
    );
    sess.sink.finish(finish, sess.n_prompt, sess.n_gen);
}

fn activate_sibling(engine: &mut Engine, active: &mut Vec<Session>, sib: ReadySibling) {
    let si = pick_free_slot(engine, active, &sib.base.tokens, true);
    let vram_intact = engine.cached[si] == sib.base.tokens && engine.gpu.stream_pos(si) == sib.base.tokens.len();
    if !vram_intact {
        engine.evict_slot(si);
        let keep = engine.cached[si].iter().zip(&sib.base.snap.tokens).take_while(|(a, b)| a == b).count();
        engine.gpu.load_kv_stream(si, None, &sib.base.snap, keep);
        engine.cached[si].clone_from(&sib.base.tokens);
    }
    engine.slot_saved[si] = true;
    if engine.draft_owner.is_some_and(|(o, _)| o == si) {
        engine.draft_owner = None;
    }
    let n_prompt = sib.base.tokens.len();
    let greedy = sib.spec.params.temperature <= 0.0 || sib.spec.params.top_k == 1;
    let mut rng = sib.spec.params.seed | 1;
    let (next, next_lp) = pick_with_logprob(&engine.tok, &sib.base.logits, &sib.spec.params, greedy, &mut rng);
    let out = Out::new(if sib.spec.tool_mode { Mode::Tool } else { Mode::None }, sib.spec.params.stop.clone());
    active.push(Session {
        si,
        params: sib.spec.params,
        forced: sib.spec.forced,
        n_prompt,
        reused: n_prompt,
        reused_tier: Some(KvTier::Ram),
        t_prefill: 0.0,
        out,
        rng,
        greedy,
        n_gen: 0,
        tokens_since_resume: 0,
        gen_counts: HashMap::new(),
        saved_snap: None,
        phase: Phase::Decode { next, next_lp, t0: Instant::now(), steps: 0, t_draft: 0.0, t_verify: 0.0 },
        siblings: Vec::new(),
        sink: sib.spec.sink,
    });
}

fn serve_loop(engine: &mut Engine, rx: mpsc::Receiver<(TcpStream, Value)>) {
    let mut pending: VecDeque<(TcpStream, Value)> = VecDeque::new();
    let mut pending_siblings: VecDeque<ReadySibling> = VecDeque::new();
    let mut paused: VecDeque<PausedSession> = VecDeque::new();
    let mut active: Vec<Session> = Vec::new();
    let mut decode_step: u64 = 0;
    let max_ctx = engine.gpu.max_ctx();
    let max_streams = engine.gpu.n_streams();
    // 同時接続が max_streams を超えたとき、このトークン数ごとにアクティブ枠を RAM/SSD へ退避して待機ストリームへ譲る (0 で無効)
    let swap_quantum = std::env::var("OCTO_SWAP_TOKENS").ok().map_or(256usize, |s| s.parse().expect("OCTO_SWAP_TOKENS は数"));

    loop {
        engine.kv.poll();
        if active.is_empty() && pending.is_empty() && pending_siblings.is_empty() && paused.is_empty() {
            engine.fixed_pool.clear();
            match rx.recv() {
                Ok(item) => pending.push_back(item),
                Err(_) => break,
            }
        }
        while let Ok(item) = rx.try_recv() {
            pending.push_back(item);
        }

        // 待機中/退避中のリクエストがあり全スロット埋まっているなら、一定トークン進んだストリームを RAM/SSD へ退避して枠を譲る
        if let Some(vidx) = pick_preempt_victim(
            active.iter().enumerate().filter_map(|(i, s)| matches!(s.phase, Phase::Decode { .. }).then_some((i, s.tokens_since_resume))),
            active.len(),
            max_streams,
            !pending.is_empty() || !pending_siblings.is_empty(),
            paused.front().map(|p| p.paused_at),
            decode_step,
            swap_quantum,
        ) {
            let t_swap = Instant::now();
            let mut sess = active.remove(vidx);
            let si = sess.si;
            // VRAM スロットのトークン列は消さずに残し、次のロード時の共通プレフィックス再利用 (`keep`) に活かす
            let tokens = engine.cached[si].clone();
            let mut snap = sess.saved_snap.take().filter(|s| tokens.starts_with(&s.tokens)).unwrap_or_else(|| engine.kv.take_base(&tokens));
            if snap.fixed.is_empty()
                && let Some(buf) = engine.fixed_pool.pop()
            {
                snap.fixed = buf;
            }
            let save_draft = max_streams == 1 && engine.draft.is_some() && engine.draft_owner == Some((si, tokens.len()));
            let d = engine.draft.as_ref().filter(|_| save_draft);
            engine.gpu.save_kv_stream(si, d, &mut snap, &tokens);
            engine.slot_saved[si] = true;
            if engine.draft_owner.is_some_and(|(o, _)| o == si) {
                engine.draft_owner = None;
            }
            let ram_max = engine.kv.ram_max();
            let paused_only_ram: usize = paused.iter().map(|p| p.kv.ram_bytes()).sum();
            let mut active_saved_ram: usize = active.iter().filter_map(|s| s.saved_snap.as_ref()).map(KvSnap::bytes).sum();
            if ram_max > 0 && paused_only_ram + active_saved_ram + snap.bytes() > ram_max {
                for s in &mut active {
                    if let Some(old) = s.saved_snap.take() {
                        active_saved_ram = active_saved_ram.saturating_sub(old.bytes());
                        if paused_only_ram + active_saved_ram + snap.bytes() <= ram_max {
                            break;
                        }
                    }
                }
            }
            let kv = engine.kv.offload_paused(snap, paused_only_ram + active_saved_ram);
            eprintln!(
                "[slot {si}] 退避 (pos {}, {} tok 生成済み → {}, {:.0} ms)",
                tokens.len(),
                sess.n_gen,
                kv.tier_label(),
                t_swap.elapsed().as_secs_f64() * 1e3
            );
            sess.tokens_since_resume = 0;
            paused.push_back(PausedSession { sess, tokens, kv, paused_at: decode_step });
        }

        // 空いているストリームスロットへ、まず n>1 の派生候補、次に新規待機 (pending)、最後に退避済み (paused) を割り当てる
        while active.len() < max_streams {
            if let Some(sib) = pending_siblings.pop_front() {
                activate_sibling(engine, &mut active, sib);
            } else if let Some((mut s, req)) = pending.pop_front() {
                let parsed = match parse_chat_request(engine, &req) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = respond(&mut s, 400, &err_json(&e));
                        continue;
                    }
                };
                let base_seed = parsed.params.seed;
                let seed_low = base_seed & 0xffffff;
                let want_lp = parsed.params.logprobs;
                let tool_mode = parsed.prompt.last() == Some(&engine.sp.invoke_tool);
                let (sink, siblings) = if parsed.n == 1 {
                    let sk = if parsed.stream {
                        match Sink::open_stream(s, parsed.id, parsed.created, seed_low, parsed.include_usage, want_lp, parsed.response_format) {
                            Ok(sk) => sk,
                            Err(e) => {
                                eprintln!("接続のエラー: {e}");
                                continue;
                            }
                        }
                    } else {
                        Sink::Buffered {
                            s,
                            id: parsed.id,
                            created: parsed.created,
                            seed_low,
                            want_logprobs: want_lp,
                            response_format: parsed.response_format,
                            thinking: String::new(),
                            text: String::new(),
                            calls: vec![],
                            content_lps: vec![],
                            reasoning_lps: vec![],
                        }
                    };
                    (sk, Vec::new())
                } else {
                    let shared =
                        match MultiReply::open(s, parsed.id, parsed.created, parsed.n, parsed.include_usage, parsed.stream, want_lp, parsed.response_format) {
                            Ok(sh) => sh,
                            Err(e) => {
                                eprintln!("接続のエラー: {e}");
                                continue;
                            }
                        };
                    let mut sibs = Vec::with_capacity(parsed.n - 1);
                    for idx in 1..parsed.n {
                        let mut p_i = parsed.params.clone();
                        p_i.seed = derive_seed(base_seed, idx);
                        let sl = p_i.seed & 0xffffff;
                        sibs.push(SiblingSpec {
                            params: p_i,
                            forced: parsed.forced.clone(),
                            tool_mode,
                            sink: Sink::new_multi_choice(idx, sl, Rc::clone(&shared)),
                        });
                    }
                    (Sink::new_multi_choice(0, seed_low, shared), sibs)
                };
                let si = pick_free_slot(engine, &active, &parsed.prompt, false);
                let allow_draft = parsed.n == 1 && (max_streams == 1 || (active.is_empty() && paused.is_empty() && pending_siblings.is_empty()));
                let (reused, reused_tier) = engine.prepare_slot(si, &parsed.prompt, allow_draft);
                let head = parsed.prompt.iter().position(|&t| t == engine.sp.user).unwrap_or(0);
                let out = Out::new(if tool_mode { Mode::Tool } else { Mode::None }, parsed.params.stop.clone());
                let greedy = parsed.params.temperature <= 0.0 || parsed.params.top_k == 1;
                let rng = parsed.params.seed | 1;
                let n_prompt = parsed.prompt.len();
                active.push(Session {
                    si,
                    params: parsed.params,
                    forced: parsed.forced,
                    n_prompt,
                    reused,
                    reused_tier,
                    t_prefill: 0.0,
                    out,
                    rng,
                    greedy,
                    n_gen: 0,
                    tokens_since_resume: 0,
                    gen_counts: HashMap::new(),
                    saved_snap: None,
                    phase: Phase::Prefill { prompt: parsed.prompt, head, head_saved: head <= reused, t0: Instant::now() },
                    siblings,
                    sink,
                });
            } else if let Some(mut p) = paused.pop_front() {
                let t_resume = Instant::now();
                let si = pick_free_slot(engine, &active, &p.tokens, true);
                let vram_intact = engine.cached[si] == p.tokens && engine.gpu.stream_pos(si) == p.tokens.len();
                let (tier, restored_snap, was_ram) = if vram_intact {
                    if engine.draft_owner != Some((si, p.tokens.len())) && engine.draft_owner.is_some_and(|(o, _)| o == si) {
                        engine.draft_owner = None;
                    }
                    match p.kv {
                        PausedKv::Ram(snap) => ("VRAM", Some(snap), true),
                        PausedKv::Disk(_) => ("VRAM", None, false),
                    }
                } else {
                    let was_ram = matches!(p.kv, PausedKv::Ram(_));
                    let Some((snap, tier)) = engine.kv.reload_paused(p.kv) else {
                        eprintln!("退避した KV の復元に失敗したためストリームを終了");
                        finalize_session(engine, p.sess, "stop");
                        continue;
                    };
                    engine.evict_slot(si);
                    let keep = engine.cached[si].iter().zip(&snap.tokens).take_while(|(a, b)| a == b).count();
                    let restore_draft = max_streams == 1;
                    let restored = engine.gpu.load_kv_stream(si, if restore_draft { engine.draft.as_mut() } else { None }, &snap, keep);
                    engine.cached[si] = p.tokens;
                    if restore_draft {
                        engine.draft_owner = restored.then_some((si, snap.tokens.len()));
                    } else if engine.draft_owner.is_some_and(|(o, _)| o == si) {
                        engine.draft_owner = None;
                    }
                    (tier, Some(snap), was_ram)
                };
                engine.slot_saved[si] = false;
                if let Some(mut snap) = restored_snap {
                    let fixed = std::mem::take(&mut snap.fixed);
                    if !fixed.is_empty() && engine.fixed_pool.len() < 2 {
                        engine.fixed_pool.push(fixed);
                    }
                    let ram_max = engine.kv.ram_max();
                    let keep_bytes = snap.bytes();
                    let saved_ram: usize = active.iter().filter_map(|s| s.saved_snap.as_ref()).map(KvSnap::bytes).sum();
                    let paused_ram: usize = paused.iter().map(|p| p.kv.ram_bytes()).sum();
                    if was_ram
                        && ram_max > 0
                        && (!paused.is_empty() || !pending.is_empty() || !pending_siblings.is_empty())
                        && paused_ram + saved_ram + keep_bytes <= ram_max
                    {
                        p.sess.saved_snap = Some(snap);
                    }
                }
                p.sess.si = si;
                p.sess.tokens_since_resume = 0;
                eprintln!("[slot {si}] 再開 (pos {}, {tier} から復元, {:.0} ms)", engine.cached[si].len(), t_resume.elapsed().as_secs_f64() * 1e3);
                active.push(p.sess);
            } else {
                break;
            }
        }

        if active.is_empty() {
            continue;
        }

        // Prefill 中のストリームがあれば 1 チャンクだけ進める (他ストリームの decode と交互に回す)
        if let Some(pidx) = active.iter().position(|s| matches!(s.phase, Phase::Prefill { .. })) {
            let si = active[pidx].si;
            let done = engine.cached[si].len();
            let step = engine.gpu.prefill_chunk();
            let (end, is_final, save_head) = match &active[pidx].phase {
                Phase::Prefill { prompt, head, head_saved, .. } => {
                    if !*head_saved && *head > done {
                        let e = (*head).min(done + step);
                        (e, false, e == *head)
                    } else {
                        let e = prompt.len().min(done + step);
                        (e, e == prompt.len(), false)
                    }
                }
                Phase::Decode { .. } => unreachable!(),
            };
            let sync_draft = active[pidx].siblings.is_empty()
                && (max_streams == 1 || (active.len() == 1 && paused.is_empty() && pending_siblings.is_empty()))
                && engine.draft.is_some()
                && engine.draft_owner == Some((si, done));
            let logits = {
                let prompt = match &active[pidx].phase {
                    Phase::Prefill { prompt, .. } => prompt,
                    Phase::Decode { .. } => unreachable!(),
                };
                let draft = &mut engine.draft;
                engine.gpu.prefill_stream_chunk(si, &prompt[done..end], is_final, |g, n| {
                    if sync_draft && let Some(d) = draft {
                        d.add_ctx(g, n);
                    }
                })
            };
            let prompt_slice = match &active[pidx].phase {
                Phase::Prefill { prompt, .. } => prompt[done..end].to_vec(),
                Phase::Decode { .. } => unreachable!(),
            };
            engine.cached[si].extend_from_slice(&prompt_slice);
            engine.slot_saved[si] = false;
            if sync_draft {
                engine.draft_owner = Some((si, end));
            } else if engine.draft_owner.is_some_and(|(o, _)| o == si) {
                engine.draft_owner = None;
            }
            if save_head {
                let head_toks = engine.cached[si].clone();
                engine.remember_stream(si, &head_toks, true);
                if let Phase::Prefill { head_saved, .. } = &mut active[pidx].phase {
                    *head_saved = true;
                }
            }
            if is_final {
                let mut logits = logits.unwrap();
                if let Some(allowed) = &active[pidx].params.first_tokens {
                    mask_logits(&mut logits, allowed);
                }
                debug_assert!(active[pidx].gen_counts.is_empty());
                if active[pidx].params.has_logit_mods() {
                    apply_logit_mods(&mut logits, &active[pidx].params, &active[pidx].gen_counts);
                }
                let t_prefill = match &active[pidx].phase {
                    Phase::Prefill { t0, .. } => t0.elapsed().as_secs_f64(),
                    Phase::Decode { .. } => 0.0,
                };
                active[pidx].t_prefill = t_prefill;
                let full_prompt = engine.cached[si].clone();
                engine.remember_stream(si, &full_prompt, false);
                let (next, next_lp) = active[pidx].pick(&engine.tok, &logits);
                active[pidx].phase = Phase::Decode { next, next_lp, t0: Instant::now(), steps: 0, t_draft: 0.0, t_verify: 0.0 };
                let siblings = std::mem::take(&mut active[pidx].siblings);
                if siblings.is_empty()
                    && active.len() == 1
                    && paused.is_empty()
                    && pending_siblings.is_empty()
                    && let Some(sfx) = engine.suffix.as_mut()
                {
                    sfx.reset();
                    let hist: Vec<i32> = full_prompt.iter().map(|&t| t as i32).collect();
                    sfx.append(&hist);
                    engine.draft_owner = Some((si, full_prompt.len()));
                }
                if !siblings.is_empty() {
                    let mut snap = KvSnap::default();
                    engine.gpu.save_kv_stream(si, None, &mut snap, &full_prompt);
                    let base = Rc::new(SharedPrefill { tokens: full_prompt, snap, logits });
                    for spec in siblings {
                        pending_siblings.push_back(ReadySibling { base: Rc::clone(&base), spec });
                    }
                    while active.len() < max_streams
                        && let Some(sib) = pending_siblings.pop_front()
                    {
                        activate_sibling(engine, &mut active, sib);
                    }
                }
            }
            if !active.iter().any(|s| matches!(s.phase, Phase::Decode { .. })) {
                continue;
            }
        }

        // 1 本だけ稼働中で下書きモデル (または SuffixDrafter) が同期済みなら、投機的デコードを 1 ステップ進める
        if active.len() == 1
            && matches!(active[0].phase, Phase::Decode { .. })
            && (engine.draft.is_some() || engine.suffix.is_some())
            && engine.draft_owner == Some((active[0].si, engine.gpu.stream_pos(active[0].si)))
        {
            let si = active[0].si;
            let pos = engine.gpu.stream_pos(si);
            let done_reason = {
                let sess = &mut active[0];
                let next = match sess.phase {
                    Phase::Decode { next, .. } => next,
                    Phase::Prefill { .. } => unreachable!(),
                };
                if sess.n_gen >= sess.params.max_tokens || pos >= max_ctx {
                    Some("length")
                } else if next == engine.sp.end_sampling {
                    sess.n_gen += 1;
                    Some("stop")
                } else {
                    None
                }
            };
            if let Some(reason) = done_reason {
                let sess = active.remove(0);
                finalize_session(engine, sess, reason);
                continue;
            }
            let (next, first_lp, room, greedy, want_lp, top_lp, has_mods) = {
                let sess = &mut active[0];
                let (next, first_lp) = match &mut sess.phase {
                    Phase::Decode { next, next_lp, .. } => (*next, next_lp.take()),
                    Phase::Prefill { .. } => unreachable!(),
                };
                let room = (sess.params.max_tokens - sess.n_gen).min(max_ctx - pos).min(SPEC_T);
                (next, first_lp, room, sess.greedy, sess.params.logprobs, sess.params.top_logprobs, sess.params.has_logit_mods())
            };
            let mut chunk = vec![next];
            let mut chunk_lps: Vec<Option<TokenLogprob>> = Vec::with_capacity(SPEC_T);
            chunk_lps.push(first_lp);
            let tm = Instant::now();
            if let Some(d) = engine.draft.as_mut() {
                chunk.extend(d.draft(&engine.gpu, next, room - 1));
            } else if let Some(sfx) = engine.suffix.as_mut() {
                sfx.append(&[next as i32]);
                chunk.extend(sfx.propose(room - 1).into_iter().map(|t| t as u32));
            }
            let dt_draft = tm.elapsed().as_secs_f64();
            let tm = Instant::now();
            let amax = engine.gpu.verify_stream(si, &chunk);
            let mut a = 0;
            let (pick_next, pick_next_lp) = loop {
                a += 1;
                if chunk[a - 1] != engine.sp.end_sampling {
                    active[0].record_token(chunk[a - 1]);
                }
                let (pick, pick_lp) = if !greedy || want_lp || has_mods {
                    // verify_logits は GPU 上で softcap を in-place 適用するので 1 行につき 1 回だけ呼ぶ
                    let mut l = engine.gpu.verify_logits(a - 1);
                    if has_mods {
                        apply_logit_mods(&mut l, &active[0].params, &active[0].gen_counts);
                    }
                    let id = if greedy { if has_mods { argmax(&l) } else { amax[a - 1] } } else { active[0].sample(&l) };
                    let lp = want_lp.then(|| compute_token_logprob(Some(&engine.tok), &l, id, top_lp));
                    (id, lp)
                } else {
                    (amax[a - 1], None)
                };
                if a == chunk.len() || pick != chunk[a] || chunk[a - 1] == engine.sp.end_sampling {
                    break (pick, pick_lp);
                }
                chunk_lps.push(pick_lp);
            };
            let dt_verify = tm.elapsed().as_secs_f64();
            engine.gpu.rewind_stream(si, a, chunk.len());
            if let Some(d) = engine.draft.as_mut() {
                d.add_ctx(&engine.gpu, a);
            } else if let Some(sfx) = engine.suffix.as_mut() {
                let acc: Vec<i32> = chunk[1..a].iter().map(|&t| t as i32).collect();
                sfx.append(&acc);
            }
            engine.draft_owner = Some((si, engine.gpu.stream_pos(si)));
            engine.cached[si].extend_from_slice(&chunk[..a]);
            engine.slot_saved[si] = false;
            decode_step += a as u64;
            let mut stopped = false;
            {
                let sess = &mut active[0];
                if let Phase::Decode { next, next_lp, steps, t_draft, t_verify, .. } = &mut sess.phase {
                    *next = pick_next;
                    *next_lp = pick_next_lp;
                    *steps += 1;
                    *t_draft += dt_draft;
                    *t_verify += dt_verify;
                }
                let forced = sess.forced.as_deref();
                for (&t, lp) in chunk[..a].iter().zip(chunk_lps) {
                    sess.n_gen += 1;
                    sess.tokens_since_resume += 1;
                    if t == engine.sp.end_sampling || !engine.emit(t, lp, &mut sess.out, &mut |p, lps| sess.sink.emit_piece(p, lps, forced)) {
                        stopped = true;
                        break;
                    }
                }
            }
            if stopped {
                let sess = active.remove(0);
                finalize_session(engine, sess, "stop");
            }
            continue;
        }

        // 通常デコード (複数ストリーム同時バッチ、または下書きなしの単一ストリーム)
        let mut finished: Vec<(usize, &'static str)> = Vec::new();
        let mut to_step: Vec<(usize, usize, u32)> = Vec::new();
        for (idx, sess) in active.iter_mut().enumerate() {
            let (tok, tok_lp) = match &mut sess.phase {
                Phase::Decode { next, next_lp, .. } => (*next, next_lp.take()),
                Phase::Prefill { .. } => continue,
            };
            if sess.n_gen >= sess.params.max_tokens || engine.gpu.stream_pos(sess.si) >= max_ctx {
                finished.push((idx, "length"));
                continue;
            }
            sess.n_gen += 1;
            sess.tokens_since_resume += 1;
            let forced = sess.forced.as_deref();
            if tok == engine.sp.end_sampling || !engine.emit(tok, tok_lp, &mut sess.out, &mut |p, lps| sess.sink.emit_piece(p, lps, forced)) {
                finished.push((idx, "stop"));
                continue;
            }
            if sess.n_gen >= sess.params.max_tokens || engine.gpu.stream_pos(sess.si) >= max_ctx {
                finished.push((idx, "length"));
                continue;
            }
            to_step.push((idx, sess.si, tok));
        }

        if to_step.len() == 1 {
            let (idx, si, tok) = to_step[0];
            active[idx].record_token(tok);
            let has_mods = active[idx].params.has_logit_mods();
            let (next, next_lp) = if active[idx].greedy && !active[idx].params.logprobs && !has_mods {
                (engine.gpu.forward_greedy_stream(si, tok), None)
            } else {
                let mut logits = engine.gpu.forward_stream(si, tok);
                active[idx].pick_modified(&engine.tok, &mut logits)
            };
            engine.cached[si].push(tok);
            engine.slot_saved[si] = false;
            decode_step += 1;
            if engine.draft_owner.is_some_and(|(o, _)| o == si) {
                engine.draft_owner = None;
            }
            active[idx].set_next(next, next_lp);
        } else if to_step.len() >= 2 {
            let items: Vec<(usize, u32)> = to_step.iter().map(|&(_, si, tok)| (si, tok)).collect();
            let amax = engine.gpu.batch_step(&items);
            engine.draft_owner = None;
            decode_step += 1;
            for (row, &(idx, si, tok)) in to_step.iter().enumerate() {
                engine.cached[si].push(tok);
                engine.slot_saved[si] = false;
                active[idx].record_token(tok);
                let has_mods = active[idx].params.has_logit_mods();
                let (next, next_lp) = if active[idx].greedy && !active[idx].params.logprobs && !has_mods {
                    (amax[row], None)
                } else {
                    let mut logits = engine.gpu.verify_logits(row);
                    if has_mods {
                        apply_logit_mods(&mut logits, &active[idx].params, &active[idx].gen_counts);
                    }
                    let id = if active[idx].greedy { if has_mods { argmax(&logits) } else { amax[row] } } else { active[idx].sample(&logits) };
                    let lp = active[idx].params.logprobs.then(|| compute_token_logprob(Some(&engine.tok), &logits, id, active[idx].params.top_logprobs));
                    (id, lp)
                };
                active[idx].set_next(next, next_lp);
            }
        }

        for (idx, reason) in finished.into_iter().rev() {
            let sess = active.remove(idx);
            finalize_session(engine, sess, reason);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_model_tool_call() {
        let c = tool_call(r#"{"name":"read","args":{"path":"a.txt"}}"#, "x".into(), 2, None).unwrap();
        assert_eq!(c["index"], 2);
        assert_eq!(c["function"]["name"], "read");
        assert_eq!(c["function"]["arguments"], r#"{"path":"a.txt"}"#);
        assert!(tool_call("{broken", "x".into(), 0, None).is_none());
        // 関数を指定したときは、モデルが書いた名前ではなく指定の名前を使う
        let c = tool_call(r#"{"name":"other","args":{"a":1}}"#, "x".into(), 0, Some("read")).unwrap();
        assert_eq!(c["function"]["name"], "read");
        assert_eq!(c["function"]["arguments"], r#"{"a":1}"#);
    }

    #[test]
    fn parses_tool_choice() {
        assert!(matches!(parse_tool_choice(&Value::Null), Ok(ToolChoice::Auto)));
        assert!(matches!(parse_tool_choice(&json!("auto")), Ok(ToolChoice::Auto)));
        assert!(matches!(parse_tool_choice(&json!("none")), Ok(ToolChoice::None)));
        assert!(matches!(parse_tool_choice(&json!("required")), Ok(ToolChoice::Required)));
        assert!(matches!(parse_tool_choice(&json!({"type": "function", "function": {"name": "read"}})), Ok(ToolChoice::Named(n)) if n == "read"));
        assert!(parse_tool_choice(&json!("any")).is_err());
        assert!(parse_tool_choice(&json!({"type": "function"})).is_err());
    }

    #[test]
    fn masks_disallowed_tokens() {
        let mut l = vec![1.0, 2.0, 3.0];
        mask_logits(&mut l, &[0, 2]);
        assert_eq!(l[0], 1.0);
        assert!(l[1].is_infinite() && l[1] < 0.0);
        assert_eq!(l[2], 3.0);
    }

    #[test]
    fn tool_result_takes_name_from_its_call() {
        let m = parse_messages(&json!([
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{\"b\":1,\"a\":2}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"}
        ]))
        .unwrap();
        assert_eq!(m[1].name.as_deref(), Some("read"));
        // テンプレートの sort_keys と同じ順に並ぶ
        assert_eq!(m[0].tool_calls[0].1.to_string(), r#"{"a":2,"b":1}"#);
    }

    /// クライアントが bytes を送った時に、サーバー側で read_request が返すもの
    fn read_sent(bytes: Vec<u8>) -> Option<(String, String, Vec<u8>)> {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        // 送り切る前にサーバーが読むのをやめても、書き込みの失敗は無視する
        let w = std::thread::spawn(move || _ = c.write_all(&bytes));
        let r = read_request(&l.accept().unwrap().0).unwrap();
        w.join().unwrap();
        r
    }

    #[test]
    fn reads_request() {
        let (m, p, b) = read_sent(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}".to_vec()).unwrap();
        assert_eq!((m.as_str(), p.as_str(), b.as_slice()), ("POST", "/v1/chat/completions", b"{}".as_slice()));
    }

    #[test]
    fn rejects_large_body() {
        assert!(read_sent(format!("POST / HTTP/1.1\r\nContent-Length: {}\r\n\r\n", MAX_BODY + 1).into_bytes()).is_none());
    }

    #[test]
    fn stops_reading_endless_header() {
        // 改行のない行を上限より多く送っても、読む量は上限で止まる
        let (m, _, _) = read_sent(vec![b'a'; 2 * (MAX_HEAD + MAX_BODY)]).unwrap();
        assert_eq!(m.len(), MAX_HEAD + MAX_BODY);
    }

    #[test]
    fn preempt_avoids_cascade_for_multi_stream() {
        // 4 スロットに 5 リクエスト同時到着、各 1024 トークン生成、quantum=256 のシミュレーション。
        // バケツリレーが起きなければ 256 ステップに 1 回だけ入れ替わり、t=1024 で先頭が完了するため
        // 総退避回数はたった 3 回で理論最小の 1280 ステップで全員完走する。
        let max_streams = 4usize;
        let quantum = 256usize;
        let target = 1024usize;
        let mut active: Vec<(usize, usize, usize)> = (0..max_streams).map(|id| (id, 0usize, 0usize)).collect(); // (id, n_gen, since_resume)
        let mut pending: VecDeque<usize> = VecDeque::from([4usize]);
        let mut paused: VecDeque<(usize, usize, u64)> = VecDeque::new(); // (id, n_gen, paused_at)
        let mut decode_step = 0u64;
        let mut swaps = 0usize;

        while !active.is_empty() || !pending.is_empty() || !paused.is_empty() {
            if let Some(vidx) = pick_preempt_victim(
                active.iter().enumerate().map(|(i, &(_, _, since))| (i, since)),
                active.len(),
                max_streams,
                !pending.is_empty(),
                paused.front().map(|p| p.2),
                decode_step,
                quantum,
            ) {
                let (id, n_gen, _) = active.remove(vidx);
                paused.push_back((id, n_gen, decode_step));
                swaps += 1;
            }
            while active.len() < max_streams {
                if let Some(id) = pending.pop_front() {
                    active.push((id, 0, 0));
                } else if let Some((id, n_gen, paused_at)) = paused.pop_front() {
                    // 空き枠での即復帰を除き、退避後は少なくとも quantum ステップ待ってから再開される
                    assert!(decode_step - paused_at >= quantum as u64 || active.len() + 1 < max_streams);
                    active.push((id, n_gen, 0));
                } else {
                    break;
                }
            }
            if active.is_empty() {
                break;
            }
            for s in &mut active {
                s.1 += 1;
                s.2 += 1;
            }
            decode_step += 1;
            active.retain(|s| s.1 < target);
        }
        assert_eq!(swaps, 3, "余計な連鎖退避が起きている: swaps={swaps}");
        assert_eq!(decode_step, 1280);
    }
}

#[cfg(test)]
mod stop_tests {
    use super::*;

    #[test]
    fn parse_stop_handles_string_and_array() {
        assert_eq!(parse_stop(&Value::Null).unwrap(), Vec::<String>::new());
        assert_eq!(parse_stop(&json!("")).unwrap(), Vec::<String>::new());
        assert_eq!(parse_stop(&json!("END")).unwrap(), vec!["END".to_string()]);
        assert_eq!(parse_stop(&json!(["", "A", "B"])).unwrap(), vec!["A".to_string(), "B".to_string()]);
        assert!(parse_stop(&json!({"a": 1})).is_err());
        assert!(parse_stop(&json!(["ok", 1])).is_err());
    }

    #[test]
    fn flush_piece_detects_stop() {
        // stop に当たると: その位置までを出し、stop_matched にする
        let (emitted, hold, matched) = flush_piece("", "abc END def", &["END".to_string()], false);
        assert_eq!(emitted, "abc ");
        assert_eq!(hold, "");
        assert!(matched);
        // 途中で待てる長の proper prefix も待たせる
        let (emitted, hold, matched) = flush_piece("", "abc E", &["END".to_string()], false);
        assert_eq!(emitted, "abc ");
        assert_eq!(hold, "E");
        assert!(!matched);
        // force では全文を出る
        let (emitted, _hold, matched) = flush_piece("", "abc END", &["END".to_string()], true);
        assert_eq!(emitted, "abc ");
        assert!(matched);
    }

    #[test]
    fn flush_piece_nonforce_waits_on_fffd() {
        // UTF-8 途中で切れた断片なら、待たせて何も出さない
        let (emitted, hold, matched) = flush_piece("k", "\u{FFFD}", &["END".to_string()], false);
        assert_eq!(emitted, "");
        assert_eq!(hold, "k");
        assert!(!matched);
        // hold と組み合わせて proper prefix を待たせる
        let (emitted, hold, matched) = flush_piece("abc", "E", &["END".to_string()], false);
        assert_eq!(emitted, "abc");
        assert_eq!(hold, "E");
        assert!(!matched);
    }
}

#[cfg(test)]
mod response_format_tests {
    use super::*;

    fn pair() -> (TcpStream, TcpStream) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let s = l.accept().unwrap().0;
        (s, c)
    }

    #[test]
    fn parses_response_format() {
        assert_eq!(parse_response_format(&Value::Null).unwrap(), ResponseFormat::Text);
        assert_eq!(parse_response_format(&json!({"type": "text"})).unwrap(), ResponseFormat::Text);
        assert_eq!(parse_response_format(&json!({"type": "json_object"})).unwrap(), ResponseFormat::JsonObject);
        assert!(parse_response_format(&json!({"type": "json_schema", "json_schema": {"name": "x"}})).is_err());
        assert!(parse_response_format(&json!({"type": "xml"})).is_err());
        assert!(parse_response_format(&json!({})).is_err());
        assert!(parse_response_format(&json!("json_object")).is_err());
    }

    #[test]
    fn validates_json_object() {
        assert!(validate_json_object(r#"{"city":"東京","pop":14000000}"#).is_ok());
        assert!(validate_json_object("  \n{\"ok\": true}\n ").is_ok());
        let err_plain = validate_json_object("東京").unwrap_err();
        assert!(err_plain.contains("invalid JSON"), "{err_plain}");
        let err_arr = validate_json_object("[1, 2, 3]").unwrap_err();
        assert!(err_arr.contains("invalid JSON"), "{err_arr}");
        let err_empty = validate_json_object("").unwrap_err();
        assert!(err_empty.contains("invalid JSON"), "{err_empty}");
    }

    #[test]
    fn buffered_and_stream_sink_enforce_json_object() {
        // Buffered: 不正な JSON は HTTP 400 + invalid JSON
        let (s, mut c) = pair();
        let mut sink = Sink::Buffered {
            s,
            id: "chatcmpl-1".into(),
            created: 1,
            seed_low: 1,
            want_logprobs: false,
            response_format: ResponseFormat::JsonObject,
            thinking: String::new(),
            text: String::new(),
            calls: vec![],
            content_lps: vec![],
            reasoning_lps: vec![],
        };
        sink.emit_piece(Piece::Text("not json".into()), vec![], None);
        sink.finish("stop", 10, 2);
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        assert!(raw.starts_with("HTTP/1.1 400 Bad Request"), "{raw}");
        assert!(raw.contains("invalid JSON"), "{raw}");

        // Buffered: 正常な JSON オブジェクトは HTTP 200
        let (s, mut c) = pair();
        let mut sink = Sink::Buffered {
            s,
            id: "chatcmpl-2".into(),
            created: 1,
            seed_low: 1,
            want_logprobs: false,
            response_format: ResponseFormat::JsonObject,
            thinking: String::new(),
            text: String::new(),
            calls: vec![],
            content_lps: vec![],
            reasoning_lps: vec![],
        };
        sink.emit_piece(Piece::Text(r#"{"ok":1}"#.into()), vec![], None);
        sink.finish("stop", 10, 4);
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        assert!(raw.starts_with("HTTP/1.1 200 OK"), "{raw}");

        // Stream: json_object で不正なら HTTP 400 を返し、正常なら SSE を流す
        let (s, mut c) = pair();
        let mut sink = Sink::open_stream(s, "chatcmpl-3".into(), 1, 1, false, false, ResponseFormat::JsonObject).unwrap();
        sink.emit_piece(Piece::Text("{broken".into()), vec![], None);
        sink.finish("stop", 5, 2);
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        assert!(raw.starts_with("HTTP/1.1 400 Bad Request"), "{raw}");
        assert!(raw.contains("invalid JSON"), "{raw}");

        let (s, mut c) = pair();
        let mut sink = Sink::open_stream(s, "chatcmpl-4".into(), 1, 1, true, false, ResponseFormat::JsonObject).unwrap();
        sink.emit_piece(Piece::Text(r#"{"a":2}"#.into()), vec![], None);
        sink.finish("stop", 5, 3);
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        assert!(raw.starts_with("HTTP/1.1 200 OK"), "{raw}");
        assert!(raw.contains("data: [DONE]"), "{raw}");
    }
}

#[cfg(test)]
mod multi_n_tests {
    use super::*;

    fn pair() -> (TcpStream, TcpStream) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let s = l.accept().unwrap().0;
        (s, c)
    }

    #[test]
    fn parses_n_and_derives_independent_seeds() {
        assert_eq!(parse_n(&Value::Null).unwrap(), 1);
        assert_eq!(parse_n(&json!(1)).unwrap(), 1);
        assert_eq!(parse_n(&json!(4)).unwrap(), 4);
        assert!(parse_n(&json!(0)).is_err());
        assert!(parse_n(&json!(-1)).is_err());
        assert!(parse_n(&json!(1.5)).is_err());
        assert!(parse_n(&json!("2")).is_err());
        assert!(parse_n(&json!(129)).is_err());

        let base = 123456789u64;
        assert_eq!(derive_seed(base, 0), base);
        let s1 = derive_seed(base, 1);
        let s2 = derive_seed(base, 2);
        assert_ne!(s1, base);
        assert_ne!(s2, base);
        assert_ne!(s1, s2);
        // 同じ基準 seed からは同じ派生 seed が再現される
        assert_eq!(derive_seed(base, 1), s1);
        assert_eq!(derive_seed(base, 2), s2);
    }

    #[test]
    fn multi_choice_buffered_orders_choices_and_sums_usage() {
        let (s, mut c) = pair();
        let shared = MultiReply::open(s, "chatcmpl-n".into(), 100, 3, false, false, false, ResponseFormat::Text).unwrap();
        let mut c0 = Sink::new_multi_choice(0, 10, Rc::clone(&shared));
        let mut c1 = Sink::new_multi_choice(1, 20, Rc::clone(&shared));
        let mut c2 = Sink::new_multi_choice(2, 30, shared);

        // 完了順序が 2 → 0 → 1 でも choices は index 0, 1, 2 の順になる
        c2.emit_piece(Piece::Text("third".into()), vec![], None);
        c2.finish("length", 12, 7);

        c0.emit_piece(Piece::Thinking("think0".into()), vec![], None);
        c0.emit_piece(Piece::Text("first".into()), vec![], None);
        c0.finish("stop", 12, 5);

        c1.emit_piece(Piece::Text("second".into()), vec![], None);
        c1.finish("stop", 12, 6);

        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        assert!(raw.starts_with("HTTP/1.1 200 OK"), "{raw}");
        let body: Value = serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(body["choices"].as_array().unwrap().len(), 3);
        assert_eq!(body["choices"][0]["index"], 0);
        assert_eq!(body["choices"][0]["message"]["content"], "first");
        assert_eq!(body["choices"][0]["message"]["reasoning_content"], "think0");
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["choices"][1]["index"], 1);
        assert_eq!(body["choices"][1]["message"]["content"], "second");
        assert_eq!(body["choices"][2]["index"], 2);
        assert_eq!(body["choices"][2]["message"]["content"], "third");
        assert_eq!(body["choices"][2]["finish_reason"], "length");
        assert_eq!(body["usage"]["prompt_tokens"], 12);
        assert_eq!(body["usage"]["completion_tokens"], 18);
        assert_eq!(body["usage"]["total_tokens"], 30);
    }

    #[test]
    fn multi_choice_stream_and_json_object_validation() {
        let (s, mut c) = pair();
        let shared = MultiReply::open(s, "chatcmpl-s".into(), 100, 2, true, true, false, ResponseFormat::Text).unwrap();
        let mut c0 = Sink::new_multi_choice(0, 1, Rc::clone(&shared));
        let mut c1 = Sink::new_multi_choice(1, 2, shared);
        c1.emit_piece(Piece::Text("B".into()), vec![], None);
        c0.emit_piece(Piece::Text("A".into()), vec![], None);
        c1.finish("stop", 8, 3);
        c0.finish("stop", 8, 4);
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        assert!(raw.starts_with("HTTP/1.1 200 OK"), "{raw}");
        assert!(raw.contains(r#""index":0"#), "{raw}");
        assert!(raw.contains(r#""index":1"#), "{raw}");
        assert!(raw.contains(r#""completion_tokens":7"#), "{raw}");
        assert!(raw.contains("data: [DONE]"), "{raw}");

        // json_object で候補の1つでも不正なら HTTP 400
        let (s, mut c) = pair();
        let shared = MultiReply::open(s, "chatcmpl-j".into(), 100, 2, false, false, false, ResponseFormat::JsonObject).unwrap();
        let mut c0 = Sink::new_multi_choice(0, 1, Rc::clone(&shared));
        let mut c1 = Sink::new_multi_choice(1, 2, shared);
        c0.emit_piece(Piece::Text(r#"{"ok":true}"#.into()), vec![], None);
        c1.emit_piece(Piece::Text("invalid".into()), vec![], None);
        c0.finish("stop", 8, 3);
        c1.finish("stop", 8, 2);
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        assert!(raw.starts_with("HTTP/1.1 400 Bad Request"), "{raw}");
        assert!(raw.contains("invalid JSON"), "{raw}");
    }
}

#[cfg(test)]
mod logprobs_tests {
    use super::*;

    fn pair() -> (TcpStream, TcpStream) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let s = l.accept().unwrap().0;
        (s, c)
    }

    #[test]
    fn parses_logprobs_and_top_logprobs() {
        assert_eq!(parse_logprobs(&Value::Null, &Value::Null).unwrap(), (false, 0));
        assert_eq!(parse_logprobs(&json!(false), &Value::Null).unwrap(), (false, 0));
        assert_eq!(parse_logprobs(&json!(false), &json!(0)).unwrap(), (false, 0));
        assert_eq!(parse_logprobs(&json!(true), &Value::Null).unwrap(), (true, 0));
        assert_eq!(parse_logprobs(&json!(true), &json!(5)).unwrap(), (true, 5));
        assert_eq!(parse_logprobs(&json!(true), &json!(20)).unwrap(), (true, 20));
        assert!(parse_logprobs(&json!(false), &json!(3)).is_err());
        assert!(parse_logprobs(&Value::Null, &json!(1)).is_err());
        assert!(parse_logprobs(&json!(true), &json!(21)).is_err());
        assert!(parse_logprobs(&json!(true), &json!(-1)).is_err());
        assert!(parse_logprobs(&json!("true"), &Value::Null).is_err());
    }

    #[test]
    fn computes_exact_log_softmax_and_top_k_with_tie_break() {
        let logits = vec![1.0f32, 3.0, 3.0, f32::NEG_INFINITY];
        let lp = compute_token_logprob(None, &logits, 1, 3);
        let z = (1.0f64.exp() + 3.0f64.exp() + 3.0f64.exp()).ln();
        assert!((lp.chosen.logprob - (3.0 - z)).abs() < 1e-12);
        assert_eq!(lp.top.len(), 3);
        // 同値 3.0 のタイブレークは小さいトークン ID (1 → 2) の順で argmax と一致
        assert_eq!(lp.top[0].id, 1);
        assert_eq!(lp.top[1].id, 2);
        assert_eq!(lp.top[2].id, 0);
        assert!((lp.top[2].logprob - (1.0 - z)).abs() < 1e-12);
        // マスクされた -inf トークンも有限値 (-9999.0) になり JSON シリアライズで null にならない
        let masked = compute_token_logprob(None, &logits, 3, 4);
        assert_eq!(masked.chosen.logprob, -9999.0);
        assert!(masked.to_json()["logprob"].is_number());
    }

    #[test]
    fn gpt2_byte_table_covers_all_256_bytes() {
        assert_eq!(GPT2_CHAR_TO_BYTE.len(), 256);
        assert_eq!(GPT2_CHAR_TO_BYTE.get(&'Ġ').copied(), Some(b' '));
        assert_eq!(GPT2_CHAR_TO_BYTE.get(&'Ċ').copied(), Some(b'\n'));
        assert_eq!(GPT2_CHAR_TO_BYTE.get(&'A').copied(), Some(b'A'));
    }

    #[test]
    fn sink_serializes_logprobs_in_buffered_and_stream() {
        let mk = |tok: &str, bytes: &[u8], lp: f64| TokenLogprob {
            chosen: TokenCandidate { id: 1, token: tok.into(), bytes: Some(bytes.to_vec()), logprob: lp },
            top: vec![TokenCandidate { id: 1, token: tok.into(), bytes: Some(bytes.to_vec()), logprob: lp }],
        };

        let (s, mut c) = pair();
        let mut sink = Sink::Buffered {
            s,
            id: "chatcmpl-lp".into(),
            created: 1,
            seed_low: 1,
            want_logprobs: true,
            response_format: ResponseFormat::Text,
            thinking: String::new(),
            text: String::new(),
            calls: vec![],
            content_lps: vec![],
            reasoning_lps: vec![],
        };
        sink.emit_piece(Piece::Thinking("th".into()), vec![mk("th", b"th", -0.2)], None);
        sink.emit_piece(Piece::Text("東京".into()), vec![mk("東京", "東京".as_bytes(), -0.05)], None);
        sink.finish("stop", 6, 2);
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        let body: Value = serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).unwrap();
        let lps = &body["choices"][0]["logprobs"];
        assert_eq!(lps["content"][0]["token"], "東京");
        assert_eq!(lps["content"][0]["bytes"], json!([230, 157, 177, 228, 186, 172]));
        assert_eq!(lps["content"][0]["top_logprobs"][0]["token"], "東京");
        assert_eq!(lps["reasoning_content"][0]["token"], "th");

        let (s, mut c) = pair();
        let mut sink = Sink::open_stream(s, "chatcmpl-lps".into(), 1, 1, false, true, ResponseFormat::Text).unwrap();
        sink.emit_piece(Piece::Text("ok".into()), vec![mk("ok", b"ok", -0.1)], None);
        sink.finish("stop", 4, 1);
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        assert!(raw.contains(r#""logprobs":{"content":[{"bytes":[111,107]"#), "{raw}");
    }

    #[test]
    fn parses_penalties_and_logit_bias() {
        assert_eq!(parse_penalty(&Value::Null, "presence_penalty").unwrap(), 0.0);
        assert_eq!(parse_penalty(&json!(-2.0), "presence_penalty").unwrap(), -2.0);
        assert_eq!(parse_penalty(&json!(2), "frequency_penalty").unwrap(), 2.0);
        assert!(parse_penalty(&json!(2.01), "presence_penalty").is_err());
        assert!(parse_penalty(&json!(-2.5), "frequency_penalty").is_err());
        assert!(parse_penalty(&json!("0.5"), "presence_penalty").is_err());

        assert!(parse_logit_bias(&Value::Null).unwrap().is_empty());
        let last = crate::model::VOCAB - 1;
        let b = parse_logit_bias(&json!({format!("{last}"): -100, "12": 3.5, "7": 0.0, "0": 100.0})).unwrap();
        assert_eq!(b, vec![(0, 100.0), (12, 3.5), (last as u32, -100.0)]);

        let over = crate::model::VOCAB;
        assert!(parse_logit_bias(&json!({format!("{over}"): 1.0})).is_err());
        assert!(parse_logit_bias(&json!({"-1": 1.0})).is_err());
        assert!(parse_logit_bias(&json!({"abc": 1.0})).is_err());
        assert!(parse_logit_bias(&json!({"10": 100.1})).is_err());
        assert!(parse_logit_bias(&json!({"10": -100.1})).is_err());
        assert!(parse_logit_bias(&json!([1, 2])).is_err());
    }

    #[test]
    fn applies_penalties_and_logit_bias_preserving_masked_tokens() {
        let mut logits = vec![2.0, 5.0, 4.5, 3.0];
        mask_logits(&mut logits, &[0, 1, 2]); // token 3 -> -inf
        let p = Params {
            max_tokens: 16,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 1,
            first_tokens: None,
            stop: Vec::new(),
            logprobs: true,
            top_logprobs: 2,
            presence_penalty: 0.6,
            frequency_penalty: 0.4,
            logit_bias: vec![(0, 2.5), (3, 100.0)],
        };
        assert!(p.has_penalties() && p.has_logit_mods());
        let mut counts = HashMap::new();
        counts.insert(1u32, 3u32); // 5.0 - (3 * 0.4 + 0.6) = 3.2
        counts.insert(2u32, 0u32); // 0 回はペナルティなし (4.5 のまま)
        apply_logit_mods(&mut logits, &p, &counts);

        assert!((logits[0] - 4.5).abs() < 1e-6); // 2.0 + 2.5
        assert!((logits[1] - 3.2).abs() < 1e-6);
        assert!((logits[2] - 4.5).abs() < 1e-6);
        assert!(logits[3].is_infinite() && logits[3] < 0.0); // マスクされた -inf は維持
        // 0 と 2 が同値 4.5 なので argmax は小さい ID の 0 を選ぶ
        assert_eq!(argmax(&logits), 0);
    }
}

//! チャットの組み立て、サンプリング、OpenAI 互換の HTTP API。
//! テンプレートは models/official/chat_template.jinja のうち、文章とツール呼び出しを扱う部分を Rust で書いたもの。
//! 画像は扱わない。

use crate::gpu::{Drafter, Gpu, KvSnap, SPEC_T};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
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
    /// GPU の文脈に入っているトークン。次のプロンプトがこれの続きなら、続きの分だけ prefill する
    cached: Vec<u32>,
    /// 主記憶に残したプロンプトの文脈。新しく使った順。次のプロンプトがどれかの続きなら、そこから続ける
    kv: Vec<KvSnap>,
    kv_max: usize, // kv の合計の上限 (バイト)。OCTO_KV_GB で変えられる
    draft: Option<Drafter>,
}

impl Engine {
    /// dir の tokenizer.json を読む。下書きモデル (dflash2.safetensors か mtp.safetensors) があれば読み、生成を投機的デコードにする。
    /// SQ 形式と GGUF では既定で使い (OCTO_DRAFT=0 で止める)、公式の重みでは検証が遅く下書きの時間を取り返せないことが多いので OCTO_DRAFT=1 のときだけ使う
    pub fn new(gpu: Gpu, dir: &std::path::Path) -> Self {
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer.json を読めない");
        let file = Drafter::file(dir);
        let want = file.is_some() && std::env::var("OCTO_DRAFT").map_or(gpu.sq() || gpu.gguf(), |v| v != "0");
        if want && gpu.host_kv() {
            eprintln!("global 層の KV が主記憶にあるので下書きモデルは使わない");
        }
        let draft = file.filter(|_| want && !gpu.host_kv()).map(|f| Drafter::load(&gpu, &f));
        let kv_max = std::env::var("OCTO_KV_GB").ok().map_or(4.0, |s| s.parse::<f64>().expect("OCTO_KV_GB は数"));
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
        Self { gpu, tok, sp, cached: vec![], kv: vec![], kv_max: (kv_max * 1e9) as usize, draft }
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

    /// プロンプトの続きを生成し、断片ができるたびに on に渡す。on が false を返したら止める。
    /// 返り値は (終わった理由 "stop" か "length", 生成したトークン数)
    pub fn generate(&mut self, prompt: &[u32], p: &Params, mut on: impl FnMut(Piece) -> bool) -> Result<(&'static str, usize), String> {
        let max_ctx = self.gpu.max_ctx();
        if prompt.len() >= max_ctx {
            return Err(format!("プロンプトが {} トークンあり、文脈長の上限 {max_ctx} を超えている", prompt.len()));
        }
        let live = if prompt.len() > self.cached.len() && prompt.starts_with(&self.cached) { self.cached.len() } else { 0 };
        let best = (0..self.kv.len())
            .filter(|&i| self.kv[i].tokens.len() < prompt.len() && prompt.starts_with(&self.kv[i].tokens))
            .max_by_key(|&i| self.kv[i].tokens.len());
        if let Some(i) = best.filter(|&i| self.kv[i].tokens.len() > live) {
            self.kv[..=i].rotate_right(1);
            let s = &self.kv[0];
            let keep = self.cached.iter().zip(&s.tokens).take_while(|(a, b)| a == b).count();
            self.gpu.load_kv(self.draft.as_mut(), s, keep);
            self.cached.clone_from(&s.tokens);
        } else if live == 0 {
            self.gpu.reset();
            self.cached.clear();
            if let Some(d) = &mut self.draft {
                d.reset();
            }
        }
        let reused = self.cached.len();
        let t0 = std::time::Instant::now();
        // tools と system は会話が変わっても同じことが多いので、最初の user の前までを別に残す
        let head = prompt.iter().position(|&t| t == self.sp.user).unwrap_or(0);
        if head > reused {
            self.prefill(&prompt[reused..head]);
            self.cached.extend_from_slice(&prompt[reused..head]);
            self.remember(&prompt[..head], true);
        }
        let done = self.cached.len();
        let mut logits = self.prefill(&prompt[done..]);
        if let Some(allowed) = &p.first_tokens {
            mask_logits(&mut logits, allowed);
        }
        let t_prefill = t0.elapsed().as_secs_f64();
        self.cached = prompt.to_vec();
        self.remember(prompt, false);
        let t0 = std::time::Instant::now();

        let mut out = Out {
            mode: if prompt.last() == Some(&self.sp.invoke_tool) { Mode::Tool } else { Mode::None },
            pending: vec![],
            hold: String::new(),
            stops: p.stop.clone(),
            stop_matched: false,
        };
        let (mut n, mut steps, mut t_draft, mut t_verify) = (0, 0, 0f64, 0f64);
        let greedy = p.temperature <= 0.0 || p.top_k == 1;
        let mut rng = p.seed | 1;
        // if let で self.draft を借りたままにすると、中の self.emit を呼べない
        #[allow(clippy::unnecessary_unwrap)]
        let mut finish = if self.draft.is_some() {
            // 投機的デコード: 下書きをまとめて検証し、本体の分布から選んだトークンと一致した先頭までを受け入れる。
            // 1行ごとの選び方は1トークンずつ生成するときと同じなので、出力の分布は変わらない
            let mut next = sample(&logits, p, &mut rng);
            loop {
                if n >= p.max_tokens || self.gpu.pos() >= max_ctx {
                    break "length";
                }
                if next == self.sp.end_sampling {
                    n += 1;
                    break "stop";
                }
                let room = (p.max_tokens - n).min(max_ctx - self.gpu.pos()).min(SPEC_T);
                let mut chunk = vec![next];
                let tm = std::time::Instant::now();
                chunk.extend(self.draft.as_mut().unwrap().draft(&self.gpu, next, room - 1));
                t_draft += tm.elapsed().as_secs_f64();
                let tm = std::time::Instant::now();
                let amax = self.gpu.verify(&chunk);
                let mut a = 0;
                next = loop {
                    a += 1;
                    let pick = if greedy { amax[a - 1] } else { sample(&self.gpu.verify_logits(a - 1), p, &mut rng) };
                    if a == chunk.len() || pick != chunk[a] || chunk[a - 1] == self.sp.end_sampling {
                        break pick;
                    }
                };
                t_verify += tm.elapsed().as_secs_f64();
                self.gpu.rewind(a, chunk.len());
                self.draft.as_mut().unwrap().add_ctx(&self.gpu, a);
                self.cached.extend_from_slice(&chunk[..a]);
                steps += 1;
                let mut stop = false;
                for &t in &chunk[..a] {
                    n += 1;
                    if t == self.sp.end_sampling || !self.emit(t, &mut out, &mut on) {
                        stop = true;
                        break;
                    }
                }
                if stop {
                    break "stop";
                }
            }
        } else {
            // 貪欲法なら、次のトークンは GPU が logits から選ぶ
            let mut next = greedy.then(|| argmax(&logits));
            loop {
                if n == p.max_tokens || self.gpu.pos() >= max_ctx {
                    break "length";
                }
                let t = next.take().unwrap_or_else(|| sample(&logits, p, &mut rng));
                n += 1;
                if t == self.sp.end_sampling || !self.emit(t, &mut out, &mut on) {
                    break "stop";
                }
                if greedy {
                    next = Some(self.gpu.forward_greedy(t));
                } else {
                    logits = self.gpu.forward(t);
                }
                self.cached.push(t);
            }
        };
        if out.stop_matched {
            out.pending.clear();
            out.hold = String::new();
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
        eprintln!(
            "prompt {} tokens ({reused} reused, prefill {:.0} ms), generated {n} tokens ({:.1} tok/s{spec}), {finish}",
            prompt.len(),
            t_prefill * 1e3,
            n as f64 / dt
        );
        Ok((finish, n))
    }

    /// 本体と下書きモデルの文脈を tokens の分だけ進め、最後の logits を返す
    fn prefill(&mut self, tokens: &[u32]) -> Vec<f32> {
        let draft = &mut self.draft;
        self.gpu.prefill_with(tokens, |g, n| {
            if let Some(d) = draft {
                d.add_ctx(g, n);
            }
        })
    }

    /// 今の文脈を主記憶に残す。tokens の先頭に当たる記録があれば global の KV を引き継ぎ、古い記録は置き換える
    fn remember(&mut self, tokens: &[u32], head: bool) {
        if self.kv_max == 0 {
            return;
        }
        let base = (0..self.kv.len()).filter(|&i| tokens.starts_with(&self.kv[i].tokens)).max_by_key(|&i| self.kv[i].tokens.len());
        let mut s = match base {
            Some(i) if self.kv[i].head => self.kv[i].clone(),
            Some(i) => self.kv.remove(i),
            None => KvSnap::default(),
        };
        s.head = head;
        self.gpu.save_kv(self.draft.as_ref(), &mut s, tokens);
        self.kv.insert(0, s);
        let mut total: usize = self.kv.iter().map(KvSnap::bytes).sum();
        while total > self.kv_max && self.kv.len() > 1 {
            total -= self.kv.pop().unwrap().bytes();
        }
    }

    /// 生成したトークン t を断片として渡す。特殊トークンで、思考と本文のどちらを書いているかが切り替わる。
    /// 受け手が止めたら false。stop に当て付けられたら false
    fn emit(&self, t: u32, out: &mut Out, on: &mut impl FnMut(Piece) -> bool) -> bool {
        if t >= 199998 {
            let ok = if matches!(out.mode, Mode::Tool) {
                let s = self.tok.decode(&out.pending, false).unwrap();
                out.pending.clear();
                out.hold.clear();
                on(Piece::Tool(s))
            } else {
                self.flush(out, true, on)
            };
            out.mode = match t {
                _ if t == self.sp.thinking => Mode::Thinking,
                _ if t == self.sp.invoke_tool => Mode::Tool,
                _ if t == self.sp.end_message || t == self.sp.model => Mode::None,
                _ => Mode::Text, //  と、本文として扱うその他の内容
            };
            ok
        } else {
            out.pending.push(t);
            matches!(out.mode, Mode::Tool) || self.flush(out, false, on)
        }
    }

    /// まだ渡していないトークンと hold の文字列を文字列にして渡す。UTF-8 途中の切れは待つ (force でなければ)。
    /// stop に当て付けたら止める (戻り値 false)
    fn flush(&self, out: &mut Out, force: bool, on: &mut impl FnMut(Piece) -> bool) -> bool {
        if matches!(out.mode, Mode::Tool) {
            return true; // Tool 模式の途中の断片は捨てる (emit が Tool 文を送る)
        }
        let ok = if out.pending.is_empty() {
            if force && !out.hold.is_empty() {
                let s = out.hold.clone();
                out.hold.clear();
                match out.mode {
                    Mode::Thinking => on(Piece::Thinking(s)),
                    Mode::Text => on(Piece::Text(s)),
                    Mode::None => true,
                    Mode::Tool => true,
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
            let (emitted, new_hold, matched) = flush_piece(&out.hold, &s, &out.stops, force);
            out.stop_matched |= matched;
            out.hold = new_hold;
            let mode = out.mode;
            if !emitted.is_empty() {
                match mode {
                    Mode::Thinking => on(Piece::Thinking(emitted)),
                    Mode::Text => on(Piece::Text(emitted)),
                    Mode::None => true,
                    Mode::Tool => true,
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
    hold: String,
    stops: Vec<String>,
    stop_matched: bool,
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

/// OpenAI 互換の HTTP サーバー。GPU は1つの文脈しか持たないので、リクエストは1つずつ順に処理する
pub fn serve(engine: &mut Engine, addr: &str) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    eprintln!("http://{addr}/v1 で待ち受け中 (POST /v1/chat/completions, GET /v1/models)");
    for conn in listener.incoming() {
        let mut s = conn?;
        if let Err(e) = handle(engine, &mut s) {
            eprintln!("接続のエラー: {e}");
        }
    }
    Ok(())
}

const MAX_BODY: usize = 8 << 20;
const MAX_HEAD: usize = 64 << 10;
// 1つずつ処理するので、何も送らない接続や読まない接続が残ると後のリクエストが全部止まる
const IO_TIMEOUT: Duration = Duration::from_secs(30);

fn handle(engine: &mut Engine, s: &mut TcpStream) -> std::io::Result<()> {
    s.set_read_timeout(Some(IO_TIMEOUT))?;
    s.set_write_timeout(Some(IO_TIMEOUT))?;
    let Some((method, path, body)) = read_request(s)? else {
        return respond(s, 413, &err_json("本文が大きすぎる"));
    };
    match (method.as_str(), path.trim_end_matches('/')) {
        ("GET", "/v1/models") => respond(s, 200, &json!({"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "octoling"}]})),
        ("POST", "/v1/chat/completions") => match serde_json::from_slice::<Value>(&body) {
            Ok(req) => chat(engine, &req, s),
            Err(e) => respond(s, 400, &err_json(&format!("JSON を読めない: {e}"))),
        },
        _ => respond(s, 404, &err_json(&format!("{method} {path} はない"))),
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
    let body = v.to_string();
    write!(s, "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", reason(status), body.len())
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

fn chat(engine: &mut Engine, req: &Value, s: &mut TcpStream) -> std::io::Result<()> {
    let choice = match parse_tool_choice(&req["tool_choice"]) {
        Ok(c) => c,
        Err(e) => return respond(s, 400, &err_json(&e)),
    };
    let mut tools = req["tools"].as_array().cloned().unwrap_or_default();
    match &choice {
        ToolChoice::None => tools.clear(),
        ToolChoice::Required if tools.is_empty() => return respond(s, 400, &err_json("tool_choice が required だが tools がない")),
        ToolChoice::Named(name) => {
            tools.retain(|t| t.get("function").unwrap_or(t)["name"].as_str() == Some(name.as_str()));
            if tools.is_empty() {
                return respond(s, 400, &err_json(&format!("tool_choice の関数 {name} が tools にない")));
            }
        }
        _ => {}
    }
    let prompt = match parse_messages(&req["messages"]).and_then(|m| Ok((m, effort(&req["reasoning_effort"])?))).and_then(|(m, e)| engine.prompt(&m, &tools, e))
    {
        Ok(p) => p,
        Err(e) => return respond(s, 400, &err_json(&e)),
    };
    let mut prompt = prompt;
    let first_tokens = match &choice {
        ToolChoice::Required => engine.force_tool_call(&mut prompt, &tools, None),
        ToolChoice::Named(name) => {
            engine.force_tool_call(&mut prompt, &tools, Some(name));
            None
        }
        _ => None,
    };
    let forced = match &choice {
        ToolChoice::Named(name) => Some(name.as_str()),
        _ => None,
    };
    let num = |k: &str| req[k].as_f64();
    let stop = match parse_stop(&req["stop"]) {
        Ok(s) => s,
        Err(e) => return respond(s, 400, &err_json(&e)),
    };
    let params = Params {
        max_tokens: num("max_completion_tokens").or(num("max_tokens")).map_or(engine.gpu.max_ctx(), |n| n as usize),
        temperature: num("temperature").unwrap_or(1.0) as f32,
        top_p: num("top_p").unwrap_or(1.0) as f32,
        top_k: num("top_k").unwrap_or(0.0) as usize,
        seed: req["seed"].as_u64().unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64),
        first_tokens,
        stop,
    };
    let created = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
    let id = format!("chatcmpl-{created}{:x}", params.seed & 0xffffff);
    let call_id = |i: usize| format!("call_{created:x}{:x}_{i}", params.seed & 0xffffff);
    let n_prompt = prompt.len();
    let usage = |n: usize| json!({"prompt_tokens": n_prompt, "completion_tokens": n, "total_tokens": n_prompt + n});

    if req["stream"].as_bool() == Some(true) {
        write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
        let chunk = |delta: Value, finish: Value| json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
        let send = |s: &mut TcpStream, v: &Value| -> bool { write!(s, "data: {v}\n\n").and_then(|_| s.flush()).is_ok() };
        send(s, &chunk(json!({"role": "assistant", "content": ""}), Value::Null));
        let mut out = s.try_clone()?;
        let mut calls = 0;
        let result = engine.generate(&prompt, &params, |p| {
            let delta = match p {
                Piece::Thinking(t) => json!({"reasoning_content": t}),
                Piece::Text(t) => json!({"content": t}),
                Piece::Tool(t) => match tool_call(&t, call_id(calls), calls, forced) {
                    Some(c) => {
                        calls += 1;
                        json!({"tool_calls": [c]})
                    }
                    None => json!({"content": t}),
                },
            };
            send(&mut out, &chunk(delta, Value::Null)) // 接続が切れたら生成をやめる
        });
        match result {
            Ok((finish, n)) => {
                let finish = if calls > 0 && finish == "stop" { "tool_calls" } else { finish };
                send(s, &chunk(json!({}), json!(finish)));
                if req["stream_options"]["include_usage"].as_bool() == Some(true) {
                    send(s, &json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID, "choices": [], "usage": usage(n)}));
                }
            }
            Err(e) => {
                send(s, &err_json(&e));
            }
        }
        write!(s, "data: [DONE]\n\n")?;
        return s.flush();
    }

    let (mut thinking, mut text, mut calls) = (String::new(), String::new(), vec![]);
    let result = engine.generate(&prompt, &params, |p| {
        match p {
            Piece::Thinking(t) => thinking += &t,
            Piece::Text(t) => text += &t,
            Piece::Tool(t) => match tool_call(&t, call_id(calls.len()), calls.len(), forced) {
                Some(c) => calls.push(c),
                None => text += &t,
            },
        }
        true
    });
    match result {
        Ok((finish, n)) => {
            let mut msg = json!({"role": "assistant", "content": text});
            if !thinking.is_empty() {
                msg["reasoning_content"] = json!(thinking);
            }
            let finish = if calls.is_empty() || finish != "stop" { finish } else { "tool_calls" };
            if !calls.is_empty() {
                msg["tool_calls"] = json!(calls);
            }
            respond(
                s,
                200,
                &json!({"id": id, "object": "chat.completion", "created": created, "model": MODEL_ID,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage(n)}),
            )
        }
        Err(e) => respond(s, 400, &err_json(&e)),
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

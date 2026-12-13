//! 1トークンずつの生成 (OCTO_DRAFT=0) と投機的デコードの生成で、各トークン位置の logprobs / top_logprobs を比べる。
//! 使い方: logprobs_check <重みのディレクトリ> <プロンプト (@ファイル または トークンID列)> [生成するトークン数 (既定 32)] [top_logprobs (既定 5)]
use octoling::gpu::{Gpu, VRAM_CTX};
use octoling::model::Model;
use octoling::serve::{Engine, Params, TokenLogprob};
use std::path::Path;

fn run_once(dir: &Path, prompt: &[u32], max_tokens: usize, top_logprobs: usize, draft: bool) -> Vec<TokenLogprob> {
    if draft {
        // SAFETY: シングルスレッドの検証ツールで Engine 初期化前に切り替える
        unsafe { std::env::remove_var("OCTO_DRAFT") };
    } else {
        unsafe { std::env::set_var("OCTO_DRAFT", "0") };
    }
    let ctx = std::env::var("OCTO_CTX").ok().and_then(|s| s.parse().ok()).unwrap_or(VRAM_CTX);
    let gpu = Gpu::new(Model::open(dir), ctx);
    let mut engine = Engine::new(gpu, dir);
    let p = Params {
        max_tokens,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        seed: 42,
        first_tokens: None,
        stop: Vec::new(),
        logprobs: true,
        top_logprobs,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        logit_bias: Vec::new(),
    };
    let mut out = Vec::new();
    engine
        .generate_with_logprobs(prompt, &p, |_, lps| {
            out.extend(lps);
            true
        })
        .unwrap();
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = Path::new(&a[1]);
    let raw = a[2].strip_prefix('@').map_or_else(|| a[2].clone(), |f| std::fs::read_to_string(f).unwrap());
    let prompt: Vec<u32> = raw.trim().split(',').map(|t| t.trim().parse().unwrap()).collect();
    let max_tokens: usize = a.get(3).map_or(32, |s| s.parse().unwrap());
    let top_k: usize = a.get(4).map_or(5, |s| s.parse().unwrap());

    let plain = run_once(dir, &prompt, max_tokens, top_k, false);
    let spec = run_once(dir, &prompt, max_tokens, top_k, true);
    let common = plain.len().min(spec.len());
    let mut same_id = 0usize;
    let mut max_diff = 0.0f64;
    for i in 0..common {
        if plain[i].chosen.id == spec[i].chosen.id {
            same_id += 1;
            max_diff = max_diff.max((plain[i].chosen.logprob - spec[i].chosen.logprob).abs());
        } else {
            println!(
                "first token diff at {i}: plain id={} ({:?}, lp={:.4}) vs spec id={} ({:?}, lp={:.4})",
                plain[i].chosen.id, plain[i].chosen.token, plain[i].chosen.logprob, spec[i].chosen.id, spec[i].chosen.token, spec[i].chosen.logprob
            );
            break;
        }
    }
    println!("compared {common} positions: matched prefix {same_id}/{common}, max |Δlogprob| on matched prefix = {max_diff:.6}",);
}

use octoling::gpu::Gpu;
use octoling::model::{Model, State};
use octoling::qsa::QsaConfig;
use octoling::serve::{Engine, Msg, Params, Piece, effort, serve};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const USAGE: &str = "使い方:
  octoling [オプション] serve <重みのディレクトリ> [待ち受けアドレス (既定 127.0.0.1:8080)]
      OpenAI 互換の API (POST /v1/chat/completions, POST /v1/completions, GET /v1/models, GET /health)。同時ストリーム数は OCTO_STREAMS (既定 4、最大 8)、KV オフロードは OCTO_KV_GB / OCTO_KV_DISK_GB / OCTO_KV_DIR / OCTO_SWAP_TOKENS で調整できる
  octoling [オプション] chat <重みのディレクトリ> <メッセージ> [reasoning_effort (既定 high)]
      1回だけ質問し、答えを流して表示する。思考は灰色で出す。--logprobs / --top-logprobs <数> で各トークンの対数確率を標準エラーに出す
  octoling [オプション] bench <重みのディレクトリ> <トークンID,トークンID,...> [生成するトークン数]
      prefill と貪欲法の生成の速さを測る。@ファイル名 でファイルから読む。; で区切ると複数のプロンプトを続けて測る (読み込みは1回、OCTO_REPEAT 回繰り返す)。OCTO_STEP=1 で1トークンずつ、OCTO_CPU=1 で CPU だけで処理する
オプション (chat / QSA Indexer):
  --logprobs             chat で各生成トークンの対数確率を出す
  --top-logprobs <数>    chat で各トークン位置の上位候補も出す (0〜20、--logprobs を有効化)
  --qsa-indexer <パス>   QSAW v1 ファイルまたはディレクトリのパス (環境変数 OCTO_QSA でも指定可。重みディレクトリ内の QSAW は自動検出、OCTO_QSA=0 で無効化)
  --qsa-budget <数>      疎注意のトークン予算 (既定 4096、OCTO_QSA_BUDGET)
  --qsa-local <数>       末尾に必ず残す local トークン数 (既定 256、OCTO_QSA_LOCAL)
  --qsa-sink <数>        先頭に必ず残す sink トークン数 (既定 16、OCTO_QSA_SINK)
重みのディレクトリには tokenizer.json と、公式の model-00001-of-00001.safetensors、GSQ-RCO の .gguf、または Strata の SQ-10 (.strata) を置く
文脈長の上限は OCTO_CTX (既定 8192)。それより長くすると VRAM に空きがないとき global 層の KV を主記憶に置く (1 トークン 32 KB)";

fn parse_args(raw: Vec<String>) -> (Vec<String>, Option<PathBuf>, QsaConfig, bool, usize) {
    let mut pos = Vec::with_capacity(raw.len());
    let mut qsa_path = None;
    let mut qsa_cfg = QsaConfig::from_env();
    let mut logprobs = false;
    let mut top_logprobs = 0usize;
    let mut it = raw.into_iter();
    if let Some(prog) = it.next() {
        pos.push(prog);
    }
    while let Some(arg) = it.next() {
        let next_val = |it: &mut std::vec::IntoIter<String>, flag: &str| -> String { it.next().unwrap_or_else(|| panic!("{flag} に値が必要")) };
        if arg == "--logprobs" {
            logprobs = true;
        } else if let Some(v) = arg.strip_prefix("--top-logprobs=") {
            top_logprobs = v.parse().unwrap_or_else(|_| panic!("--top-logprobs は 0〜20 の整数 ({v})"));
            assert!(top_logprobs <= 20, "--top-logprobs は 0〜20 の整数 ({top_logprobs})");
            logprobs = true;
        } else if arg == "--top-logprobs" {
            let v = next_val(&mut it, "--top-logprobs");
            top_logprobs = v.parse().unwrap_or_else(|_| panic!("--top-logprobs は 0〜20 の整数 ({v})"));
            assert!(top_logprobs <= 20, "--top-logprobs は 0〜20 の整数 ({top_logprobs})");
            logprobs = true;
        } else if let Some(v) = arg.strip_prefix("--qsa-indexer=") {
            qsa_path = Some(PathBuf::from(v));
        } else if arg == "--qsa-indexer" {
            qsa_path = Some(PathBuf::from(next_val(&mut it, "--qsa-indexer")));
        } else if let Some(v) = arg.strip_prefix("--qsa-budget=") {
            qsa_cfg.budget_tokens = v.parse().unwrap_or_else(|_| panic!("--qsa-budget は非負整数 ({v})"));
        } else if arg == "--qsa-budget" {
            let v = next_val(&mut it, "--qsa-budget");
            qsa_cfg.budget_tokens = v.parse().unwrap_or_else(|_| panic!("--qsa-budget は非負整数 ({v})"));
        } else if let Some(v) = arg.strip_prefix("--qsa-local=") {
            qsa_cfg.local_tokens = v.parse().unwrap_or_else(|_| panic!("--qsa-local は非負整数 ({v})"));
        } else if arg == "--qsa-local" {
            let v = next_val(&mut it, "--qsa-local");
            qsa_cfg.local_tokens = v.parse().unwrap_or_else(|_| panic!("--qsa-local は非負整数 ({v})"));
        } else if let Some(v) = arg.strip_prefix("--qsa-sink=") {
            qsa_cfg.sink_tokens = v.parse().unwrap_or_else(|_| panic!("--qsa-sink は非負整数 ({v})"));
        } else if arg == "--qsa-sink" {
            let v = next_val(&mut it, "--qsa-sink");
            qsa_cfg.sink_tokens = v.parse().unwrap_or_else(|_| panic!("--qsa-sink は非負整数 ({v})"));
        } else {
            pos.push(arg);
        }
    }
    (pos, qsa_path, qsa_cfg, logprobs, top_logprobs)
}

fn main() {
    let (args, qsa_path, qsa_cfg, logprobs, top_logprobs) = parse_args(std::env::args().collect());
    if args.len() < 3 {
        eprintln!("{USAGE}");
        std::process::exit(2);
    }
    let dir = Path::new(&args[2]);
    let model = Model::open_with_qsa(dir, qsa_path.as_deref(), qsa_cfg);
    match args[1].as_str() {
        "serve" => {
            let mut engine = Engine::new(Gpu::new_streams(model, n_ctx(), n_streams()), dir);
            serve(&mut engine, args.get(3).map_or("127.0.0.1:8080", String::as_str)).expect("待ち受けできない");
        }
        "chat" if args.len() >= 4 => {
            let mut engine = Engine::new(Gpu::new(model, n_ctx()), dir);
            let e = effort(&serde_json::json!(args.get(4).map_or("high", String::as_str))).unwrap_or_else(|e| panic!("{e}"));
            let msgs = [Msg { role: "user".into(), content: vec![args[3].clone()], ..Default::default() }];
            let prompt = engine.prompt(&msgs, &[], e).unwrap();
            let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64;
            let p = Params {
                max_tokens: usize::MAX,
                temperature: 1.0,
                top_p: 1.0,
                top_k: 0,
                min_p: 0.0,
                seed,
                first_tokens: None,
                stop: Vec::new(),
                logprobs,
                top_logprobs,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                logit_bias: Vec::new(),
            };
            let mut collected = Vec::new();
            let t0 = Instant::now();
            let (finish, n) = engine
                .generate_with_logprobs(&prompt, &p, |piece, lps| {
                    let kind = match &piece {
                        Piece::Thinking(t) => {
                            print!("\x1b[90m{t}\x1b[0m");
                            "thinking"
                        }
                        Piece::Text(t) => {
                            print!("{t}");
                            "content"
                        }
                        Piece::Tool(_) => "tool",
                    };
                    if logprobs {
                        for lp in lps {
                            collected.push((kind, lp));
                        }
                    }
                    std::io::stdout().flush().is_ok()
                })
                .unwrap_or_else(|e| panic!("{e}"));
            let dt = t0.elapsed().as_secs_f64();
            eprintln!("\n[{finish}: プロンプト {} トークン、生成 {n} トークン、{dt:.1} 秒、{:.1} tok/s]", prompt.len(), n as f64 / dt);
            for (idx, (kind, lp)) in collected.iter().enumerate() {
                let top_str = if lp.top.is_empty() {
                    String::new()
                } else {
                    let items: Vec<String> = lp.top.iter().map(|c| format!("{:?}:{:.4}", c.token, c.logprob)).collect();
                    format!(" | top: {}", items.join(" "))
                };
                eprintln!("  [{idx:>4} {kind:<8}] id={:<6} {:?} logprob={:.4}{top_str}", lp.chosen.id, lp.chosen.token, lp.chosen.logprob);
            }
        }
        "bench" if args.len() >= 4 => bench(model, &args[3], args.get(4).map_or(0, |n| n.parse().unwrap())),
        _ => {
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    }
}

/// prompts は ; で区切った複数のプロンプト (それぞれトークン ID の列か @ファイル名)。読み込みは1回で、OCTO_REPEAT 回 (既定 1) 繰り返して測る
fn bench(model: Model, prompts: &str, n_gen: usize) {
    let prompts: Vec<Vec<u32>> = prompts
        .split(';')
        .map(|p| {
            let ids = match p.strip_prefix('@') {
                Some(path) => std::fs::read_to_string(path).expect("トークン ID のファイルを読めない"),
                None => p.to_string(),
            };
            ids.trim().split(',').map(|t| t.trim().parse().unwrap()).collect()
        })
        .collect();
    let tokens = &prompts[0];
    if std::env::var_os("OCTO_CPU").is_some() {
        let mut st = State::new();
        step_all(tokens, |t| model.forward(&mut st, t));
        return;
    }
    let mut gpu = Gpu::new(model, n_ctx());
    if std::env::var_os("OCTO_STEP").is_some() {
        step_all(tokens, |t| gpu.forward(t));
        return;
    }
    let repeat = std::env::var("OCTO_REPEAT").map_or(1, |s| s.parse().expect("OCTO_REPEAT は数"));
    for _ in 0..repeat {
        for tokens in &prompts {
            gpu.reset();
            bench_one(&mut gpu, tokens, n_gen);
        }
    }
}

fn bench_one(gpu: &mut Gpu, tokens: &[u32], n_gen: usize) {
    let t0 = Instant::now();
    let logits = gpu.prefill(tokens);
    let dt = t0.elapsed().as_secs_f64();
    println!("prefill {} tokens: {:.0} ms, {:.1} tok/s", tokens.len(), dt * 1e3, tokens.len() as f64 / dt);
    report(*tokens.last().unwrap(), &logits, dt * 1e3);

    let mut next = argmax(&logits);
    let mut out = vec![];
    let t0 = Instant::now();
    for _ in 0..n_gen {
        out.push(next);
        next = gpu.forward_greedy(next);
    }
    if n_gen > 0 {
        let dt = t0.elapsed().as_secs_f64();
        let ids: Vec<String> = out.iter().map(|t| t.to_string()).collect();
        println!("generated {n_gen} tokens: {:.1} tok/s", n_gen as f64 / dt);
        println!("{}", ids.join(","));
    }
}

/// 1トークンずつ進める。OCTO_LOGITS=ファイル なら、各位置の logits (f32 x 語彙) を続けて書く (examples/kv_compare.py で比べられる)
fn step_all(tokens: &[u32], mut step: impl FnMut(u32) -> Vec<f32>) {
    use std::io::Write;
    let mut dump = std::env::var_os("OCTO_LOGITS").map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("OCTO_LOGITS のファイルを作れない")));
    for &t in tokens {
        let t0 = Instant::now();
        let logits = step(t);
        report(t, &logits, t0.elapsed().as_secs_f64() * 1e3);
        if let Some(f) = &mut dump {
            f.write_all(&logits.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
    }
}

fn argmax(logits: &[f32]) -> u32 {
    (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap() as u32
}

/// top-5 と、logits の先頭3つと和を出す
fn report(t: u32, logits: &[f32], ms: f64) {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let top: Vec<String> = idx[..5].iter().map(|&i| format!("{i}:{:.3}", logits[i])).collect();
    println!("tok {t:>6} -> {} ({ms:.0} ms, first [{:.4} {:.4} {:.4}] sum {:.4})", top.join(" "), logits[0], logits[1], logits[2], logits.iter().sum::<f32>());
}

/// 文脈長の上限。OCTO_CTX で変えられる。VRAM_CTX (8192) より長くても、VRAM に余裕があれば global 層の KV は GPU に置く
fn n_ctx() -> usize {
    std::env::var("OCTO_CTX").ok().map_or(octoling::gpu::VRAM_CTX, |s| s.parse().expect("OCTO_CTX は数"))
}

/// serve の同時ストリーム数の上限。OCTO_STREAMS で変えられる (既定 4、最大 SPEC_T = 8)
fn n_streams() -> usize {
    std::env::var("OCTO_STREAMS").ok().map_or(4, |s| s.parse().expect("OCTO_STREAMS は数"))
}

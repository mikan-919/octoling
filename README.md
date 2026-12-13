# octoling

日本語 | [English](README.en.md)

[![CI](https://github.com/mikan-919/octoling/actions/workflows/ci.yml/badge.svg)](https://github.com/mikan-919/octoling/actions/workflows/ci.yml)

Thinking Machines Lab の言語モデル [Inkling-2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) の文章の部分を、NVIDIA の GPU 1枚で動かす推論エンジンです。Rust と CUDA で書いています。OpenAI 互換の HTTP API、ターミナルでの1回の質問、速さの測定の3つの使い方があります。

重みは3つの形式を読めます。公式の safetensors（NVFP4 と MXFP8）、[Strata](https://github.com/Niko1221/Strata) が配布する量子化済みの SQ-10（`.strata`、約 10.5 GB）、そして ISTA-DASLab が配布する GSQ-RCO 量子化の GGUF（`.gguf`）です。16 GB の GPU では SQ-10 を使うと全体が VRAM に載ります。生成には投機的デコード（小さなモデルが数トークン先を予想し、本体がそれを1回の計算でまとめて確かめる方法。採用するのは本体が確かめたトークンだけ）を使います。下書きモデルは、Inco AI が配布する [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)（`dflash2.safetensors`）か、公式の DSpark（`mtp.safetensors`）です。

開発と測定に使ったのは、RTX 5060 Ti 16 GB 1枚、Ryzen 7 7700、Windows 11 上の WSL2（割り当てた主記憶は約 25 GB）です。ほかの環境では確かめていません。

````console
$ octoling chat models/sq10 "Rustでフィボナッチ数列の10項目を求める関数を書いて" low
GPU に 11.47 GB 載せた (expert の枠 118 個、global 層の KV は f16)。残り 4.15 GB
下書きモデル (DFlash2) に 0.65 GB 載せた。残り 2.95 GB
The user asks in Japanese: write a function in Rust to compute 10 items of Fibonacci sequence. ...（思考。端末では灰色）
Rustでフィボナッチ数列の最初の10項目（0,1,1,2,3,...）を返す関数例：

```rust
fn fibonacci_ten() -> Vec<u64> {
...
prompt 34 tokens (0 reused, prefill 738 ms), generated 348 tokens (111.9 tok/s, 2.40 tokens per verify, draft 3.0 ms + verify 18.3 ms per step), stop

[stop: プロンプト 34 トークン、生成 348 トークン、4.4 秒、78.3 tok/s]
````

`prompt` で始まる行の `111.9 tok/s` は生成だけの速さで、最後の行の `78.3 tok/s` は prefill（入力のトークン列をまとめて処理し、KV キャッシュ（注意の計算で使う過去のトークンのキーと値）を作る段階）を含めた速さです。

## 目次

- [性能](#性能)
- [必要な環境](#必要な環境)
- [組み立て](#組み立て)
- [重みの用意](#重みの用意)
- [使い方](#使い方)
- [環境変数](#環境変数)
- [仕組み](#仕組み)
- [制約](#制約)
- [問題への対処](#問題への対処)
- [開発](#開発)
- [参考にしたもの](#参考にしたもの)
- [ライセンス](#ライセンス)

## 性能

### 下書きモデルの比較（DSpark と DFlash2）

条件：RTX 5060 Ti 16 GB・WSL2・SQ-10・貪欲法（温度 0）・各入力の後に 256 トークンを生成。commit c966b8a の `spec_bench` で、DSpark は `OCTO_DRAFT=dspark` を付けて測りました。入力は `prompt_ids` で作った次の4つです（括弧の中は reasoning_effort）。コードの依頼「Rustでフィボナッチ数列の10項目を求める関数を書いて」（low）、英語の文章の依頼「Write a short essay about why the sky is blue, for a curious ten-year-old.」（low）、日本語の依頼「日本の四季について、それぞれの特徴を説明してください」（low）、思考ありの依頼（列車が追いつく時刻を問う英語の文章題、high）。

| 入力 | 1ステップで確定するトークン数 DSpark | DFlash2 | tokens/s DSpark | DFlash2 |
|---|---|---|---|---|
| コードの依頼 | 2.67 | 3.82 | 132.0 | 178.2 |
| 英語の文章の依頼 | 1.72 | 2.31 | 98.1 | 119.3 |
| 日本語の依頼 | 1.42 | 2.02 | 87.7 | 113.8 |
| 思考ありの依頼 | 4.13 | 4.65 | 178.4 | 205.8 |

下書きなしの貪欲法は 88〜95 tokens/s でした。1ステップの下書きの時間は、どちらも約 3.2 ms です。VRAM は DSpark が 0.50 GB、DFlash2 が 0.65 GB です。下書きを止めるしきい値 `OCTO_TAU` を 0.15・0.25・0.35・0.5 で比べると、DFlash2 でも既定の 0.35 が4つの入力で最も速いか、それに近い値でした。

### 生成の速さ（Strata との比較）

この節の octoling の数字は DSpark で測ったものです。

条件：RTX 5060 Ti 16 GB・WSL2・SQ-10・貪欲法（温度 0）・各入力の後に 256 トークンを生成。Strata は 0.1.66 で、同じ SQ-10 と同じ下書きモデル（`--draft dspark`）を使いました。octoling は commit 2354069 の `spec_bench`（`OCTO_CTX=16384`）で測りました。GPU の温度の影響を減らすため、Strata と octoling を 60 秒の間を空けて交互に2回ずつ測っています。単位は tokens/s です。

| 入力 | 長さ（トークン） | Strata 1回目 | octoling 1回目 | Strata 2回目 | octoling 2回目 |
|---|---|---|---|---|---|
| コードの依頼 | 38 | 98.0 | 114.0 | 100.8 | 116.3 |
| 英語の文章の依頼 | 34 | 78.0 | 115.4 | 80.3 | 107.9 |
| 日本語の依頼 | 40 | 80.9 | 111.2 | 83.0 | 99.8 |
| 思考ありの依頼 | 56 | 94.8 | 138.4 | 98.2 | 142.1 |
| 連番のトークン ID（合成） | 1,000 | 78.9 | 303.2 | 86.9 | 311.5 |
| 文書の要約 | 3,203 | 104.3 | 116.5 | 111.6 | 120.3 |
| 連番のトークン ID（合成） | 8,000 | 106.3 | 140.2 | 114.2 | 132.7 |
| 文書 A | 3,091 | 95.6 | 134.8 | 92.8 | 128.8 |
| 文書 B | 2,885 | 96.8 | 132.0 | 91.4 | 133.5 |
| 文書 C | 2,498 | 93.9 | 115.7 | 91.6 | 119.9 |
| 文書 D | 3,463 | 90.2 | 132.6 | 94.9 | 132.7 |

測定に使った入力のファイルはこのリポジトリに入れていません。合成の入力は、続きを予想しやすいので下書きがよく当たります。

投機的デコードの速さは、生成される文によって変わります。計算の丸めが少し変わるだけで生成される文が変わり、下書きの当たり方も変わります。文書の要約（3,203 トークン）では、文が変わったときに 1 ステップで確定するトークン数が 2.67 から 2.03 に下がり、速さが約 95 tokens/s になった例がありました。同じ文を強制して比べると、この入力では octoling が 122〜131、Strata が 110 tokens/s でした。

prefill の expert の計算を int8 にした commit cd7fe40 では、prefill の丸めが変わったので、生成される文も変わりました。生成の計算は同じです。`spec_bench` で1回ずつ測ると、コードの依頼 119.4、日本語の依頼 107.7、文書の要約 99.7、文書 C 127.9 tokens/s でした（commit 2354069 では同じ測り方で 124.4、111.0、121.7、116.7）。文書の要約は、1 ステップで確定するトークン数が 2.67 から 1.90 に下がりました。

### Strata 0.2.23 との比較（採用・見送りの方針）

Strata `v0.2.23` のソース（`docs/INKLING_SM120.md`、`engine/include/strata/core/ink_*.hpp`、`engine/src/inkling2/cuda/ink_*.cuh`）を確認し、RTX 5060 Ti 16 GB（`sm_120`）・SQ-10 で実測したうえで採用・見送りを整理した。品質を変える近似は既定で有効にせず、オプトインに留める。

**採用・実装済み**
- **QSA Indexer 生成・検証・複数ストリームバッチカーネルの coalesced 32-SM 並列化** — `src/gpu.cu` の `qsa_k_proj_small`・`qsa_k_commit_small`・`qsa_k_proj_batch`・`qsa_k_commit_batch`・`qsa_q_raw_small`・`qsa_q_norm_small`（および `qsa_emit_k_blk`）で 4,608 バイト跨ぎの非 coalesced 読み込みを解消し、32 CTA に分割して重み読み込みを並列化した（浮動小数点の加算順は単一ワープ内積と同一で出力不変）。無負荷の RTX 5060 Ti 16 GB・SQ-10・`OCTO_CTX=16384` の実測では、8 層合計の QSA キー更新時間（`OCTO_STAMP=1`）が `verify8` で 1,503 µs → 148 µs（10.2 倍高速化）、貪欲法 4 トークン目でも 871 µs → 108 µs に短縮され、32 トークン英文プロンプト → 128 トークン生成（`spec_bench` 2 回計測）で貪欲法 **101.9/102.3 → 110.6/111.6 tok/s（+9.0%）**、DFlash2 投機的デコード **133.3/137.5 → 148.6/152.0 tok/s（+10.9%）** に向上した（19 トークン日本語プロンプト → 128 トークン生成でも貪欲法 111.6/111.7 tok/s、DFlash2 投機的デコード 147.3/150.1 tok/s、`MATCH`）。
- **`OCTO_ADAPT_FETCH=2`（公式重み向け適応型 expert VRAM キャッシュ）** — Strata 0.2.23 の `ink_expert_policy.hpp`・`adapt_coverage_rules.hpp` を `src/gpu.rs` の `XCache` に移植（オプトイン、既定 0）。VRAM 被覆率 15%〜65% の中域では 2 トークン周期・減衰 0.92（それ以外は 4 トークン周期・減衰 0.70）で指数移動平均を更新し、先頭 25% の可動枠をピン留めしたうえで、`usage >= 2.0` かつ `min_gain > 1.5` のヒステリシスを満たす hot expert だけを昇格させて PCIe スラッシングを防ぐ。
- **下書きモデルの VRAM 常駐ガード（`ink_draft_rule.hpp`）** — 既定の下書きモデル読み込み時に VRAM 空きが 800 MiB 未満なら読み込みを見送り、KV との圧迫や OOM を防ぐ（`OCTO_DRAFT=1` / `dspark` 明示時は強制読み込み）。複数ストリーム同時生成（`n > 1` の `batch_step`）では下書きモデルを自動で切る。
- **SuffixDrafter（`OCTO_SUFFIX=1`）** — Strata 0.2.23 の 4-way 接尾辞木ドラフタ（`src/suffix.rs`、`min_match=3`・`max_match=32`）を `spec_bench` に加えて `serve`・`chat` の `Engine` にも統合（オプトイン、既定 off）。重みファイル無しで反復パターンの下書きに使える。
- **4-row CPU expert（`OCTO_DOT_X4=1`）と Route tail skip（`OCTO_ROUTE_TAIL_SKIP=<rank>`）** — `src/kernels.rs` の `dot_4x4`（32 トークン英文プロンプトで `bench` prefill 386.0 → 394.1 tok/s）と、`src/model.rs` `route()` の末尾 expert 省略（rank 7+、share <= 0.05、累積上限 0.08、再正規化あり）をオプトイン（既定 off）で実装済み。
- **PDL（Programmatic Dependent Launch）および 0.2.22 互換仕様** — `griddepcontrol` によるカーネル起動待ち隠蔽（`src/gpu.cu` の `PDL()`）、`tool` メッセージの `name`、`reasoning_effort`、既定温度 1.0 はいずれも対応済み。

**見送り（理由）**
- **`STRATA_INK_SM120`（`COMPACT` / `EXACT`、`ink_sm120_table.hpp`）** — Strata の 5060 Ti 16 GB 向け `COMPACT` は **SQ-20** の 20〜23 層 MXFP8→SF4 変換・Q8 注意・FP8 KV であり（旧 `FP8_INPLACE` は FASTQ ツール呼び出しが 24/26 → 6/26 に劣化したため Strata 側でも廃止）、SQ-10 では octoling が既に全 expert の VRAM 常駐・Q8 注意（`mv3_q8`）・S6_K 出力層・8,192 超の FP8 KV を備えている。`EXACT` の NVFP4 L2 prefetch（`P_L2PF`）も SQ-20 の NVFP4 expert 向けで SQ-10（S2_K・S3_K）には該当しない。
- **1 トークン生成の Tensor Core 注意（`ink_attn_tc.cuh`、`P_TC_ATTN`）** — FP16 確率の近似を伴うほか、Strata 0.2.23 でも RTX 5090 / RTX PRO だけで有効化されており、5060 Ti では短〜中文脈の 1 トークン生成が遅くなるため無効（octoling は複数トークン検証の `attn_tc` / `attn_tc_qsa` で既に Tensor Core を使用）。
- **CPU prompt share（`pcie_share_rule.hpp`）・Layer-major coda prefill（`ink_rtx5060ti_opt.cuh`）** — 主記憶に溢れた expert の PCIe 転送向け（octoling は `hybrid_moe` で GPU/CPU の動的分担を実装済み）であり、全 expert が VRAM に入る SQ-10 には効果がない。
- **Deterministic prefill** — 固定分割リダクションにより prefill が 3.5%〜5.4% 遅くなるため見送り。
- **Turbo / turbo-max・Short-read** — 活性 expert 数や参照文脈長を削って答えを変える近似のため既定採用は見送り（オプトインの expert 省略は `OCTO_ROUTE_TAIL_SKIP` で対応）。

### prefill の速さ

同じ GPU で、`octoling bench`（commit cd7fe40）と Strata の `--bench --draft off` を交互に2回ずつ測りました（ミリ秒、短いほど速い）。Strata の時間は、出力の prefill の速さ（トークン/秒）から計算しました。

| 入力の長さ | Strata | octoling |
|---|---|---|
| 1,000 トークン | 514 / 500 | 407 / 407 |
| 3,203 トークン | 1,790 / 1,763 | 1,428 / 1,429 |
| 8,000 トークン | 4,641 / 4,644 | 3,526 / 3,525 |

### 長い文脈（FP8 の KV）

文脈長の上限（`OCTO_CTX`）が 8,192 を超えると、global 層の KV キャッシュを FP8（E4M3）で持ちます（`OCTO_KV`）。1 トークンの KV は 32 KB から 16 KB になり、16 GB の GPU で文脈 131,072 トークンが下書きモデルと一緒に入ります。KV は VRAM に余裕がある限り GPU に置き、足りなくなったときだけ主記憶に移して CPU で注意を計算します。公式の重みでも `OCTO_CTX=131072` なら GPU に載せられます。

条件：RTX 5060 Ti 16 GB・WSL2・SQ-10・DFlash2・貪欲法・各入力の後に 256 トークンを生成。入力は WikiText-103 の検証データをつないだ英語の文章です。単位は tokens/s です。

| 入力の長さ | KV | 貪欲法 | 投機的デコード |
|---|---|---|---|
| 30,000 トークン | f16 | 75.9 | 87.2 |
| 30,000 トークン | FP8 | 81.8 | 97.9 |
| 130,000 トークン | FP8 | 56.7 | 60.2 |

130,000 トークンの時の VRAM は、本体が 13.35 GB、DFlash2 が 0.65 GB で、残りは 0.59 GB でした。30,000 トークンの prefill は、f16 で 14.1 秒、FP8 で 14.5 秒です。

出力の違いは、30,000 トークンの後ろの 256 位置で f16 と比べました。KL ダイバージェンス（2 つの確率分布の違い。0 なら同じ）は平均 0.0021、第1候補の一致は 98.0%、正解のトークンの負の対数尤度は f16 が 1.633、FP8 が 1.627 でした。SQ-10 と公式の重みの KL ダイバージェンスは 0.05 前後です（Strata の公表値）。NVFP4（16 要素ごとに E4M3 のスケール）でも試すと、KL ダイバージェンスは 0.0051、第1候補の一致は 95.3% でした。

```sh
OCTO_KV=f16 nix develop -c target/release/examples/kv_quality models/sq10 @ids.txt 30000 256 f16.bin
OCTO_KV=fp8 nix develop -c target/release/examples/kv_quality models/sq10 @ids.txt 30000 256 fp8.bin
python examples/kv_compare.py f16.bin fp8.bin @ids.txt 30000
```

### 公式の重み

公式の safetensors（19.5 GB）は 16 GB の VRAM に入らないので、一部の expert（混合専門家モデルで、トークンごとに選ばれる小さな MLP）を主記憶に置きます。下書きなしの生成は約 60 tokens/s でした。

## 必要な環境

| 項目 | 条件 |
|---|---|
| GPU | NVIDIA の計算能力 12.0 のカード（GeForce RTX 50 シリーズ）。カーネルは実行時に `sm_120` 向けに翻訳する |
| VRAM | SQ-10 で約 12 GB（文脈 8,192 トークン、下書きモデルを含む）。文脈 131,072 トークンで約 14 GB。公式の重みは VRAM の空きに合わせて expert の置き場を決める |
| CPU | x86-64 で AVX-512 があるもの。無いと組み立てでエラーになる |
| 主記憶 | 重みのファイルを mmap する。公式の重みは 19.5 GB、SQ-10 は 10.5 GB。文脈を主記憶に残す分が既定で最大 4 GB |
| OS | Linux。確かめたのは WSL2 だけ |
| CUDA | ドライバと同じ版の NVRTC（実行時に CUDA C++ を翻訳するライブラリ）。flake では CUDA 13.3 の NVRTC を使う |
| Rust | 1.88 以降（edition 2024 と let チェーンを使う） |

## 組み立て

[Nix](https://nixos.org/) があれば、flake の開発用シェルに Rust と NVRTC が入ります。

```sh
git clone https://github.com/mikan-919/octoling
cd octoling
nix develop -c cargo build --release
```

実行ファイルは `target/release/octoling` にできます。flake の `LD_LIBRARY_PATH` は `libcuda.so` の場所として WSL2 の `/usr/lib/wsl/lib` と NixOS の `/run/opengl-driver/lib` を、ほかに NVRTC を指します。それ以外の Linux では、`libcuda.so` のあるディレクトリをこの変数に足してください。

Nix を使わない場合は、Rust と、ドライバに合う版の NVRTC（`libnvrtc.so`）を用意し、`LD_LIBRARY_PATH` に `libcuda.so` と `libnvrtc.so` のディレクトリを入れてから組み立てます。ドライバより新しい NVRTC が作る PTX はドライバが読めません。

```sh
export LD_LIBRARY_PATH=/path/to/libcuda:/path/to/libnvrtc
cargo build --release
```

`.cargo/config.toml` で `target-cpu=native` を指定しているので、組み立てたマシンと同じ種類の CPU で使ってください。

## 重みの用意

重みのディレクトリには `tokenizer.json` と、次のいずれかを置きます。下書きモデルは、`dflash2.safetensors` があれば DFlash2 を、無ければ `mtp.safetensors`（DSpark）を読みます。以下の例は [Hugging Face の CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)（`hf`）を使います。

### SQ-10（16 GB の GPU 向け）

SQ-10 は Strata が配布する量子化済みの重みです。トークナイザーと DSpark は公式のリポジトリから、DFlash2 は Inco AI のリポジトリから取ります。DFlash2 のファイル名は `model.safetensors` なので、`dflash2.safetensors` に変えて置きます。

```sh
hf download strata-engine/Inkling-2-Mini-Strata Inkling-2-Mini-SQ-10.strata --local-dir models/sq10
hf download thinkingmachines/Inkling-2-Mini tokenizer.json mtp.safetensors --local-dir models/sq10
hf download incoai/Inkling-2-Mini-DFlash2 model.safetensors --local-dir models/dflash2
mv models/dflash2/model.safetensors models/sq10/dflash2.safetensors
```

DFlash2 を使わない場合は、最後の2行を省きます。

octoling が読めるのは `.strata` の v1.1 で、expert が S2_K・S3_K・SF4 の SQ-10 だけです。SQ-15 などほかの組み合わせは読めません。

（実験）同じディレクトリに `experts.tq` があれば、そこにある expert は SQ-10 の S2_K・S3_K の代わりにトレリス量子化（重みを短いビット列の窓から計算で作る量子化。値の表を持たない）の重みで計算します。このとき `.strata` の該当する expert の本体は省けます。expert を平均約 2.1 ビットにした `experts.tq`（6.41 GB）と、expert の本体と使わない DSpark を除いた `.strata`（1.66 GB）の合計は 8.07 GB で、公式の重みとの KL ダイバージェンスは英語・コード・日本語の文章で SQ-10 より小さくなりました。生成の速さは SQ-10 の約 9 割です。`experts.tq` を作る道具はまだリポジトリにありません。

### GSQ-RCO GGUF（IQ3_S）

ISTA-DASLab が配布する [Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) は、混合同位量子化（GSQ）と RCO で expert を圧縮した重みです。GGUF ファイルの中に独自のチャットテンプレートが入っていますが、octoling は `serve` の組み込みテンプレートを使います。テンプレートは公式の `tokenizer.json` から取るので、公式リポジトリからコピーします。

```sh
hf download ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF --include "*IQ3_S.gguf" --local-dir models/gsq-rco
hf download thinkingmachines/Inkling-2-Mini tokenizer.json --local-dir models/gsq-rco
hf download incoai/Inkling-2-Mini-DFlash2 model.safetensors --local-dir models/dflash2
mv models/dflash2/model.safetensors models/gsq-rco/dflash2.safetensors
```

DFlash2 を使わない場合は、最後の2行を省きます。

読みられるのは GGUF v3 で、expert が IQ1_S・IQ1_M・IQ2_XXS・IQ2_XS・IQ2_S・IQ3_XXS・IQ3_S・Q2_0・IQ4_NL のいずれか、それ以外のテンソルが BF16・F32・Q8_0・Q4_K・Q5_K・Q6_K・IQ4_XS のビルドです。ほかの量子化の組み合わせや `dspark-*.gguf` は読めません。expert の量子化バイト列は VRAM に載せ、計算時に GPU が格子表を使って直接デ量子化します（`chat`・`bench`・`serve` で使えます）。`bench` で `OCTO_CPU=1` なら従来どおり CPU でデ量子化します。格子の値が整数の形式（IQ1_S・IQ1_M・IQ2_XXS・IQ2_XS・IQ2_S）の gate/up は、活性を 64 要素ごとに int8 にして dp4a（int8 4 つの積和を 1 命令で行う命令）で掛けます。注意の行列は SQ-10 と同じ行ごとのスケールの int8 に量子化し直して読み、出力層が IQ4_XS ならそのまま読みます。そのため GGUF の値をそのまま使う計算とは logits が少し違います（1,000 位置の教師強制で、正解の負の対数尤度は 2.954 から 2.963）。IQ2_S のビルド（9.3 GB）の生成は、下書きなしで約 100 tokens/s でした。DFlash2 を使うと、「下書きモデルの比較」の節と同じ4つの入力で、コードの依頼 133.8、英語の文章の依頼 100.3、日本語の依頼 94.2、思考ありの依頼 138.5 tokens/s でした（`spec_bench`、貪欲法、各入力の後に 256 トークン、RTX 5060 Ti 16 GB）。1,420 トークンの prefill は 1.1 秒でした。prefill の expert の積は、重みのタイルを f16 にしてテンソルコアで掛けます。

### 公式の重み

```sh
hf download thinkingmachines/Inkling-2-Mini --local-dir models/official
```

ディレクトリに `model-00001-of-00001.safetensors` があれば公式の重みを、無ければ `.gguf` のファイル、それも無ければ `.strata` のファイルを読みます。画像の部分の重みは使いません。

### QSA Indexer（`QSAW` v1、長い文脈の疎注意）

[tamanekokoro/Inkling-2-Mini-QSA-Indexer](https://huggingface.co/tamanekokoro/Inkling-2-Mini-QSA-Indexer) が配布する Qwen Sparse Attention（QSA）用のインデクサ（`inkling2-qsa-indexer-v3.bin`、22.5 MiB、`QSAW` v1 形式）を併用すると、全注意の 8 仮想層（`vl = 5, 11, 17, 23, 29, 35, 41, 47`）で 4 トークンごとのブロックを採点し、先頭の sink・末尾の local と上位の remote ブロックだけ（既定の予算 4,096 トークン）に注意を絞って長い文脈の prefill と生成を高速化できます。SQ-10・GGUF・公式の重みのどれとも組み合わせられます。

```sh
hf download tamanekokoro/Inkling-2-Mini-QSA-Indexer --include "inkling2-qsa-indexer-v3.bin" --local-dir models/qsa
```

使う時は `--qsa-indexer` フラグまたは `OCTO_QSA` 環境変数でファイル（または `models/qsa` ディレクトリ）を指定するか、`inkling2-qsa-indexer-v3.bin` を本体モデルと同じディレクトリに置きます（`Model::open` が `QSAW` ヘッダを自動検出します。自動検出を止めたい時は `OCTO_QSA=0`）。`serve`・`chat`・`bench` のどれでも同じオプションが使えます。

```sh
OCTO_CTX=65536 ./target/release/octoling bench models/sq10 @prompt.txt 128 \
  --qsa-indexer models/qsa/inkling2-qsa-indexer-v3.bin \
  --qsa-budget 4096 --qsa-local 256 --qsa-sink 16
```

予算以下の位置では密注意のまま計算し、予算を超えた位置から疎注意に切り替わります。文脈長が VRAM に収まらない時は global 層の KV を主記憶に置き、疎注意で選ばれたブロックだけを読みます（1M 文脈まで対応）。

## 使い方

`octoling` を引数なしで実行すると、使い方が出ます。

```text
octoling serve <重みのディレクトリ> [待ち受けアドレス (既定 127.0.0.1:8080)]
octoling chat <重みのディレクトリ> <メッセージ> [reasoning_effort (既定 high)]
octoling bench <重みのディレクトリ> <トークンID,トークンID,...> [生成するトークン数]
```

### ターミナルで1回質問する（chat）

```sh
./target/release/octoling chat models/sq10 "Rustの所有権を短く説明して" low
```

答えを流して表示し、思考は灰色で出します。サンプリングは温度 1.0、種は時刻から決めます。3つ目の引数は思考の量（[reasoning_effort](#reasoning_effort)）です。

### OpenAI 互換のサーバー（serve）

```sh
./target/release/octoling serve models/sq10 127.0.0.1:8080
```

```text
GPU に 11.47 GB 載せた (expert の枠 118 個、global 層の KV は f16)。残り 4.15 GB
下書きモデル (DFlash2) に 0.65 GB 載せた。残り 2.95 GB
http://127.0.0.1:8080/ でチャットの画面、http://127.0.0.1:8080/v1 で API を待ち受け中 (POST /v1/chat/completions, POST /v1/completions, GET /v1/models, GET /health、最大 4 ストリーム同時)
```

ブラウザで `http://127.0.0.1:8080/` を開くと、チャットの画面を使えます。答えを流して表示し、思考は折りたためる欄に出します。思考の量・temperature・top_p・top_k・min_p・システムプロンプトなどは「設定」で変えられ、会話はブラウザ（localStorage）に保存します。画面は `src/chat.html` を実行ファイルに埋め込んだもので、外部のファイルは読みません。

API のエンドポイントは `GET /health`（稼働確認・`max_ctx`・`max_streams` を即時応答）、`GET /v1/models`、`POST /v1/chat/completions`、`POST /v1/completions`（生の文字列またはトークン ID 配列の続きを生成）の4つです。モデルの ID は `inkling-2-mini` です。

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"日本の首都は？一言で"}],"reasoning_effort":"none","temperature":0,"max_tokens":512}'
```

```json
{"choices":[{"finish_reason":"stop","index":0,"message":{"content":"東京","reasoning_content":"The user asks in Japanese: \"日本の首都は？一言で\" ... Final: 東京.","role":"assistant"}}],"created":1795533966,"id":"chatcmpl-17955339666e8750","model":"inkling-2-mini","object":"chat.completion","usage":{"completion_tokens":101,"prompt_tokens":22,"total_tokens":123}}
```

思考は `reasoning_content`、答えは `content` に入ります。`reasoning_effort` が `none` でもモデルは短く考えるので、`max_tokens` が小さいと答えの前に止まります（`finish_reason` が `length`）。

サーバーは各リクエストのあとに、標準エラーへ次のような1行を出します。`reused` は前のリクエストの文脈を使い回したトークン数です。

```text
prompt 22 tokens (10 reused, prefill 58 ms), generated 101 tokens (126.2 tok/s, 2.30 tokens per verify, draft 3.0 ms + verify 14.9 ms per step), stop
```

#### 受け付ける項目

| 項目 | 説明 | 既定 |
|---|---|---|
| `messages` | `system`・`user`・`assistant`・`tool` のメッセージ（`/v1/chat/completions` 用）。`content` は文字列か、文章の部分の配列。`assistant` の `reasoning_content` と `tool_calls` も読む | `/v1/chat/completions` で必須 |
| `prompt` | `/v1/completions` 用の入力。空でない文字列（または1要素の文字列配列）、あるいはトークン ID（0〜200057）の配列 | `/v1/completions` で必須 |
| `reasoning_effort` | 思考の量。下の表 | `high`（0.9） |
| `max_tokens`・`max_completion_tokens` | 生成するトークン数の上限 | 文脈長の上限 |
| `temperature`・`top_p`・`top_k`・`min_p` | サンプリングの設定。`temperature` が 0 なら貪欲法。`min_p`（0.0〜1.0）は最大確率に対する相対下限で、先頭1件は必ず残す | 1.0・1.0・0・0.0（使わない） |
| `presence_penalty`・`frequency_penalty` | 生成済みトークンへの反復抑制ペナルティ（-2.0〜2.0）。出現済みトークンのロジットから `count * frequency_penalty + presence_penalty` を引く | 0.0・0.0 |
| `logit_bias` | トークン ID（文字列キー、0〜200057）ごとのロジット加算値（-100.0〜100.0）のオブジェクト | なし |
| `n` | 1 回のリクエストで生成する候補の数（1〜128）。各候補は独立な種（`seed` から派生）で生成して `choices` に返す | 1 |
| `seed` | 乱数の種 | 時刻から決める |
| `logprobs`・`top_logprobs` | `logprobs` を有効にすると（`/v1/completions` では 0〜20 の整数指定も可）、生成した各トークンの対数確率と上位候補（0〜20）を `choices[].logprobs` に返す | `false`・`0` |
| `stream` | `true` で Server-Sent Events で流す | `false` |
| `stream_options.include_usage` | 流す時に、最後にトークン数を送る | `false` |
| `tools` | 関数の定義。モデルの呼び出しは `tool_calls` で返し、`finish_reason` は `tool_calls` | なし |
| `stop` | 止めの文字列。文字列か配列で、その文字列が出たら生成を止め、`finish_reason` は `stop` になる | なし |
| `response_format` | `{"type": "text"}`・`{"type": "json_object"}`・`{"type": "json_schema", "json_schema": ...}`。`json_object` は JSON オブジェクトとして、`json_schema` は指定された JSON Schema（`/v1/chat/completions` では先頭の system メッセージにもスキーマを載せて文脈キャッシュに乗せる）に照らして生成後の本文を検証し、不正なら HTTP 400 を返す | `{"type": "text"}` |
| `tool_choice` | `none` はツールを渡さない。`required` はツール呼び出しを強制し、関数名の指定は指定の関数だけを呼び出す | `auto` |

<a name="reasoning_effort"></a>`reasoning_effort` は文字列か 0〜0.99 の数で、プロンプトの `Thinking effort level` に入ります。

| 文字列 | 値 |
|---|---|
| `none` | 0.0 |
| `minimal` | 0.1 |
| `low` | 0.2 |
| `medium` | 0.7 |
| `high` | 0.9 |
| `xhigh`・`max` | 0.99 |

#### 文脈の使い回しと連続バッチ

GPU は最大 `OCTO_STREAMS` 本（既定 4、最大 8、VRAM の空きに合わせて自動調整）のストリーム枠を持ちます。稼働中のストリームが 1 本だけのときは下書きモデル（または `SuffixDrafter`）で投機的デコードを行い、複数のリクエストや `n > 1` の候補が同時に走るときは連続バッチ（Continuous Batching）で並列に生成します。

次のリクエストのプロンプトが GPU スロットにある文脈の続きなら、増えた部分だけを prefill します。そうでない時は、主記憶（合計で最大 `OCTO_KV_GB`、既定 4 GB）や任意の SSD キャッシュ（`OCTO_KV_DISK_GB` / `OCTO_KV_DIR`）に残した過去の文脈から最も長く一致するものを GPU に戻してから続けます。同時接続数がストリーム枠を超えたときは、`OCTO_SWAP_TOKENS`（既定 256 トークン）ごとに生成途中の文脈を主記憶 / SSD へ一時退避して待機中のストリームへ枠を譲ります。読み書きが 30 秒間進まない接続は切ります。

### 速さを測る（bench）

`bench` は prefill と、下書きなしの貪欲法の生成を測ります。入力はトークン ID の列で、`@ファイル名` でファイルから読めます。`;` で区切ると、モデルを1回読み込んだまま複数の入力を続けて測ります。`serve` と同じ形のプロンプトのトークン ID は、例の `prompt_ids` で作れます。

```sh
nix develop -c cargo run --release --example prompt_ids -- models/sq10/tokenizer.json high "Rustの所有権を説明して" > prompt.txt
./target/release/octoling bench models/sq10 @prompt.txt 128
```

```text
GPU に 11.47 GB 載せた (expert の枠 118 個、global 層の KV は f16)。残り 4.15 GB
prefill 19 tokens: 66 ms, 286.0 tok/s
tok 200010 -> 200001:27.942 9850:8.904 2986:7.256 20698:7.141 18057:7.123 (66 ms, first [-2.0983 -4.4991 -1.8066] sum -2325645.5000)
generated 128 tokens: 98.3 tok/s
200001,200008,371,150409,171960,...
```

2行目は prefill の時間、3行目は最後の入力トークンの次の候補の上位5つ（トークン ID とロジット）、最後の行は生成したトークン ID です。投機的デコードの速さは、例の `spec_bench` で測ります（[開発](#開発)）。

## 環境変数

| 変数 | 意味 | 既定 |
|---|---|---|
| `OCTO_CTX` | 文脈長の上限（トークン）。global 層（文脈の全体を見る注意の層）の KV は VRAM に余裕がある限り GPU に置く。8,192 を超えると FP8 になり（`OCTO_KV`）、16 GB の GPU で 131,072 まで入る。VRAM が足りない場合だけ主記憶に置き、注意を CPU で計算して下書きモデルも使わない（1 トークンに 32 KB） | 8192 |
| `OCTO_KV` | global 層の KV キャッシュの形式。`bf16` か `fp8`（E4M3。1 トークンに 16 KB で、bf16 の半分）。`f16` は旧名として受け付ける（bf16 と同じ 2 バイト）。KV を主記憶に置くときは常に bf16 | `OCTO_CTX` が 8,192 を超えると `fp8`、それ以外は `bf16` |
| `OCTO_QSA` | QSA Indexer（`QSAW` v1）のファイルまたはディレクトリへのパス。`0` で自動検出を無効化（CLI フラグ `--qsa-indexer` が優先） | 重みディレクトリ内の `QSAW` v1 を自動検出 |
| `OCTO_QSA_BUDGET` | QSA 疎注意のトークン予算（`--qsa-budget` が優先） | 4096 |
| `OCTO_QSA_LOCAL` | QSA で末尾に必ず残す local トークン数（`--qsa-local` が優先） | 256 |
| `OCTO_QSA_SINK` | QSA で先頭に必ず残す sink トークン数（`--qsa-sink` が優先） | 16 |
| `OCTO_DRAFT` | `0` で下書きモデルを使わない。`dspark` で、`dflash2.safetensors` があっても DSpark を使う。公式の重みでは `1` の時だけ使う（確かめる計算が遅く、下書きの分を取り返せないことが多いため）。既定読み込み時は VRAM の空きが 800 MiB 未満なら見送る | SQ-10 は使う |
| `OCTO_SUFFIX` | `1` で接尾辞木の下書き（`SuffixDrafter`）を使う（DFlash2 / DSpark の代わり、重み不要）。オプトイン、既定は無効 | 無効 |
| `OCTO_TAU` | 下書きを止めるしきい値。下書きの第1候補の確率の積がこれを下回ったら、そこで下書きを止める。実際のしきい値は、それまでの当たり方で 0.5〜2 倍に補正する | 0.35 |
| `OCTO_STREAMS` | `serve` が GPU に確保する同時ストリーム枠の数（1〜8。VRAM の空きに収まる数へ自動調整） | 4 |
| `OCTO_SWAP_TOKENS` | 同時接続がストリーム枠を超えたとき、アクティブ枠を一時退避して待機ストリームへ譲るトークン間隔（`0` で退避無効） | 256 |
| `OCTO_KV_GB` | `serve` が主記憶に残す KV スナップショットの合計上限（GB） | 4 |
| `OCTO_KV_DISK_GB` / `OCTO_KV_DIR` | `serve` の SSD KV キャッシュの上限（GB）と保存先ディレクトリ（`OCTO_KV_DISK_GB > 0` または `OCTO_KV_DIR` 指定で有効化） | 無効 |
| `OCTO_EXPERT_SLOTS` | 公式の重みで、主記憶の expert を VRAM に置く枠の数（最大 255） | VRAM の空きから決める |
| `OCTO_ADAPT_FETCH` | 公式の重みで、使用頻度（EMA）とヒステリシスに基づいて主記憶の hot expert を VRAM 枠へ昇格する（`2` で Strata 0.2.23 互換のピン留め・被覆率別周期を有効化）。オプトイン、既定は `0`（無効） | 0 |
| `OCTO_DOT_X4` | 公式の重みで、CPU expert を 4 行分で積和する（4 行 x 4 トークン）。検証バッチで効く（割り当て 8 以上）。オプトイン、既定は無効 | 無効 |
| `OCTO_ROUTE_TAIL_SKIP` | ルーターが選んだ末尾ランク（例：`7`）以下の重みの小さい expert を省略して再正規化する（品質を変える近似、オプトイン、既定は無効） | 無効 |
| `OCTO_THREADS` | CPU の計算のスレッド数 | 論理コア数の半分 |
| `OCTO_REPEAT` | bench・spec_bench で入力の列を繰り返す回数 | 1 |
| `OCTO_STEP` | bench で prefill を使わず、1トークンずつ処理する | なし |
| `OCTO_CPU` | bench で GPU を使わず CPU だけで処理する | なし |

開発用の変数は [開発](#開発) にあります。

## 仕組み

### 処理の流れ

Inkling-2 Mini の文章の部分は 24 層で、そのうち 6〜17 層を3回繰り返して通ります（合わせて 48 回の層の通過）。各層の MLP は 128 個の expert から、トークンごとに 8 個を選びます。

- **prefill:** 最大 1,536 トークンをまとめて、テンソルコア（GPU の行列積専用の演算器）で計算します。重みを読む回数をトークン数で割れるので、計算の速さが上限になります。
- **生成:** 1トークンごとの計算は、重みをメモリから読む速さが上限になります。カーネルの列を CUDA Graph（GPU の処理の並びを記録して、まとめて再生する仕組み）に記録して再生し、起動の待ち時間を減らしています。
- **投機的デコード:** 下書きモデルが最大 7 トークン先を予想します。どちらの下書きモデルも、本体の4つの層の出力を入力にし、8 トークンのブロックを1回の計算で予想します。DSpark は3層で、語彙全体のロジットに前のトークンからの補正（Markov ヘッド）を足します。DFlash2 は5層で、注意と MLP の前後に2タップの動的畳み込み（1つ前の位置の値を、隠れ状態から計算した係数で混ぜる処理）を入れ、各位置のロジットの上位 16 個から、隣り合う候補の組の点数で1本の経路を選びます。DFlash2 の1ステップの処理も CUDA Graph に記録して再生します（WSL2 ではカーネルの起動1回に CPU の時間が約 11 µs かかり、下書きモデルには小さいカーネルが多いため）。本体は最大 8 トークンを1回で計算し、予想と一致した所までを確定します。8 トークン以下の計算は、重みを1回読むあいだに全トークン分を掛ける専用のカーネルで行います。確認の注意は、KV を共有する3ヘッド × トークン数の行をまとめてテンソルコアで計算し、KV を1回だけ読みます（1トークンの生成は、ワープの和で計算する別のカーネル）。

### 重みの形式と置き場

| | 公式の safetensors | SQ-10 |
|---|---|---|
| 大きさ | 19.5 GB | 10.5 GB |
| expert | NVFP4（0〜19 層）と MXFP8（20〜23 層） | S2_K・S3_K・SF4（2〜4 ビット） |
| 本体の行列 | BF16 | 多くは int8（行ごとのスケール）、global 層の QKV は BF16 |
| 出力層 | BF16 | 6 ビット（S6_K） |
| 置き場 | MXFP8 の expert は主記憶に置き、VRAM の枠に載っている分は GPU で、残りは CPU で計算する | 全部 VRAM |

SQ-10 の expert は、量子化したまま GPU で展開してテンソルコアに渡します。prefill では、S2_K と S3_K の重みを int8 に直し、活性も int8 にして（gate/up の入力は 64 要素ごと、down の入力は 32 要素ごとのスケール）、int8 のテンソルコアで掛けます。Strata の expert のカーネルも、64 要素ごとに int8 にした活性を受け取ります。CPU 側の計算（公式の重みの一部の expert、長い文脈の注意）は AVX-512 で行います。

### ソースの構成

| ファイル | 内容 |
|---|---|
| `src/main.rs` | コマンドの入口 |
| `src/serve.rs` | チャットのテンプレート、サンプリング、ツール呼び出しの解釈、HTTP サーバー |
| `src/chat.html` | serve が `GET /` で返すチャットの画面 |
| `src/gpu.rs`・`src/gpu.cu` | GPU の順伝播と CUDA のカーネル |
| `src/gpu/draft.rs` | 下書きモデル DSpark |
| `src/gpu/dflash2.rs` | 下書きモデル DFlash2 |
| `src/gpu/host_attn.rs` | 主記憶の KV に対する注意（CPU） |
| `src/model.rs` | CPU だけの順伝播（GPU 版と比べる基準） |
| `src/gguf.rs` | GSQ-RCO `.gguf` の読み込みとデ量子化 |
| `src/qsa.rs` | `QSAW` v1（QSA Indexer）の読み込みと CPU 参照実装 |
| `src/kv_cache.rs`・`src/pool.rs` | RAM / SSD の 2 階層 KV キャッシュ、常駐スレッドプール |
| `src/suffix.rs` | 接尾辞木の下書き（`SuffixDrafter`、`OCTO_SUFFIX=1`） |
| `src/strata.rs` | `.strata` の読み込み |
| `src/tq.rs` | `experts.tq`（トレリス量子化の expert）の読み込み |
| `src/st.rs`・`src/nvfp4.rs`・`src/kernels.rs` | safetensors の読み込み、NVFP4 の展開、AVX-512 の内積 |

## 制約

- 文章だけを扱います。`content` に画像などの文章以外の部分があると HTTP 400 を返します。
- モデルは Inkling-2 Mini だけです。
- サンプリング・出力指定は `temperature`・`top_p`・`top_k`・`min_p`・`presence_penalty`・`frequency_penalty`・`logit_bias`・`seed`・`stop`・`n`・`logprobs`・`top_logprobs`・`response_format` です。`user`・`service_tier` などその他の付帯項目は無視します。
- `response_format` は `{"type": "text"}`・`{"type": "json_object"}`・`{"type": "json_schema", "json_schema": ...}` を受け付けます。`json_object` と `json_schema` は生成後の本文を検証し（`stream: true` のときは検証に通ってからイベントを流す）、検証に失敗したときは HTTP 400 を返します。トークン選択の文法強制はしないため、`json_object` ではプロンプトでも JSON 出力を指示してください（`json_schema` では `/v1/chat/completions` の先頭 system メッセージにスキーマ指示を自動で添えます）。
- 投機的デコードの出力は、下書きなしの貪欲法の出力と同じとは限りません。確かめる計算（複数トークン）と1トークンずつの計算で足し算の順番が違い、第1候補と第2候補の差が小さい所で選ぶトークンが変わることがあります。
- 認証はありません。外から接続できるアドレスで待ち受ける時は注意してください。

## 問題への対処

| 症状 | 確かめること |
|---|---|
| 組み立てで `AVX-512 が必要` | CPU に AVX-512 があるか。`.cargo/config.toml` の `target-cpu=native` を消していないか |
| 起動時に `Unable to dynamically load the "nvrtc" shared library` | `LD_LIBRARY_PATH` に `libnvrtc.so` のディレクトリがあるか。Nix では `nix develop -c` を付けて実行する |
| カーネルの読み込みで失敗する | NVRTC の版がドライバより新しくないか。GPU が計算能力 12.0 か |
| `に safetensors も .strata もない` | 重みのディレクトリに `model-00001-of-00001.safetensors`、`.gguf`、`.strata` のいずれかがあるか |
| `tokenizer.json を読めない` | 重みのディレクトリに `tokenizer.json` があるか |
| 起動時に VRAM が足りない | ほかのプロセスが VRAM を使っていないか。`OCTO_CTX` を小さくするか、`OCTO_DRAFT=0` で下書きモデルを読まない |
| HTTP 400 `文脈長の上限を超えている` | プロンプトが `OCTO_CTX` 以上の長さ。`OCTO_CTX` を大きくする |
| 答えが空で `finish_reason` が `length` | 思考で `max_tokens` を使い切っている。`max_tokens` を大きくするか、`reasoning_effort` を下げる |

## 開発

```sh
nix develop -c cargo test --release
```

単体のテストは CPU だけで動き、GPU のカーネルが翻訳できるかも確かめます。モデルを使う確認は例（`examples/`）で行います。CI（GitHub Actions）では、テストに加えて `cargo fmt --check` と `cargo clippy --release --all-targets -- -D warnings` も実行します。

| 例 | 内容 |
|---|---|
| `spec_test <重み> <トークン ID のファイル>` | 投機的デコードの部品（確かめる計算と巻き戻し、KV）が1トークンずつの計算と一致するかを確かめる。`MATCH` と `kv MATCH` が出れば一致 |
| `spec_bench <重み> <入力;入力...> <トークン数>` | 下書きなしの貪欲法と投機的デコードの速さ、1ステップの内訳（下書き・確かめ・後処理の時間）、確定したトークン数の分布を出す。`OCTO_FORCE=ファイル` で生成する文を固定し、同じ文で速さを比べられる |
| `prompt_ids <tokenizer.json> <reasoning_effort> <本文>` | serve と同じ形のプロンプトのトークン ID を出す |
| `logprobs_check <重み> <@トークン ID のファイル> [トークン数] [top_logprobs]` | 1トークンずつの経路と投機的デコード経路で、各位置の `logprobs` / `top_logprobs` を比べる |
| `kv_quality <重み> <@トークン ID のファイル> <prefill するトークン数> <1つずつ入れるトークン数> <出力ファイル>` | 長い入力の後ろの位置の logits を書き出す。KV の形式（`OCTO_KV`）を変えた 2 つの出力を `examples/kv_compare.py` で比べ、KL ダイバージェンスと第1候補の一致率を出す（numpy が要る） |

```sh
nix develop -c cargo build --release --examples
nix develop -c target/release/examples/spec_bench models/sq10 @prompt.txt 256
```

開発用の環境変数：

| 変数 | 意味 |
|---|---|
| `OCTO_STAMP` | 生成の CUDA Graph のカーネルごとに GPU の時刻を記録し、カーネルの種類別の時間を出す |
| `OCTO_PROF` | 層や区切りごとに GPU と CPU の時間を出す |
| `OCTO_TRACE` | CPU 版の各層の出力を、llama.cpp の `l_out-N` と比べられる形で出す |
| `OCTO_DUMP` | CPU 版（`OCTO_CPU`）で、MoE の入力とルーターが選んだ expert と重みを、指定したファイルに1件ずつ書き出す（層 u32、入力 f32 × 2304、expert u32 × 8、重み f32 × 8）。量子化の誤差を実際の活性で測るのに使う |
| `OCTO_GPU_DUMP` | GPU 版で `OCTO_DUMP` と同じ形式のファイルを書く。通常（CUDA Graph 再生）は `OCTO_GG_CPU=1` が必要。GPU dequant 経路の h を見るときは `OCTO_TRACE=1` を併用する（グラフを切って層ごとに読むので遅い） |
| `OCTO_CPU_H` | `OCTO_GPU_DUMP` の書き出しついでに、CPU 側の `OCTO_DUMP` ファイルと先頭から比べ、最初の大きな差分とトークンごとの最大差分を出す。expert の id と重みの最初の不一致も出す（GPU dequant 経路では GPU が選んだ id/重みを記録する） |
| `OCTO_GG_CPU` | GGUF の expert を GPU の dequant カーネルではなく CPU で計算する（切り分け用） |
| `OCTO_GG_SCALAR` | GGUF の prefill の expert の積を、テンソルコアではなく検証と同じスカラーのカーネルで計算する（比べる用） |
| `OCTO_CPU_KV_F16` / `OCTO_CPU_KV_BF16` | CPU 版の KV を GPU と同じ丸めにする（`1` で両方、`k` / `v` で片方）。CPU と GPU の logits を同じ精度で比べるのに使う |
| `OCTO_FORCE` | spec_bench で、本体が選んだトークンをファイルのトークン ID の列に置き換える |

## 参考にしたもの

- 順伝播の仕様は [llama.cpp](https://github.com/ggml-org/llama.cpp) の `src/models/inkling2.cpp` と `inkling2-loop.cpp` に合わせました。
- `.strata` の形式は [Strata](https://github.com/Niko1221/Strata)（MIT）の `strata_reader.cpp`・`ink_manifest.h`・`sk_codecs.cpp` に合わせました。
- QSA Indexer（`QSAW` v1）の形式とブロック採点の計算は [Tamanekokko/Strata](https://github.com/Tamanekokko/Strata)（MIT）の `tools/qsa/train_qsa_modal_v3.py`・`inkling2_engine.cu` および [tamanekokoro/Inkling-2-Mini-QSA-Indexer](https://huggingface.co/tamanekokoro/Inkling-2-Mini-QSA-Indexer) に合わせました。
- 下書きモデル DSpark の構造は [Xolotl](https://github.com/Indras-Mirror/Xolotl)（MIT）の `src/program/inkling_dspark.cpp` と、llama.cpp の `src/models/dspark.cpp` に合わせました。
- 下書きモデル DFlash2 の計算は [z-lab/dflash](https://github.com/z-lab/dflash) の `dflash/model.py`、[SGLang](https://github.com/sgl-project/sglang) の `srt/models/dflash.py`、[incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)（Apache-2.0）の `sglang_inkling_dflash2.py` に合わせました。方式の説明は [Inco AI のブログ](https://inco.ai/blog/dflash2/) にあります。

## ライセンス

[MIT License](LICENSE) です。モデルの重みには、それぞれの配布元のライセンスと利用規定が適用されます。

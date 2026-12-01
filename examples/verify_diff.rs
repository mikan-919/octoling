//! 同じトークン列で、1トークンずつの forward と、verify・prefill の logits を比べる。
//! 使い方: verify_diff <重みのディレクトリ> <プロンプト> <比べるトークン数>
//! 貪欲法で n トークン作り、先頭から t トークン (1..=SPEC_T) ずつ verify した各行と、
//! prefill (プロンプト + 先頭 i+1 トークン) の最後の行を forward と比べる。KL は softmax の差 (0 なら同じ)。
//! 計算の順番の違いだけなら KL の平均は 0.01 を下回る。OCTO_POS を付けると位置ごとの KL を出す
use octoling::gpu::{Gpu, SPEC_T, VRAM_CTX};
use std::path::Path;

fn argmax(l: &[f32]) -> usize {
    (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a))).unwrap()
}

fn logp(l: &[f32]) -> Vec<f64> {
    let m = l.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
    let z = l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
    l.iter().map(|&x| x as f64 - z).collect()
}

fn kl(p: &[f32], q: &[f32]) -> f64 {
    let (lp, lq) = (logp(p), logp(q));
    lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum()
}

#[derive(Default)]
struct Acc(f64, f64, usize, usize);
impl Acc {
    fn add(&mut self, i: usize, base: &[f32], v: &[f32]) {
        let k = kl(base, v);
        if std::env::var_os("OCTO_POS").is_some() {
            print!("{i}:{k:.3} ");
        }
        self.0 += k;
        self.1 = self.1.max(k);
        self.2 += (argmax(base) != argmax(v)) as usize;
        self.3 += 1;
    }
    fn show(&self, label: &str) {
        println!("{label}: KL mean {:.4} max {:.4}, argmax flips {}/{}", self.0 / self.3 as f64, self.1, self.2, self.3);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let p = a[2].strip_prefix('@').map_or(a[2].clone(), |f| std::fs::read_to_string(f).unwrap());
    let p: Vec<u32> = p.trim().split(',').map(|t| t.trim().parse().unwrap()).collect();
    let n: usize = a[3].parse().unwrap();
    let mut g = Gpu::new(octoling::model::Model::open(Path::new(&a[1])), VRAM_CTX);

    // 基準: forward で n トークン。want[i] を入れた後の logits が base[i]
    let mut l = g.prefill(&p);
    let (mut want, mut base) = (vec![], vec![]);
    for _ in 0..n {
        want.push(argmax(&l) as u32);
        l = g.forward(*want.last().unwrap());
        base.push(l.clone());
    }

    for t in 1..=SPEC_T {
        g.reset();
        g.prefill(&p);
        let mut acc = Acc::default();
        let (mut i, mut tok_diff) = (0, 0);
        while i + t <= n {
            let toks = g.verify(&want[i..i + t]);
            for r in 0..t {
                let l = g.verify_logits(r);
                // verify が返す位置 (GPU で求めた最大) は、同じ行の logits の最大と同じはず
                tok_diff += (toks[r] as usize != argmax(&l)) as usize;
                acc.add(i + r, &base[i + r], &l);
            }
            i += t;
        }
        acc.show(&format!("verify t={t}"));
        if tok_diff > 0 {
            eprintln!("warning: verify t={t}: verify argmax differed from post-softcap logits at {tok_diff} positions");
        }
    }

    let mut acc = Acc::default();
    for i in 0..n {
        g.reset();
        let mut q = p.clone();
        q.extend(&want[..=i]);
        acc.add(i, &base[i], &g.prefill(&q));
    }
    acc.show("prefill");
}

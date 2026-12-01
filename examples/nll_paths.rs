//! 同じ文書で、forward (1トークンずつ) と verify (8 トークンずつ) の教師強制の NLL を比べる。
//! 使い方: nll_paths <重みのディレクトリ> <@トークン ID のファイル> <prefill するトークン数> <比べる位置の数>
use octoling::gpu::{Gpu, SPEC_T};
use std::path::Path;

fn nll(l: &[f32], y: u32) -> f64 {
    let m = l.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
    let z = l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
    z - l[y as usize] as f64
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ids: Vec<u32> = std::fs::read_to_string(a[2].strip_prefix('@').unwrap()).unwrap().trim().split(',').map(|t| t.trim().parse().unwrap()).collect();
    let (n0, n1): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let mut g = Gpu::new(octoling::model::Model::open(Path::new(&a[1])), n0 + n1 + SPEC_T);
    let mut l = g.prefill(&ids[..n0]);
    let mut f = 0.0;
    for i in n0..n0 + n1 {
        f += nll(&l, ids[i]);
        l = g.forward(ids[i]);
    }
    g.reset();
    let l0 = g.prefill(&ids[..n0]);
    let mut v = nll(&l0, ids[n0]);
    let mut i = n0;
    while i + SPEC_T <= n0 + n1 {
        g.verify(&ids[i..i + SPEC_T]);
        for r in 0..SPEC_T {
            if i + r + 1 < n0 + n1 {
                v += nll(&g.verify_logits(r), ids[i + r + 1]);
            }
        }
        i += SPEC_T;
    }
    println!("forward NLL {:.4}, verify NLL {:.4} ({} 位置)", f / n1 as f64, v / (i - n0) as f64, n1);
}

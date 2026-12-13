//! 複数ストリームを支える 2 階層 KV キャッシュ (RAM オフロード + SSD 永続キャッシュ) と、
//! アクティブストリーム退避 (Preemption) 用の RAM / SSD オフロード。
//!
//! - Tier 1 (VRAM): `Gpu` が保持する `n_streams` 本のライブスロット
//! - Tier 2 (RAM): LRU キャッシュ (`OCTO_KV_GB`、既定 4.0 GB)。SSD キャッシュ有効時は追い出されたエントリを非同期に SSD へ退避する
//! - Tier 3 (SSD): モデル・KV レイアウト署名付きの永続キャッシュ (既定無効。`OCTO_KV_DISK_GB` > 0 または `OCTO_KV_DIR` 指定で有効化)

use crate::gpu::KvSnap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::SystemTime;

const MAGIC: &[u8; 8] = b"OCTOKV01";
const HEADER_BYTES: usize = 8 + 8 + 4 + 4 + 8 + 4 + 8; // 44B
const IO_BUF: usize = 1 << 20;
const FLAG_HEAD: u32 = 1 << 0;
const FLAG_DRAFT: u32 = 1 << 1;
const FLAG_QSA: u32 = 1 << 2;
/// SSD 読み込みコスト (SWA リング含む ~250MB) を回収できる最小トークン利得
const DEFAULT_SSD_MIN_GAIN: usize = 64;

/// 検索ヒットした階層
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvTier {
    Ram,
    Ssd,
}

impl KvTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::Ram => "RAM",
            Self::Ssd => "SSD",
        }
    }
}

/// Drop 時に一時 SSD ファイルを自動削除するガード
pub struct TempKvFile(PathBuf);

impl Drop for TempKvFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// 一時退避 (preempt) されたアクティブストリームの KV。Drop 時に一時 SSD ファイルを自動削除する
pub enum PausedKv {
    Ram(KvSnap),
    Disk(TempKvFile),
}

impl PausedKv {
    pub fn ram_bytes(&self) -> usize {
        match self {
            Self::Ram(s) => s.bytes(),
            Self::Disk(_) => 0,
        }
    }

    pub fn tier_label(&self) -> &'static str {
        match self {
            Self::Ram(_) => "RAM",
            Self::Disk(_) => "SSD",
        }
    }
}

struct DiskEntry {
    path: PathBuf,
    tokens: Vec<u32>,
    bytes: u64,
}

struct InFlight {
    id: u64,
    snap: Arc<KvSnap>,
}

struct DiskWrite {
    id: u64,
    path: PathBuf,
    sig: u64,
    snap: Arc<KvSnap>,
}

struct DiskDone {
    id: u64,
    entry: Option<DiskEntry>,
}

/// RAM + SSD の 2 階層 KV キャッシュ
pub struct KvStore {
    sig: u64,
    ram_max: usize,
    disk_max: usize,
    disk_dir: Option<PathBuf>,
    ssd_min_gain: usize,
    ram: Vec<Arc<KvSnap>>,
    in_flight: Vec<InFlight>,
    disk: Vec<DiskEntry>,
    next_id: u64,
    paused_seq: AtomicU64,
    disk_tx: Option<mpsc::SyncSender<DiskWrite>>,
    done_rx: Option<mpsc::Receiver<DiskDone>>,
}

impl KvStore {
    /// 環境変数 (`OCTO_KV_GB`, `OCTO_KV_DISK_GB`, `OCTO_KV_DIR`) から設定を読んで構築する。
    /// SSD キャッシュは既定で無効 (`OCTO_KV_DISK_GB > 0` または `OCTO_KV_DIR` 指定で有効化)
    pub fn from_env(sig: u64) -> Self {
        let ram_gb = std::env::var("OCTO_KV_GB").ok().map_or(4.0, |s| s.parse::<f64>().expect("OCTO_KV_GB は数"));
        let has_dir = std::env::var("OCTO_KV_DIR").is_ok_and(|s| !s.trim().is_empty());
        let default_disk = if has_dir { 16.0 } else { 0.0 };
        let disk_gb = std::env::var("OCTO_KV_DISK_GB").ok().map_or(default_disk, |s| s.parse::<f64>().expect("OCTO_KV_DISK_GB は数"));
        let ram_max = (ram_gb.max(0.0) * 1e9) as usize;
        let disk_max = (disk_gb.max(0.0) * 1e9) as usize;
        let dir = (disk_max > 0).then(default_disk_dir);
        let store = Self::new(sig, ram_max, dir, disk_max);
        if let Some(d) = &store.disk_dir {
            eprintln!(
                "KV キャッシュ: RAM 上限 {:.1} GB、SSD 上限 {:.1} GB ({}、既存 {} 件)",
                ram_max as f64 / 1e9,
                disk_max as f64 / 1e9,
                d.display(),
                store.disk.len()
            );
        }
        store
    }

    pub fn new(sig: u64, ram_max: usize, disk_dir: Option<PathBuf>, disk_max: usize) -> Self {
        let mut store = Self {
            sig,
            ram_max,
            disk_max,
            disk_dir: None,
            ssd_min_gain: DEFAULT_SSD_MIN_GAIN,
            ram: vec![],
            in_flight: vec![],
            disk: vec![],
            next_id: 1,
            paused_seq: AtomicU64::new(1),
            disk_tx: None,
            done_rx: None,
        };
        if disk_max > 0
            && let Some(dir) = disk_dir
        {
            match fs::create_dir_all(&dir) {
                Ok(()) => {
                    store.scan_disk(&dir);
                    let (wtx, wrx) = mpsc::sync_channel::<DiskWrite>(4);
                    let (dtx, drx) = mpsc::channel::<DiskDone>();
                    std::thread::Builder::new()
                        .name("octo-kv-ssd".into())
                        .spawn(move || {
                            while let Ok(job) = wrx.recv() {
                                let entry = match write_snap_file(&job.path, job.sig, &job.snap) {
                                    Ok(bytes) => Some(DiskEntry { path: job.path, tokens: job.snap.tokens.clone(), bytes }),
                                    Err(e) => {
                                        eprintln!("SSD KV キャッシュの書き込み失敗: {e}");
                                        None
                                    }
                                };
                                if dtx.send(DiskDone { id: job.id, entry }).is_err() {
                                    break;
                                }
                            }
                        })
                        .expect("SSD キャッシュスレッドを起動できない");
                    store.disk_dir = Some(dir);
                    store.disk_tx = Some(wtx);
                    store.done_rx = Some(drx);
                }
                Err(e) => {
                    eprintln!("SSD KV キャッシュ領域 {} を作れないため無効化: {e}", dir.display());
                }
            }
        }
        store
    }

    /// 起動時に既存 SSD キャッシュのヘッダーだけを走査してインデックスを作る
    fn scan_disk(&mut self, dir: &Path) {
        let Ok(rd) = fs::read_dir(dir) else {
            return;
        };
        let mut found: Vec<(SystemTime, DiskEntry)> = vec![];
        for ent in rd.flatten() {
            let path = ent.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            // 前回終了時に残った一時ファイルや paused 退避ファイルを掃除する
            if name.ends_with(".tmp") || name.starts_with("paused_") {
                let _ = fs::remove_file(&path);
                continue;
            }
            if !name.ends_with(".kv") {
                continue;
            }
            let mtime = ent.metadata().and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
            if let Some(entry) = read_header(&path, self.sig) {
                found.push((mtime, entry));
            }
        }
        // 新しい順 (LRU 先頭が最新)
        found.sort_by_key(|a| std::cmp::Reverse(a.0));
        self.disk = found.into_iter().map(|(_, e)| e).collect();
        self.trim_disk();
    }

    /// バックグラウンド SSD 書き込みの完了通知を取り込む
    pub fn poll(&mut self) {
        let Some(rx) = &self.done_rx else {
            return;
        };
        let mut done = vec![];
        while let Ok(d) = rx.try_recv() {
            done.push(d);
        }
        for d in done {
            if let Some(pos) = self.in_flight.iter().position(|f| f.id == d.id) {
                self.in_flight.remove(pos);
            }
            if let Some(entry) = d.entry {
                self.disk.retain(|e| e.path != entry.path && e.tokens != entry.tokens);
                self.disk.insert(0, entry);
            }
        }
        self.trim_disk();
    }

    fn trim_disk(&mut self) {
        if self.disk_max == 0 {
            return;
        }
        let mut total: u64 = self.disk.iter().map(|e| e.bytes).sum();
        while total > self.disk_max as u64 && self.disk.len() > 1 {
            if let Some(old) = self.disk.pop() {
                total = total.saturating_sub(old.bytes);
                let _ = fs::remove_file(&old.path);
            }
        }
    }

    pub fn enabled(&self) -> bool {
        self.ram_max > 0 || self.disk_dir.is_some()
    }

    pub fn ram_max(&self) -> usize {
        self.ram_max
    }

    pub fn ram_used(&self) -> usize {
        self.ram.iter().map(|s| s.bytes()).sum()
    }

    /// 完全に同じトークン列が RAM / 書き込み中 / SSD のいずれかにあるか
    pub fn has_exact(&mut self, tokens: &[u32]) -> bool {
        self.poll();
        self.ram.iter().any(|s| s.tokens == tokens) || self.in_flight.iter().any(|f| f.snap.tokens == tokens) || self.disk.iter().any(|d| d.tokens == tokens)
    }

    /// 完全に同じトークン列が十分な属性 (`head`, `draft`) 付きで既にキャッシュにあるか。
    /// `need_head` で既存の RAM エントリが単独所有なら `head` フラグを昇格させて再保存を避ける
    pub fn has_exact_for(&mut self, tokens: &[u32], need_head: bool, need_draft: bool) -> bool {
        self.poll();
        if let Some(i) = self.ram.iter().position(|s| s.tokens == tokens) {
            if need_draft && !self.ram[i].has_draft {
                return false;
            }
            if need_head && !self.ram[i].head {
                if let Some(s) = Arc::get_mut(&mut self.ram[i]) {
                    s.head = true;
                } else {
                    return false;
                }
            }
            return true;
        }
        if !need_head && !need_draft {
            return self.in_flight.iter().any(|f| f.snap.tokens == tokens) || self.disk.iter().any(|d| d.tokens == tokens);
        }
        false
    }

    /// 増分保存のベースになるスナップショットを RAM から取り出す。
    /// `head` のときと共有中は `fixed` を複製せず `rows` / `qsa_k` だけを複製する
    pub fn take_base(&mut self, tokens: &[u32]) -> KvSnap {
        self.poll();
        let base = (0..self.ram.len()).filter(|&i| tokens.starts_with(&self.ram[i].tokens)).max_by_key(|&i| self.ram[i].tokens.len());
        match base {
            Some(i) if self.ram[i].head => self.ram[i].clone_prefix_base(),
            Some(i) => {
                let arc = self.ram.remove(i);
                Arc::try_unwrap(arc).unwrap_or_else(|a| a.clone_prefix_base())
            }
            None => KvSnap::default(),
        }
    }

    /// スナップショットを RAM キャッシュへ登録し、上限を超えた古いエントリは非同期に SSD へ退避する
    pub fn put(&mut self, snap: KvSnap) {
        self.poll();
        if snap.tokens.is_empty() {
            return;
        }
        let arc = Arc::new(snap);
        if self.ram_max == 0 {
            self.spill_to_disk(arc);
            return;
        }
        self.ram.retain(|s| s.tokens != arc.tokens);
        self.ram.insert(0, arc);
        let mut total: usize = self.ram.iter().map(|s| s.bytes()).sum();
        while total > self.ram_max && self.ram.len() > 1 {
            if let Some(evicted) = self.ram.pop() {
                total = total.saturating_sub(evicted.bytes());
                self.spill_to_disk(evicted);
            }
        }
    }

    fn spill_to_disk(&mut self, snap: Arc<KvSnap>) {
        let (Some(dir), Some(tx)) = (&self.disk_dir, &self.disk_tx) else {
            return;
        };
        if snap.tokens.len() < self.ssd_min_gain {
            return;
        }
        if self.in_flight.iter().any(|f| f.snap.tokens == snap.tokens) || self.disk.iter().any(|d| d.tokens == snap.tokens) {
            return;
        }
        let hash = tokens_hash(self.sig, &snap.tokens);
        let path = dir.join(format!("{hash:016x}_{}.kv", snap.tokens.len()));
        let id = self.next_id;
        self.next_id += 1;
        if tx.try_send(DiskWrite { id, path, sig: self.sig, snap: Arc::clone(&snap) }).is_ok() {
            self.in_flight.push(InFlight { id, snap });
        }
    }

    /// prompt の真のプレフィックスとして最長のスナップショットを RAM → 書き込み中 → SSD から探す。
    /// live_len (すでに GPU にあるプレフィックス長) より有利なときだけ Some((snap, tier)) を返す
    pub fn lookup(&mut self, prompt: &[u32], live_len: usize) -> Option<(Arc<KvSnap>, KvTier)> {
        self.poll();
        let best_ram = (0..self.ram.len())
            .filter(|&i| self.ram[i].tokens.len() < prompt.len() && prompt.starts_with(&self.ram[i].tokens))
            .max_by_key(|&i| self.ram[i].tokens.len());
        let ram_len = best_ram.map_or(0, |i| self.ram[i].tokens.len());

        let best_flight = (0..self.in_flight.len())
            .filter(|&i| self.in_flight[i].snap.tokens.len() < prompt.len() && prompt.starts_with(&self.in_flight[i].snap.tokens))
            .max_by_key(|&i| self.in_flight[i].snap.tokens.len());
        let flight_len = best_flight.map_or(0, |i| self.in_flight[i].snap.tokens.len());

        let mem_best = live_len.max(ram_len).max(flight_len);

        let best_disk = (0..self.disk.len())
            .filter(|&i| self.disk[i].tokens.len() < prompt.len() && prompt.starts_with(&self.disk[i].tokens))
            .max_by_key(|&i| self.disk[i].tokens.len());
        let disk_len = best_disk.map_or(0, |i| self.disk[i].tokens.len());

        // SSD 読み込みは最小利得を満たすときだけ採用する
        if let Some(di) = best_disk
            && disk_len > mem_best
            && disk_len - mem_best >= self.ssd_min_gain
        {
            let path = self.disk[di].path.clone();
            if let Some(snap) = read_snap_file(&path, self.sig) {
                self.disk[..=di].rotate_right(1);
                let arc = Arc::new(snap);
                if self.ram_max > 0 {
                    self.ram.retain(|s| s.tokens != arc.tokens);
                    self.ram.insert(0, Arc::clone(&arc));
                    let mut total: usize = self.ram.iter().map(|s| s.bytes()).sum();
                    while total > self.ram_max && self.ram.len() > 1 {
                        if let Some(evicted) = self.ram.pop() {
                            total = total.saturating_sub(evicted.bytes());
                            self.spill_to_disk(evicted);
                        }
                    }
                }
                return Some((arc, KvTier::Ssd));
            }
            // 壊れていた/消えていたファイルはインデックスから外す
            self.disk.remove(di);
        }

        if ram_len >= flight_len && ram_len > live_len {
            let i = best_ram.unwrap();
            self.ram[..=i].rotate_right(1);
            return Some((Arc::clone(&self.ram[0]), KvTier::Ram));
        }
        if flight_len > live_len {
            let i = best_flight.unwrap();
            return Some((Arc::clone(&self.in_flight[i].snap), KvTier::Ram));
        }
        None
    }

    /// 同時実行数超過で一時退避 (preempt) するストリームの KV を RAM または SSD 一時ファイルへ逃がす
    pub fn offload_paused(&mut self, snap: KvSnap, paused_ram_bytes: usize) -> PausedKv {
        self.poll();
        let bytes = snap.bytes();
        // まず古いプレフィックスキャッシュを削って paused 用の RAM 枠を空ける
        if self.ram_max > 0 {
            let mut prefix_bytes: usize = self.ram.iter().map(|s| s.bytes()).sum();
            while prefix_bytes + paused_ram_bytes + bytes > self.ram_max && !self.ram.is_empty() {
                if let Some(evicted) = self.ram.pop() {
                    prefix_bytes = prefix_bytes.saturating_sub(evicted.bytes());
                    self.spill_to_disk(evicted);
                }
            }
        }
        // それでも RAM 予算に収まらなければ SSD へ退避する
        if let Some(dir) = &self.disk_dir
            && self.ram_max > 0
            && paused_ram_bytes + bytes > self.ram_max
        {
            let seq = self.paused_seq.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!("paused_{}_{seq}.kv", std::process::id()));
            match write_snap_file(&path, self.sig, &snap) {
                Ok(_) => return PausedKv::Disk(TempKvFile(path)),
                Err(e) => eprintln!("paused KV の SSD 退避に失敗 (RAM に保持): {e}"),
            }
        }
        PausedKv::Ram(snap)
    }

    /// 一時退避していたストリームの KV を復元する (SSD の場合は読み込み後に Drop で削除)
    pub fn reload_paused(&self, kv: PausedKv) -> Option<(KvSnap, &'static str)> {
        match kv {
            PausedKv::Ram(snap) => Some((snap, "RAM")),
            PausedKv::Disk(file) => read_snap_file(&file.0, self.sig).map(|s| (s, "SSD")),
        }
    }
}

pub fn default_disk_dir() -> PathBuf {
    if let Ok(d) = std::env::var("OCTO_KV_DIR")
        && !d.trim().is_empty()
    {
        return PathBuf::from(d);
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg).join("octoling").join("kv");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join(".cache").join("octoling").join("kv");
    }
    std::env::temp_dir().join("octoling-kv")
}

fn tokens_hash(sig: u64, tokens: &[u32]) -> u64 {
    let mut h = sig ^ 0x9e37_79b9_7f4a_7c15;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn write_snap_file(path: &Path, sig: u64, snap: &KvSnap) -> std::io::Result<u64> {
    let tmp = path.with_extension("kv.tmp");
    let res = (|| -> std::io::Result<u64> {
        let f = File::create(&tmp)?;
        let mut w = BufWriter::with_capacity(IO_BUF, f);
        let has_qsa = !snap.qsa_k.is_empty();
        let flags = (if snap.head { FLAG_HEAD } else { 0 }) | (if snap.has_draft { FLAG_DRAFT } else { 0 }) | (if has_qsa { FLAG_QSA } else { 0 });
        let n_tokens = snap.tokens.len() as u32;
        let fixed_len = snap.fixed.len() as u64;
        let n_rows = snap.rows.len() as u32;
        let row_len = snap.rows.first().map_or(0, Vec::len) as u64;
        for r in &snap.rows {
            debug_assert_eq!(r.len() as u64, row_len);
        }
        w.write_all(MAGIC)?;
        w.write_all(&sig.to_le_bytes())?;
        w.write_all(&flags.to_le_bytes())?;
        w.write_all(&n_tokens.to_le_bytes())?;
        w.write_all(&fixed_len.to_le_bytes())?;
        w.write_all(&n_rows.to_le_bytes())?;
        w.write_all(&row_len.to_le_bytes())?;
        for &t in &snap.tokens {
            w.write_all(&t.to_le_bytes())?;
        }
        w.write_all(&snap.fixed)?;
        for r in &snap.rows {
            w.write_all(r)?;
        }
        let mut extra = 0u64;
        if has_qsa {
            let n_qsa = snap.qsa_k.len() as u32;
            let qsa_len = snap.qsa_k[0].len() as u64;
            for q in &snap.qsa_k {
                debug_assert_eq!(q.len() as u64, qsa_len);
            }
            w.write_all(&n_qsa.to_le_bytes())?;
            w.write_all(&qsa_len.to_le_bytes())?;
            for q in &snap.qsa_k {
                w.write_all(q)?;
            }
            extra = 12 + n_qsa as u64 * qsa_len;
        }
        w.flush()?;
        drop(w);
        fs::rename(&tmp, path)?;
        Ok(HEADER_BYTES as u64 + n_tokens as u64 * 4 + fixed_len + n_rows as u64 * row_len + extra)
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

struct ParsedHeader {
    head: bool,
    has_draft: bool,
    has_qsa: bool,
    n_tokens: usize,
    fixed_len: usize,
    n_rows: usize,
    row_len: usize,
    base_bytes: u64,
    total_bytes: u64,
}

fn parse_header_buf(buf: &[u8; HEADER_BYTES], expected_sig: u64, file_len: u64) -> Option<ParsedHeader> {
    if &buf[0..8] != MAGIC {
        return None;
    }
    let sig = u64::from_le_bytes(buf[8..16].try_into().ok()?);
    if sig != expected_sig {
        return None;
    }
    let flags = u32::from_le_bytes(buf[16..20].try_into().ok()?);
    let has_qsa = flags & FLAG_QSA != 0;
    let n_tokens = u32::from_le_bytes(buf[20..24].try_into().ok()?) as usize;
    let fixed_len = u64::from_le_bytes(buf[24..32].try_into().ok()?) as usize;
    let n_rows = u32::from_le_bytes(buf[32..36].try_into().ok()?) as usize;
    let row_len = u64::from_le_bytes(buf[36..44].try_into().ok()?) as usize;
    let base_bytes = (HEADER_BYTES as u64)
        .checked_add((n_tokens as u64).checked_mul(4)?)?
        .checked_add(fixed_len as u64)?
        .checked_add((n_rows as u64).checked_mul(row_len as u64)?)?;
    if n_tokens == 0 {
        return None;
    }
    if has_qsa {
        if file_len < base_bytes.checked_add(12)? {
            return None;
        }
    } else if file_len != base_bytes {
        return None;
    }
    Some(ParsedHeader {
        head: flags & FLAG_HEAD != 0,
        has_draft: flags & FLAG_DRAFT != 0,
        has_qsa,
        n_tokens,
        fixed_len,
        n_rows,
        row_len,
        base_bytes,
        total_bytes: file_len,
    })
}

fn read_header(path: &Path, expected_sig: u64) -> Option<DiskEntry> {
    let f = File::open(path).ok()?;
    let file_len = f.metadata().ok()?.len();
    let mut r = BufReader::new(f);
    let mut hbuf = [0u8; HEADER_BYTES];
    r.read_exact(&mut hbuf).ok()?;
    let h = parse_header_buf(&hbuf, expected_sig, file_len)?;
    let mut tbuf = vec![0u8; h.n_tokens * 4];
    r.read_exact(&mut tbuf).ok()?;
    let tokens = tbuf.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
    Some(DiskEntry { path: path.to_path_buf(), tokens, bytes: h.total_bytes })
}

fn read_snap_file(path: &Path, expected_sig: u64) -> Option<KvSnap> {
    let f = File::open(path).ok()?;
    let file_len = f.metadata().ok()?.len();
    let mut r = BufReader::with_capacity(IO_BUF, f);
    let mut hbuf = [0u8; HEADER_BYTES];
    r.read_exact(&mut hbuf).ok()?;
    let h = parse_header_buf(&hbuf, expected_sig, file_len)?;
    let mut tbuf = vec![0u8; h.n_tokens * 4];
    r.read_exact(&mut tbuf).ok()?;
    let tokens = tbuf.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
    let mut fixed = vec![0u8; h.fixed_len];
    r.read_exact(&mut fixed).ok()?;
    let mut rows = Vec::with_capacity(h.n_rows);
    for _ in 0..h.n_rows {
        let mut row = vec![0u8; h.row_len];
        r.read_exact(&mut row).ok()?;
        rows.push(row);
    }
    let mut qsa_k = Vec::new();
    if h.has_qsa {
        let mut qhdr = [0u8; 12];
        r.read_exact(&mut qhdr).ok()?;
        let n_qsa = u32::from_le_bytes(qhdr[0..4].try_into().ok()?) as usize;
        let qsa_len = u64::from_le_bytes(qhdr[4..12].try_into().ok()?) as usize;
        let expected = h.base_bytes.checked_add(12)?.checked_add((n_qsa as u64).checked_mul(qsa_len as u64)?)?;
        if file_len != expected {
            return None;
        }
        qsa_k.reserve(n_qsa);
        for _ in 0..n_qsa {
            let mut q = vec![0u8; qsa_len];
            r.read_exact(&mut q).ok()?;
            qsa_k.push(q);
        }
    }
    Some(KvSnap { tokens, head: h.head, has_draft: h.has_draft, fixed, rows, qsa_k })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn dummy_snap(tokens: Vec<u32>, fixed_bytes: usize, row_bytes: usize, head: bool, has_draft: bool) -> KvSnap {
        let fixed: Vec<u8> = (0..fixed_bytes).map(|i| (i * 13 + tokens[0] as usize) as u8).collect();
        let rows: Vec<Vec<u8>> = (0..4).map(|r| (0..row_bytes).map(|i| (i * 7 + r + tokens.len()) as u8).collect()).collect();
        KvSnap { tokens, head, has_draft, fixed, rows, qsa_k: Vec::new() }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("octoling_kv_test_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn roundtrip_ram_spill_to_ssd_and_restart_reload() {
        let dir = temp_dir("roundtrip");
        let sig = 0x1122_3344_5566_7788;
        let s1 = dummy_snap((1..=80).collect(), 256, 64, false, true);
        let s2 = dummy_snap((100..=180).collect(), 256, 64, true, false);
        let sz = s1.bytes();

        // RAM 上限を 1 件分にして、2 件目を入れたら 1 件目が SSD へ溢れるようにする
        let mut store = KvStore::new(sig, sz, Some(dir.clone()), 16 * 1024 * 1024);
        store.put(s1.clone());
        store.put(s2.clone());
        // バックグラウンド書き込み完了を待つ
        let t0 = Instant::now();
        while !store.in_flight.is_empty() && t0.elapsed() < Duration::from_secs(5) {
            store.poll();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(store.in_flight.is_empty());
        assert_eq!(store.disk.len(), 1);
        drop(store);

        // 再起動を模擬: 新しい KvStore が SSD ヘッダーを走査して復元できる
        let mut store2 = KvStore::new(sig, 1024 * 1024, Some(dir.clone()), 16 * 1024 * 1024);
        assert_eq!(store2.disk.len(), 1);
        let mut query: Vec<u32> = (1..=80).collect();
        query.push(999);
        let (got, tier) = store2.lookup(&query, 0).expect("SSD から復元できる");
        assert_eq!(tier, KvTier::Ssd);
        assert_eq!(got.tokens, s1.tokens);
        assert_eq!(got.fixed, s1.fixed);
        assert_eq!(got.rows, s1.rows);
        assert_eq!(got.has_draft, s1.has_draft);
        assert_eq!(got.head, s1.head);

        // 2 回目は RAM に昇格済みなので RAM ヒットする
        let (_, tier2) = store2.lookup(&query, 0).expect("RAM に昇格している");
        assert_eq!(tier2, KvTier::Ram);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ignores_incompatible_signature_on_ssd() {
        let dir = temp_dir("sig");
        fs::create_dir_all(&dir).unwrap();
        let snap = dummy_snap((1..=80).collect(), 128, 32, false, false);
        let path = dir.join("test.kv");
        write_snap_file(&path, 0xaaaa, &snap).unwrap();

        let store = KvStore::new(0xbbbb, 1024 * 1024, Some(dir.clone()), 16 * 1024 * 1024);
        assert!(store.disk.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn paused_kv_offloads_to_ssd_and_cleans_up() {
        let dir = temp_dir("paused");
        let sig = 0xdead_beef;
        let snap = dummy_snap((1..=16).collect(), 512, 64, false, false);
        let mut store = KvStore::new(sig, 100, Some(dir.clone()), 16 * 1024 * 1024);

        // RAM 上限 (100B) を超えるので SSD 一時ファイルへ退避される
        let p = store.offload_paused(snap.clone(), 0);
        let path = match &p {
            PausedKv::Disk(file) => file.0.clone(),
            PausedKv::Ram(_) => panic!("SSD へ退避されるはず"),
        };
        assert!(path.exists());

        let (restored, tier) = store.reload_paused(p).expect("paused SSD 復元");
        assert_eq!(tier, "SSD");
        assert_eq!(restored.fixed, snap.fixed);
        assert_eq!(restored.rows, snap.rows);
        assert!(!path.exists(), "復元後に一時ファイルが削除される");

        // 復元されずに Drop された場合も一時ファイルが削除される
        let p2 = store.offload_paused(snap, 0);
        let path2 = match &p2 {
            PausedKv::Disk(file) => file.0.clone(),
            PausedKv::Ram(_) => panic!("SSD へ退避されるはず"),
        };
        assert!(path2.exists());
        drop(p2);
        assert!(!path2.exists(), "Drop 時に一時ファイルが削除される");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn roundtrip_snap_with_qsa_k() {
        let dir = temp_dir("qsa");
        fs::create_dir_all(&dir).unwrap();
        let sig = 0x5153_4157_0000_0001;
        let mut snap = dummy_snap((1..=80).collect(), 256, 64, true, false);
        snap.qsa_k = (0..8).map(|l| (0..20 * 256).map(|i| ((i * 11 + l * 3) & 0xff) as u8).collect()).collect();
        let path = dir.join("qsa.kv");
        let written = write_snap_file(&path, sig, &snap).unwrap();
        assert_eq!(written, fs::metadata(&path).unwrap().len());
        let got = read_snap_file(&path, sig).expect("QSA 付きスナップショットを復元できる");
        assert_eq!(got.tokens, snap.tokens);
        assert_eq!(got.fixed, snap.fixed);
        assert_eq!(got.rows, snap.rows);
        assert_eq!(got.qsa_k, snap.qsa_k);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn take_base_head_skips_fixed_and_has_exact_for_promotes() {
        let mut store = KvStore::new(1, 1024 * 1024, None, 0);
        let s = dummy_snap((1..=32).collect(), 4096, 64, false, false);
        store.put(s.clone());
        // 通常エントリを head 要件で問い合わせると head に昇格し、再保存不要になる
        assert!(store.has_exact_for(&s.tokens, true, false));
        assert!(!store.has_exact_for(&s.tokens, false, true));
        // head の take_base は rows を引き継ぎつつ fixed を複製しない
        let mut query = s.tokens.clone();
        query.push(999);
        let base = store.take_base(&query);
        assert_eq!(base.tokens, s.tokens);
        assert_eq!(base.rows, s.rows);
        assert!(base.fixed.is_empty());
        assert!(store.has_exact(&s.tokens), "head エントリは RAM に残る");
    }

    #[test]
    fn offload_paused_trims_prefix_cache_before_ssd() {
        let dir = temp_dir("trim_prefix");
        let sig = 0x1234_5678;
        let s1 = dummy_snap((1..=80).collect(), 1024, 64, false, false);
        let s2 = dummy_snap((100..=180).collect(), 1024, 64, false, false);
        let sz = s1.bytes();
        // RAM 上限をちょうど 1 件分にしてプレフィックスキャッシュを 1 件入れる
        let mut store = KvStore::new(sig, sz, Some(dir.clone()), 16 * 1024 * 1024);
        store.put(s1);
        assert_eq!(store.ram.len(), 1);
        // paused を 1 件退避すると、プレフィックスキャッシュを削って RAM に収まる (SSD へ落とさない)
        let p = store.offload_paused(s2, 0);
        assert!(matches!(p, PausedKv::Ram(_)));
        assert!(store.ram.is_empty());
        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }
}

//! 単一生産者・単一消費者のロックフリー f32 リングバッファ。
//! 音声コールバックから確保もロックもなしで使う。
use std::{
    cell::UnsafeCell,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

struct Shared {
    buf: Box<[UnsafeCell<f32>]>,
    mask: usize,
    /// 書き込み済みの総数 (wrapping)。生産者だけが更新する。
    write: AtomicUsize,
    /// 読み出し済みの総数 (wrapping)。消費者だけが更新する。
    read: AtomicUsize,
}
// SAFETY: 生産者は [write, read + cap) の区間、消費者は [read, write) の区間だけに触れる。
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Producer(Arc<Shared>);
pub struct Consumer(Arc<Shared>);

/// 容量は 2 のべき乗に切り上げる。
pub fn ring(capacity: usize) -> (Producer, Consumer) {
    let cap = capacity.max(2).next_power_of_two();
    let shared = Arc::new(Shared {
        buf: (0..cap).map(|_| UnsafeCell::new(0.0)).collect(),
        mask: cap - 1,
        write: AtomicUsize::new(0),
        read: AtomicUsize::new(0),
    });
    (Producer(shared.clone()), Consumer(shared))
}

impl Producer {
    pub fn len(&self) -> usize {
        let s = &self.0;
        s.write
            .load(Ordering::Relaxed)
            .wrapping_sub(s.read.load(Ordering::Acquire))
    }
    pub fn free(&self) -> usize {
        self.0.buf.len() - self.len()
    }
    /// 入るだけ書き込み、書き込んだ数を返す。
    pub fn push(&mut self, data: &[f32]) -> usize {
        let s = &self.0;
        let write = s.write.load(Ordering::Relaxed);
        let n = data.len().min(self.free());
        for (i, &value) in data[..n].iter().enumerate() {
            // SAFETY: 上の区間の不変条件。
            unsafe { *s.buf[write.wrapping_add(i) & s.mask].get() = value };
        }
        s.write.store(write.wrapping_add(n), Ordering::Release);
        n
    }
}

impl Consumer {
    pub fn len(&self) -> usize {
        let s = &self.0;
        s.write
            .load(Ordering::Acquire)
            .wrapping_sub(s.read.load(Ordering::Relaxed))
    }
    /// あるだけ読み出し、読み出した数を返す。
    pub fn pop(&mut self, out: &mut [f32]) -> usize {
        let s = &self.0;
        let read = s.read.load(Ordering::Relaxed);
        let n = out.len().min(self.len());
        for (i, slot) in out[..n].iter_mut().enumerate() {
            // SAFETY: 上の区間の不変条件。
            *slot = unsafe { *s.buf[read.wrapping_add(i) & s.mask].get() };
        }
        s.read.store(read.wrapping_add(n), Ordering::Release);
        n
    }
    /// 古い方から最大 n サンプル捨てる。
    pub fn skip(&mut self, n: usize) -> usize {
        let s = &self.0;
        let n = n.min(self.len());
        let read = s.read.load(Ordering::Relaxed);
        s.read.store(read.wrapping_add(n), Ordering::Release);
        n
    }
}

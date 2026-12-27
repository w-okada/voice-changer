//! 素通し (passthrough) とモニター出力用のサンプルレート変換 (モノラル)。有理比 L/M の多相 FIR (Kaiser 窓の sinc)。
//!
//! 変換の経路の周波数変換はコア API (エンジン、`rvcn/resample.hpp`) の中で行う。この実装が残っているのは、
//! 素通し (入力をそのまま出力へ流す確認用の動作) と、モニターのデバイスに合わせる変換がエンジンを通らないため。設計値 (零交差 64、β 10、遮断 0.95) は
//! エンジンのものと同じにしてある。
//! 入力 n サンプルに対する出力数は整数演算で決まり、n * L が M で割り切れる塊 (10 ms 単位など) では
//! 毎回ちょうど n * L / M 個になる。群遅延は `delay_out()` (出力サンプル数)。
use std::collections::VecDeque;

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > 1e-12 * sum {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        k += 1.0;
    }
    sum
}

pub struct Resampler {
    from: u32,
    to: u32,
    l: usize,
    m: usize,
    taps: usize,
    /// [位相][タップ]
    table: Vec<f32>,
    /// 直近の入力 (先頭が最も古い)。常に taps - 1 個以上の履歴を持つ。
    hist: VecDeque<f32>,
    /// 次の出力の位置 (入力サンプル単位の整数部は hist の先頭からの相対、分数部は phase / L)。
    pos: usize,
    phase: usize,
}

impl Resampler {
    /// 片側の零交差数 (エンジンの変換器と同じ設計値)。
    const ZEROS: usize = 64;
    /// 遮断 (−6 dB)。低い方のナイキスト周波数に対する比 (エンジンの変換器と同じ設計値)。
    const CUTOFF: f64 = 0.95;

    pub fn new(from: u32, to: u32) -> Resampler {
        assert!(from > 0 && to > 0);
        let g = gcd(from as u64, to as u64);
        let (l, m) = ((to as u64 / g) as usize, (from as u64 / g) as usize);
        // 下げるときは遮断を出力側のナイキストに合わせ、その分だけ長くする
        let scale = if m > l { m as f64 / l as f64 } else { 1.0 };
        let half = (Self::ZEROS as f64 * scale).ceil() as usize;
        let taps = 2 * half;
        let cutoff = Self::CUTOFF / scale; // 入力のナイキストに対する比 (少し内側)
        let beta = 10.0;
        let i0b = bessel_i0(beta);
        let mut table = vec![0f32; l * taps];
        for p in 0..l {
            let frac = p as f64 / l as f64;
            let mut sum = 0.0;
            let mut row = vec![0f64; taps];
            for (t, value) in row.iter_mut().enumerate() {
                // タップ t は入力位置 (t - half + 1)、出力は位置 frac
                let x = (t as f64 - half as f64 + 1.0) - frac;
                let r = x / half as f64;
                let w = if r.abs() >= 1.0 {
                    0.0
                } else {
                    bessel_i0(beta * (1.0 - r * r).sqrt()) / i0b
                };
                let s = if x.abs() < 1e-12 {
                    1.0
                } else {
                    (std::f64::consts::PI * cutoff * x).sin() / (std::f64::consts::PI * cutoff * x)
                };
                *value = cutoff * s * w;
                sum += *value;
            }
            for (t, value) in row.iter().enumerate() {
                table[p * taps + t] = (value / sum) as f32; // 位相ごとに直流利得 1
            }
        }
        let mut r = Resampler {
            from,
            to,
            l,
            m,
            taps,
            table,
            hist: VecDeque::new(),
            pos: 0,
            phase: 0,
        };
        r.reset();
        r
    }

    pub fn from_rate(&self) -> u32 {
        self.from
    }
    pub fn to_rate(&self) -> u32 {
        self.to
    }
    pub fn is_identity(&self) -> bool {
        self.l == 1 && self.m == 1
    }
    /// 群遅延 (出力サンプル数、切り捨て)。
    pub fn delay_out(&self) -> usize {
        if self.is_identity() {
            0
        } else {
            (self.taps / 2) * self.l / self.m
        }
    }

    pub fn reset(&mut self) {
        self.hist.clear();
        // 先頭に無音の履歴を置く (最初の出力から因果的に計算できるように)
        self.hist.extend(std::iter::repeat_n(0.0, self.taps - 1));
        self.pos = 0;
        self.phase = 0;
    }

    /// `input` を取り込み、作れるだけの出力を `out` に追記する。
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.is_identity() {
            out.extend_from_slice(input);
            return;
        }
        self.hist.extend(input.iter().copied());
        // 出力 1 個には hist[pos .. pos + taps] が必要
        while self.pos + self.taps <= self.hist.len() {
            let row = &self.table[self.phase * self.taps..(self.phase + 1) * self.taps];
            let (a, b) = self.hist.as_slices();
            let mut acc = 0f32;
            if self.pos + self.taps <= a.len() {
                for (x, c) in a[self.pos..self.pos + self.taps].iter().zip(row) {
                    acc += x * c;
                }
            } else {
                for (t, c) in row.iter().enumerate() {
                    let i = self.pos + t;
                    acc += if i < a.len() { a[i] } else { b[i - a.len()] } * c;
                }
            }
            out.push(acc);
            self.phase += self.m;
            self.pos += self.phase / self.l;
            self.phase %= self.l;
        }
        // 使い終わった入力を捨てる
        let drop = self.pos.min(self.hist.len());
        self.hist.drain(..drop);
        self.pos -= drop;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, freq: f64, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / rate as f64).sin() as f32)
            .collect()
    }

    #[test]
    fn exact_block_counts_and_tone_quality() {
        for (from, to) in [
            (48000, 16000),
            (44100, 16000),
            (16000, 48000),
            (40000, 48000),
            (32000, 44100),
            (48000, 48000),
            (40000, 16000),
        ] {
            let mut r = Resampler::new(from, to);
            let block = from as usize / 100 * 8; // 80 ms
            let input = sine(from, 440.0, block * 30);
            let mut out = Vec::new();
            for chunk in input.chunks(block) {
                let before = out.len();
                r.process(chunk, &mut out);
                assert_eq!(out.len() - before, to as usize / 100 * 8, "{from}->{to}");
            }
            // 群遅延 (入力 taps/2 サンプル = 小数の出力サンプル) だけ遅らせた 440 Hz の正弦と比べる
            let delay_s = if from == to {
                0.0
            } else {
                (r.taps / 2) as f64 / from as f64
            };
            let skip = r.delay_out() + to as usize / 50;
            let (mut sig, mut err) = (0f64, 0f64);
            for (i, &v) in out.iter().enumerate().skip(skip) {
                let ideal =
                    (2.0 * std::f64::consts::PI * 440.0 * (i as f64 / to as f64 - delay_s)).sin();
                sig += ideal * ideal;
                err += (v as f64 - ideal).powi(2);
            }
            let snr = 10.0 * (sig / err.max(1e-30)).log10();
            assert!(snr > 60.0, "{from}->{to}: snr {snr:.1} dB");
            if from == to {
                assert_eq!(out, input);
            }
        }
    }

    /// 通過域はエンジンの変換器と同じ 0.92 fn まで (40 kHz → 48 kHz なら 18.4 kHz)。
    #[test]
    fn passband_matches_the_engine() {
        let input = sine(40000, 18000.0, 40000);
        let mut out = Vec::new();
        Resampler::new(40000, 48000).process(&input, &mut out);
        let body = &out[4800..];
        let power = body.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / body.len() as f64;
        let gain_db = 10.0 * (power / 0.5).log10();
        assert!(gain_db.abs() < 0.1, "18 kHz: {gain_db:.2} dB");
    }

    #[test]
    fn chunking_does_not_change_the_result() {
        let input = sine(44100, 1000.0, 44100);
        let mut a = Vec::new();
        Resampler::new(44100, 16000).process(&input, &mut a);
        let mut b = Vec::new();
        let mut r = Resampler::new(44100, 16000);
        for chunk in input.chunks(337) {
            r.process(chunk, &mut b);
        }
        assert_eq!(a, b);
    }
}

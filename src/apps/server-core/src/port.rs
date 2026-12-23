//! ストリームポート: ネットワークなど「デバイス以外」の音声経路を server-core につなぐ口 (ネットワークの実装は持たない)。
//! 同時に接続できるクライアントは 1 つだけ。入力は任意の大きさの塊で `push` し、変換スレッドがブロック単位で取り出す。
//! 出力は接続時に渡したコールバックへ、連番と「どこまでの入力から作ったか」を付けて渡す。
use crate::error::{ServerCoreError, ServerCoreResult};
use std::{
    collections::VecDeque,
    sync::{Condvar, Mutex},
    time::Duration,
};

/// 出力 1 ブロック。
#[derive(Clone, Debug)]
pub struct OutBlock {
    /// 接続ごとに 0 から数える連番。
    pub seq: u32,
    /// このブロックを作るのに使った入力の終端 (接続後に受け取った入力サンプルの通し番号、入力レート)。
    /// クライアントは「その番号のサンプルを送った時刻」と受信時刻の差で往復遅延を測れる。
    pub input_end: u64,
    /// 接続後に滞留超過で捨てた入力サンプルの累計 (入力レート)。
    pub dropped: u64,
    /// 出力レートのモノラル PCM。
    pub samples: Vec<f32>,
}

/// 出力の受け取り側。false を返すと接続を切る (受け手がいなくなったとき)。
pub type OutSink = Box<dyn FnMut(OutBlock) -> bool + Send>;

/// 入力をためておく上限 (秒)。設定できる最大 (チャンク 2 秒 + 滞留 10 秒) より長くして、動作中の滞留の扱いには影響させない。
const MAX_QUEUE_SEC: usize = 15;

struct Session {
    id: u64,
    in_rate: u32,
    out_rate: u32,
    queue: VecDeque<f32>,
    /// 変換スレッドが待っているサンプル数 (0: 待っていない)。そろうまでは起こさない。
    want: usize,
    /// 受け取った入力サンプルの累計。
    received: u64,
    dropped: u64,
    seq: u32,
    sink: OutSink,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct PortStatus {
    pub session: u64,
    pub in_sample_rate: u32,
    pub out_sample_rate: u32,
    pub queued_ms: f64,
    pub dropped_ms: f64,
    pub blocks_sent: u32,
}

#[derive(Default)]
pub struct StreamPort {
    inner: Mutex<(Option<Session>, u64)>,
    arrived: Condvar,
}

pub(crate) enum Take {
    /// ブロックを取り出した (input_end, dropped 累計)。
    Ready(u64, u64),
    /// まだ足りない (接続なしを含む)。
    Wait,
}

pub fn valid_rate(rate: u32) -> bool {
    (8000..=192_000).contains(&rate) && rate % 100 == 0
}

impl StreamPort {
    pub fn new() -> StreamPort {
        StreamPort::default()
    }

    /// 接続する。既に接続があれば conflict。レートは 8000〜192000 Hz で 100 の倍数。
    pub fn attach(&self, in_rate: u32, out_rate: u32, sink: OutSink) -> ServerCoreResult<u64> {
        if !valid_rate(in_rate) || !valid_rate(out_rate) {
            return Err(ServerCoreError::invalid(
                "sample rates must be multiples of 100 within 8000..192000 Hz",
            ));
        }
        let mut g = self.inner.lock().unwrap();
        if g.0.is_some() {
            return Err(ServerCoreError::new(
                "conflict",
                "an audio stream client is already connected (only one is allowed)",
            ));
        }
        g.1 += 1;
        let id = g.1;
        g.0 = Some(Session {
            id,
            in_rate,
            out_rate,
            queue: VecDeque::new(),
            want: 0,
            received: 0,
            dropped: 0,
            seq: 0,
            sink,
        });
        self.arrived.notify_all();
        Ok(id)
    }

    pub fn detach(&self, id: u64) {
        let mut g = self.inner.lock().unwrap();
        if g.0.as_ref().is_some_and(|s| s.id == id) {
            g.0 = None;
        }
    }

    /// 入力を積む。接続が既に無ければ false。
    /// 取り出す側が止まっている間 (停止中、エンジンの構築中) も届き続けるので、[`MAX_QUEUE_SEC`] を超えた古い分は捨てる。
    pub fn push(&self, id: u64, samples: &[f32]) -> bool {
        let mut g = self.inner.lock().unwrap();
        match g.0.as_mut() {
            Some(s) if s.id == id => {
                s.queue.extend(samples.iter().copied());
                s.received += samples.len() as u64;
                let over = s
                    .queue
                    .len()
                    .saturating_sub(MAX_QUEUE_SEC * s.in_rate as usize);
                if over > 0 {
                    s.queue.drain(..over);
                    s.dropped += over as u64;
                }
                if s.want != 0 && s.queue.len() >= s.want {
                    s.want = 0;
                    self.arrived.notify_all();
                }
                true
            }
            _ => false,
        }
    }

    /// 接続が無い間、つながるまで待つ (最長 `timeout`)。
    pub(crate) fn wait_session(&self, timeout: Duration) {
        let g = self.inner.lock().unwrap();
        let _ = self
            .arrived
            .wait_timeout_while(g, timeout, |g| g.0.is_none())
            .unwrap();
    }

    pub fn status(&self) -> Option<PortStatus> {
        let g = self.inner.lock().unwrap();
        g.0.as_ref().map(|s| PortStatus {
            session: s.id,
            in_sample_rate: s.in_rate,
            out_sample_rate: s.out_rate,
            queued_ms: s.queue.len() as f64 * 1000.0 / s.in_rate as f64,
            dropped_ms: s.dropped as f64 * 1000.0 / s.in_rate as f64,
            blocks_sent: s.seq,
        })
    }

    /// (接続 id, 入力レート, 出力レート)
    pub(crate) fn session(&self) -> Option<(u64, u32, u32)> {
        self.inner
            .lock()
            .unwrap()
            .0
            .as_ref()
            .map(|s| (s.id, s.in_rate, s.out_rate))
    }

    /// 入力を捨てる (入力経路がポートでない間に届いた分など)。
    pub(crate) fn discard_input(&self) {
        if let Some(s) = self.inner.lock().unwrap().0.as_mut() {
            s.queue.clear();
        }
    }

    /// `n` サンプル取り出す。滞留が `n + max_backlog` を超えていたら、古い方を捨てて最新の `n` だけ残す。
    /// 足りなければ `timeout` まで待つ。
    pub(crate) fn take(
        &self,
        id: u64,
        n: usize,
        max_backlog: usize,
        out: &mut Vec<f32>,
        timeout: Duration,
    ) -> Take {
        let mut g = self.inner.lock().unwrap();
        let ready = |g: &(Option<Session>, u64)| {
            g.0.as_ref()
                .is_some_and(|s| s.id == id && s.queue.len() >= n)
        };
        if !ready(&g) {
            if let Some(s) = g.0.as_mut().filter(|s| s.id == id) {
                s.want = n;
            }
            g = self
                .arrived
                .wait_timeout_while(g, timeout, |g| !ready(g))
                .unwrap()
                .0;
            if let Some(s) = g.0.as_mut() {
                s.want = 0;
            }
            if !ready(&g) {
                return Take::Wait;
            }
        }
        let s = g.0.as_mut().unwrap();
        if s.queue.len() > n + max_backlog {
            let drop = s.queue.len() - n;
            s.queue.drain(..drop);
            s.dropped += drop as u64;
        }
        out.clear();
        out.extend(s.queue.drain(..n));
        Take::Ready(s.received - s.queue.len() as u64, s.dropped)
    }

    /// 出力を渡す。接続が変わっていれば捨てる。
    pub(crate) fn emit(&self, id: u64, samples: Vec<f32>, input_end: u64, dropped: u64) {
        let mut g = self.inner.lock().unwrap();
        let Some(s) = g.0.as_mut().filter(|s| s.id == id) else {
            return;
        };
        let block = OutBlock {
            seq: s.seq,
            input_end,
            dropped,
            samples,
        };
        s.seq = s.seq.wrapping_add(1);
        if !(s.sink)(block) {
            g.0 = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_is_bounded_while_nobody_takes_it() {
        let port = StreamPort::new();
        let id = port.attach(8000, 8000, Box::new(|_| true)).unwrap();
        // 1 秒ずつ 60 秒分。通し番号を値にして、残るのが新しい方であることを確かめる
        for sec in 0..60 {
            assert!(port.push(id, &vec![sec as f32; 8000]));
        }
        let st = port.status().unwrap();
        assert_eq!(st.queued_ms, MAX_QUEUE_SEC as f64 * 1000.0);
        assert_eq!(st.dropped_ms, (60 - MAX_QUEUE_SEC) as f64 * 1000.0);
        let mut out = Vec::new();
        let all = MAX_QUEUE_SEC * 8000;
        match port.take(id, all, 0, &mut out, Duration::ZERO) {
            Take::Ready(end, dropped) => {
                assert_eq!(end, 60 * 8000);
                assert_eq!(dropped, (60 - MAX_QUEUE_SEC) as u64 * 8000);
            }
            Take::Wait => panic!("not ready"),
        }
        assert_eq!((out[0], out[all - 1]), ((60 - MAX_QUEUE_SEC) as f32, 59.0));
    }

    #[test]
    fn take_waits_through_small_pushes_until_a_block_is_complete() {
        let port = std::sync::Arc::new(StreamPort::new());
        let id = port.attach(8000, 8000, Box::new(|_| true)).unwrap();
        let sender = port.clone();
        let t = std::thread::spawn(move || {
            for _ in 0..8 {
                std::thread::sleep(Duration::from_millis(3));
                sender.push(id, &[0.5; 80]);
            }
        });
        let mut out = Vec::new();
        let r = port.take(id, 640, 8000, &mut out, Duration::from_secs(10));
        assert!(matches!(r, Take::Ready(640, 0)));
        assert_eq!(out.len(), 640);
        t.join().unwrap();
    }
}

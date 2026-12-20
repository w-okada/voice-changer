//! 音声デバイスの ID と「物理的な機器」の対応 (Linux)。
//!
//! Linux では、同じ機器 (カード) に行き着く名前がいくつもある: ALSA の `hw:` / `plughw:` / `sysdefault:` / `front:` / `dmix:` …、
//! カード番号による別名 (`hw:CARD=2` = `hw:CARD=MS`)、PipeWire 経由 (`default` / `pipewire` = 既定のシンク、または
//! シンク / ソースの名前)。利用者に見せる一覧は、機器ごとに次の方式だけにする:
//!
//! | ID | 方式 | 中身 |
//! |---|---|---|
//! | `default` | 既定 (共有) | ALSA の `default` = PipeWire の既定のシンク / ソース |
//! | `shared:<ノード名>` | 共有 | PipeWire のシンク / ソースを名前で指定 (cpal の PulseAudio ホスト経由) |
//! | `direct:<カード>,<デバイス>` | 直接 | ALSA の `plughw:CARD=<カード>,DEV=<デバイス>` (占有・低遅延) |
//! | それ以外 | 上級者向け | ALSA の PCM 名そのまま (`--all-audio-devices` で一覧に出る。保存済みの古い ID もここ) |
//!
//! このモジュールは「ID → どのカードを、どの方式で使うか」を解決するだけで、デバイスは開かない。
//! カードの一覧は `/proc/asound`、PipeWire のノードと既定は `pw-dump` (読み取りだけ) から得る。
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// PipeWire / PulseAudio 経由。ほかのアプリと同時に使える。
    Shared,
    /// ALSA のデバイスを直接 (占有)。
    Direct,
}

/// ALSA のカード。
#[derive(Clone, Debug, PartialEq)]
pub struct Card {
    pub index: u32,
    /// `CARD=` に書く名前 (`MS`、`PCH`)。
    pub id: String,
    pub name: String,
}

/// ALSA の PCM デバイス (`/proc/asound/pcm` の 1 行)。
#[derive(Clone, Debug, PartialEq)]
pub struct Pcm {
    pub card: u32,
    pub device: u32,
    pub name: String,
    pub playback: bool,
    pub capture: bool,
}

/// PipeWire のシンク / ソース。
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub name: String,
    pub description: String,
    pub sink: bool,
    /// 対応する ALSA のカード番号 (ALSA の機器でなければ None)。
    pub card: Option<u32>,
}

/// 音声まわりのシステムの状態 (列挙した時点のもの)。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct System {
    pub cards: Vec<Card>,
    pub pcms: Vec<Pcm>,
    pub nodes: Vec<Node>,
    pub default_sink: Option<String>,
    pub default_source: Option<String>,
}

/// ID を解決した結果。
#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    pub mode: Mode,
    /// 行き着くカード (分からなければ None)。
    pub card: Option<u32>,
    /// 表示用の機器名。
    pub label: String,
}

pub fn parse_cards(text: &str) -> Vec<Card> {
    // " 2 [MS             ]: USB-Audio - USB Headset Pro"
    text.lines()
        .filter_map(|line| {
            let (index, rest) = line.trim_start().split_once(' ')?;
            let index: u32 = index.parse().ok()?;
            let rest = rest.trim_start().strip_prefix('[')?;
            let (id, rest) = rest.split_once(']')?;
            let name = rest.split_once(" - ").map(|x| x.1).unwrap_or("").trim();
            Some(Card {
                index,
                id: id.trim().to_string(),
                name: name.to_string(),
            })
        })
        .collect()
}

pub fn parse_pcms(text: &str) -> Vec<Pcm> {
    // "02-00: USB Audio : USB Audio : playback 1 : capture 1"
    text.lines()
        .filter_map(|line| {
            let (head, rest) = line.split_once(':')?;
            let (card, device) = head.trim().split_once('-')?;
            let mut fields = rest.split(" : ");
            Some(Pcm {
                card: card.parse().ok()?,
                device: device.parse().ok()?,
                name: fields.next().unwrap_or("").trim().to_string(),
                playback: rest.contains("playback"),
                capture: rest.contains("capture"),
            })
        })
        .collect()
}

/// `pw-dump` の JSON から、音声のシンク / ソースと既定を取り出す。
pub fn parse_pw_dump(json: &str) -> (Vec<Node>, Option<String>, Option<String>) {
    let mut nodes = Vec::new();
    let (mut sink, mut source) = (None, None);
    let Ok(serde_json::Value::Array(objects)) = serde_json::from_str::<serde_json::Value>(json)
    else {
        return (nodes, sink, source);
    };
    for o in &objects {
        let kind = o["type"].as_str().unwrap_or("");
        if kind.ends_with("Node") {
            let p = &o["info"]["props"];
            let class = p["media.class"].as_str().unwrap_or("");
            if class != "Audio/Sink" && class != "Audio/Source" {
                continue;
            }
            let Some(name) = p["node.name"].as_str() else {
                continue;
            };
            let card = [&p["api.alsa.pcm.card"], &p["alsa.card"]]
                .into_iter()
                .find_map(|v| {
                    v.as_u64()
                        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
                })
                .map(|c| c as u32);
            nodes.push(Node {
                name: name.to_string(),
                description: p["node.description"].as_str().unwrap_or(name).to_string(),
                sink: class == "Audio/Sink",
                card,
            });
        } else if kind.ends_with("Metadata") {
            for m in o["metadata"].as_array().into_iter().flatten() {
                let name = m["value"]["name"].as_str().map(str::to_string);
                match m["key"].as_str() {
                    Some("default.audio.sink") => sink = name,
                    Some("default.audio.source") => source = name,
                    _ => {}
                }
            }
        }
    }
    (nodes, sink, source)
}

/// いまのシステムの状態を読む (Linux)。`pw-dump` が無い / 答えないときは、PipeWire の分は空になる。
pub fn read_system() -> System {
    let read = |p: &str| std::fs::read_to_string(p).unwrap_or_default();
    let mut system = System {
        cards: parse_cards(&read("/proc/asound/cards")),
        pcms: parse_pcms(&read("/proc/asound/pcm")),
        ..Default::default()
    };
    if let Some(json) = run_with_timeout("pw-dump", Duration::from_secs(2)) {
        let (nodes, sink, source) = parse_pw_dump(&json);
        system.nodes = nodes;
        system.default_sink = sink;
        system.default_source = source;
    }
    system
}

/// 外部コマンドの標準出力 (読み取り専用の問い合わせ用)。時間内に終わらなければ止めて None。
fn run_with_timeout(command: &str, timeout: Duration) -> Option<String> {
    use std::io::Read;
    let mut child = std::process::Command::new(command)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let mut out = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut text = String::new();
        let _ = out.read_to_string(&mut text);
        text
    });
    let t0 = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if t0.elapsed() < timeout => std::thread::sleep(Duration::from_millis(10)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    reader.join().ok().filter(|t| !t.is_empty())
}

impl System {
    fn card_by_ref(&self, text: &str) -> Option<&Card> {
        // "MS" / "2"
        match text.parse::<u32>() {
            Ok(n) => self.cards.iter().find(|c| c.index == n),
            Err(_) => self.cards.iter().find(|c| c.id == text),
        }
    }

    fn node_target(&self, name: &str, sink: bool, fallback: &str) -> Target {
        let node = self
            .nodes
            .iter()
            .find(|n| n.name == name && n.sink == sink)
            // 既定のソースがシンク名を指していることがある (そのシンクのモニタ) ので、向きを問わずにも探す
            .or_else(|| self.nodes.iter().find(|n| n.name == name));
        Target {
            mode: Mode::Shared,
            card: node.and_then(|n| n.card),
            label: node
                .map(|n| n.description.clone())
                .unwrap_or_else(|| fallback.to_string()),
        }
    }

    /// デバイスの指定 (None = 既定) が、どのカードをどの方式で使うかを解決する。
    pub fn resolve(&self, id: Option<&str>, input: bool) -> Target {
        let id = id.unwrap_or("default");
        if id == "default" || id == "pipewire" || id == "pulse" {
            let name = if input {
                &self.default_source
            } else {
                &self.default_sink
            };
            return match name {
                Some(n) => self.node_target(n, !input, "system default"),
                None => Target {
                    mode: Mode::Shared,
                    card: None,
                    label: "system default".into(),
                },
            };
        }
        if let Some(name) = id.strip_prefix("shared:") {
            return self.node_target(name, !input, name);
        }
        // direct:<カード>,<デバイス> と、ALSA の PCM 名 (hw:CARD=MS,DEV=0 / plughw:2,0 / sysdefault:CARD=MS / dmix:… など)
        let rest = id.split_once(':').map(|x| x.1).unwrap_or("");
        let card_ref = rest
            .split(',')
            .find_map(|part| part.strip_prefix("CARD="))
            .or_else(|| {
                rest.split(',')
                    .next()
                    .filter(|s| !s.is_empty() && !s.contains('='))
            });
        let card = card_ref.and_then(|c| self.card_by_ref(c));
        Target {
            mode: Mode::Direct,
            card: card.map(|c| c.index),
            label: card
                .map(|c| c.name.clone())
                .unwrap_or_else(|| id.to_string()),
        }
    }

    /// 2 つの出力 (主の出力とモニタ) を同時に使えるか。
    /// - 同じ機器を 直接 + 直接、または 共有 + 直接 → Err (直接の側が開けない: 占有が重なる / PipeWire が機器を掴んでいる)
    /// - 同じ機器を 共有 + 共有 → Ok(Some(警告)) (開けるが、同じ音が二重に出る)
    /// - 別の機器、または機器が分からない → Ok(None)
    pub fn check_outputs(
        &self,
        main: Option<&str>,
        monitor: &str,
    ) -> Result<Option<String>, String> {
        let (a, b) = (
            self.resolve(main, false),
            self.resolve(Some(monitor), false),
        );
        let same_text = main.unwrap_or("default") == monitor;
        let same_card = a.card.is_some() && a.card == b.card;
        if !same_text && !same_card {
            return Ok(None);
        }
        let name = &b.label;
        match (a.mode, b.mode) {
            (Mode::Shared, Mode::Shared) => Ok(Some(format!(
                "the monitor and the main output both play on the same device ({name}); the voice is heard twice"
            ))),
            (Mode::Direct, Mode::Direct) => Err(format!(
                "the monitor output is the same device as the main output ({name}); a device can be opened directly only once"
            )),
            _ => Err(format!(
                "the monitor output uses the same device as the main output ({name}) in a different way (shared and direct); \
                 while the sound server holds the device it cannot be opened directly. Use the shared entry for both, or another device"
            )),
        }
    }

    /// 直接の指定が開けなかったときに勧める、同じ機器の「共有」の ID (無ければ `default`)。
    pub fn shared_alternative(&self, id: &str, input: bool) -> String {
        let card = self.resolve(Some(id), input).card;
        self.nodes
            .iter()
            .find(|n| n.sink != input && card.is_some() && n.card == card)
            .map(|n| format!("shared:{}", n.name))
            .unwrap_or_else(|| "default".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CARDS: &str = " 0 [PCH            ]: HDA-Intel - HDA Intel PCH\n                      HDA Intel PCH at 0x4806220000 irq 225\n 2 [MS             ]: USB-Audio - USB Headset Pro\n                      Example Corp USB Headset Pro at usb-0000:00:14.0-8, full speed\n";
    const PCMS: &str = "00-00: ALC897 Analog : ALC897 Analog : playback 1 : capture 1\n00-01: ALC897 Digital : ALC897 Digital : playback 1\n02-00: USB Audio : USB Audio : playback 1 : capture 1\n";
    const DUMP: &str = r#"[
      {"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Sink","node.name":"alsa_output.pci.iec958","node.description":"Built-in Audio Digital","api.alsa.pcm.card":"0"}}},
      {"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Source","node.name":"alsa_input.pci.analog","node.description":"Built-in Audio Analog","alsa.card":0}}},
      {"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Sink","node.name":"alsa_output.usb-Headset.analog-stereo","node.description":"USB Headset","api.alsa.pcm.card":2}}},
      {"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Stream/Output/Audio","node.name":"some app"}}},
      {"type":"PipeWire:Interface:Metadata","metadata":[{"key":"default.audio.sink","value":{"name":"alsa_output.usb-Headset.analog-stereo"}},{"key":"default.audio.source","value":{"name":"alsa_input.pci.analog"}}]}
    ]"#;

    fn system() -> System {
        let (nodes, default_sink, default_source) = parse_pw_dump(DUMP);
        System {
            cards: parse_cards(CARDS),
            pcms: parse_pcms(PCMS),
            nodes,
            default_sink,
            default_source,
        }
    }

    #[test]
    fn parses_cards_pcms_and_pipewire() {
        let s = system();
        assert_eq!(s.cards.len(), 2);
        assert_eq!(
            (
                s.cards[1].index,
                s.cards[1].id.as_str(),
                s.cards[1].name.as_str()
            ),
            (2, "MS", "USB Headset Pro")
        );
        assert_eq!(s.pcms.len(), 3);
        assert!(s.pcms[1].playback && !s.pcms[1].capture && s.pcms[1].device == 1);
        assert_eq!(s.nodes.len(), 3);
        assert_eq!(
            s.default_sink.as_deref(),
            Some("alsa_output.usb-Headset.analog-stereo")
        );
    }

    #[test]
    fn aliases_resolve_to_the_same_card() {
        let s = system();
        // ヘッドセット (カード 2 = MS) に行き着く名前
        for id in [
            "hw:CARD=MS,DEV=0",
            "hw:CARD=2,DEV=0",
            "plughw:CARD=MS,DEV=0",
            "plughw:2,0",
            "sysdefault:CARD=MS",
            "front:CARD=MS,DEV=0",
            "dmix:CARD=MS,DEV=0",
            "direct:MS,0",
        ] {
            let t = s.resolve(Some(id), false);
            assert_eq!((t.mode, t.card), (Mode::Direct, Some(2)), "{id}");
        }
        // 共有: 既定のシンク (= ヘッドセット) と、名前で指定したシンク
        for id in [
            None,
            Some("default"),
            Some("pipewire"),
            Some("shared:alsa_output.usb-Headset.analog-stereo"),
        ] {
            let t = s.resolve(id, false);
            assert_eq!(
                (t.mode, t.card, t.label.as_str()),
                (Mode::Shared, Some(2), "USB Headset"),
                "{id:?}"
            );
        }
        // 入力の既定は別の機器
        assert_eq!(s.resolve(None, true).card, Some(0));
        // 分からないものは「機器不明」
        assert_eq!(s.resolve(Some("null"), false).card, None);
        assert_eq!(s.resolve(Some("shared:unknown"), false).card, None);
    }

    #[test]
    fn double_use_of_one_device_is_detected() {
        let s = system();
        // 主の出力が共有 (既定 = ヘッドセット)、モニタが ヘッドセット を直接 → 不可
        let e = s
            .check_outputs(Some("pipewire"), "hw:CARD=MS,DEV=0")
            .unwrap_err();
        assert!(
            e.contains("USB Headset") && e.contains("shared and direct"),
            "{e}"
        );
        assert!(s.check_outputs(None, "direct:MS,0").is_err());
        assert!(s.check_outputs(Some("direct:MS,0"), "default").is_err());
        // 直接 + 直接 (別名でも同じ機器)
        let e = s
            .check_outputs(Some("hw:CARD=2,DEV=0"), "plughw:CARD=MS,DEV=0")
            .unwrap_err();
        assert!(e.contains("only once"), "{e}");
        // 共有 + 共有: 開けるが二重に聞こえるので警告
        let w = s
            .check_outputs(None, "shared:alsa_output.usb-Headset.analog-stereo")
            .unwrap();
        assert!(w.unwrap().contains("twice"));
        // 別の機器なら何でも可
        assert_eq!(s.check_outputs(None, "direct:PCH,0"), Ok(None));
        assert_eq!(
            s.check_outputs(Some("direct:MS,0"), "shared:alsa_output.pci.iec958"),
            Ok(None)
        );
        // 機器は分からないが文字列が同じ (null + null)
        assert!(s.check_outputs(Some("null"), "null").is_err());
        // 直接が開けないときに勧める共有の ID
        assert_eq!(
            s.shared_alternative("hw:CARD=2,DEV=0", false),
            "shared:alsa_output.usb-Headset.analog-stereo"
        );
        assert_eq!(s.shared_alternative("hw:CARD=MS,DEV=0", true), "default"); // ヘッドセット のマイクは共有に出ていない
    }
}

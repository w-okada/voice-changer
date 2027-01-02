//! macOS の .app として動くとき、このプロセスを UI アプリ (Dock に出ない accessory) として登録する。
//!
//! .app の本体はこのサーバで、画面は別のプロセス (vcclient-app) が出す。何もしないと macOS からは「画面の無いアプリ」に見え、
//! 変換を始めて電源アサーションを持った時点 (スリープの抑止。音声デバイスを開くだけでも coreaudiod が代わりに作る) で
//! プロセスの役割が Background に落ち、スレッドの QoS の指定に関係なく全スレッドが遅くなる (issue #1711)。
use objc2::MainThreadMarker;
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSApplicationWillTerminateNotification,
};
use objc2_foundation::NSNotificationCenter;
use std::time::Duration;

/// `serve` を別のスレッドで動かし、メインスレッドは AppKit のイベントループを回す。`serve` が返した値でプロセスを終える。
/// システムから終了を求められたとき (ログアウトなど) は `quit` を呼び、`serve` が終わるのを少し待つ。
pub fn run(serve: impl FnOnce() -> i32 + Send + 'static, quit: impl Fn() + 'static) -> ! {
    let main_thread = MainThreadMarker::new().expect("macos_app::run must be on the main thread");
    let app = NSApplication::sharedApplication(main_thread);
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
    let on_quit = block2::RcBlock::new(move |_| {
        quit();
        // このあと AppKit がプロセスを終える。ふつうは、その前に serve の側が終わらせる
        std::thread::sleep(Duration::from_secs(3));
    });
    // SAFETY: 通知は AppKit がメインスレッドで送り、queue なしなのでブロックも同じスレッドで呼ばれる。
    let _observer = unsafe {
        NSNotificationCenter::defaultCenter().addObserverForName_object_queue_usingBlock(
            Some(NSApplicationWillTerminateNotification),
            None,
            None,
            &on_quit,
        )
    };
    std::thread::Builder::new()
        .name("server".into())
        .spawn(move || {
            // panic でもプロセスを残さない (メインスレッドはイベントループから戻らない)
            let code = std::panic::catch_unwind(std::panic::AssertUnwindSafe(serve)).unwrap_or(101);
            std::process::exit(code)
        })
        .expect("server thread");
    app.run();
    std::process::exit(0)
}

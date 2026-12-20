// ヘッダに出す外部リンク (文字のリンク。別タブで開く)。URL が空のものは表示しない。
// label があるものは、その訳語を表示する (無ければ name をそのまま)。
export const links: { name: string; url: string; label?: "support" }[] = [
  { name: "GitHub", url: "https://github.com/w-okada/voice-changer" },
  { name: "Buy Me a Coffee", label: "support", url: "https://www.buymeacoffee.com/wokad" },
];

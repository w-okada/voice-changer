import type { ReactNode } from "react";

const shapes = {
  play: <path d="M8 5.2v13.6L18.8 12z" fill="currentColor" strokeWidth="1.5" />,
  stop: <rect x="6.5" y="6.5" width="11" height="11" rx="1.5" fill="currentColor" />,
  upload: <path d="M12 16V4.5m0 0L7.5 9M12 4.5 16.5 9M5 19.5h14" />,
  download: <path d="M12 4.5V16m0 0 4.5-4.5M12 16l-4.5-4.5M5 19.5h14" />,
  more: <path d="M5.5 12h.01M12 12h.01M18.5 12h.01" strokeWidth="2.6" />,
  close: <path d="m6 6 12 12M18 6 6 18" />,
  check: <path d="m5 12.5 4.5 4.5L19 7.5" />,
  // ミキサーのフェーダー 3 本
  faders: <path d="M6 4v9m0 4v3M12 4v3m0 4v9M18 4v10m0 4v2M3.5 13h5M9.5 7h5M15.5 14h5" />,
  sun: (
    <path d="M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8M12 3v1.5m0 15V21M3 12h1.5m15 0H21M5.6 5.6l1.1 1.1m10.6 10.6 1.1 1.1m0-12.8-1.1 1.1M6.7 17.3l-1.1 1.1" />
  ),
  moon: <path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5" />,
  reload: (
    <path d="M20 5v4.5h-4.5M4 19v-4.5h4.5M5.2 9A7.5 7.5 0 0 1 18.6 7L20 9.5M18.8 15A7.5 7.5 0 0 1 5.4 17L4 14.5" />
  ),
  grip: <path d="M9 6h.01M15 6h.01M9 12h.01M15 12h.01M9 18h.01M15 18h.01" strokeWidth="2.4" />,
  alert: <path d="M12 4 2.8 19.5h18.4zM12 10v4.5m0 2.6v.01" />,
  file: <path d="M13.5 3.5H6.5v17h11v-13zm0 0v4h4" />,
  image: <path d="M4 5h16v14H4zm0 11 4.5-4.5L13 16l2.5-2.5L20 18M15.5 9h.01" />,
  github: (
    <path
      d="M12 2.8a9.4 9.4 0 0 0-3 18.3c.5.1.6-.2.6-.4v-1.8c-2.6.6-3.2-1.1-3.2-1.1-.4-1.1-1-1.4-1-1.4-.9-.6 0-.6 0-.6 1 .1 1.5 1 1.5 1 .9 1.5 2.3 1.1 2.8.8.1-.6.3-1.1.6-1.3-2.1-.2-4.3-1-4.3-4.6 0-1 .4-1.9 1-2.5-.1-.3-.4-1.3.1-2.6 0 0 .8-.3 2.6 1a9 9 0 0 1 4.7 0c1.8-1.3 2.6-1 2.6-1 .5 1.3.2 2.3.1 2.6.6.6 1 1.5 1 2.5 0 3.6-2.2 4.4-4.3 4.6.3.3.6.9.6 1.8v2.6c0 .2.2.5.6.4A9.4 9.4 0 0 0 12 2.8"
      fill="currentColor"
      stroke="none"
    />
  ),
  cup: <path d="M5 9h12v6a4 4 0 0 1-4 4H9a4 4 0 0 1-4-4zm12 1.5h1.5a2.5 2.5 0 0 1 0 5H17M8.5 3.5v2m5-2v2" />,
} satisfies Record<string, ReactNode>;

export type IconName = keyof typeof shapes;

export function Icon(props: { name: IconName; size?: number }) {
  return (
    <svg
      className="icon"
      width={props.size ?? 18}
      height={props.size ?? 18}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {shapes[props.name]}
    </svg>
  );
}

/** 5 本の波形バー: アプリのアイコンの図柄。アイコンの無いモデルの「声紋」にも使う。 */
export function Bars(props: { heights?: number[] }) {
  return (
    <svg className="bars" viewBox="0 0 100 100" aria-hidden="true">
      {(props.heights ?? [38, 71, 98, 61, 34]).map((h, i) => (
        <rect key={i} x={4 + i * 20} y={50 - h / 2} width="12" height={h} rx="3" fill="currentColor" />
      ))}
    </svg>
  );
}

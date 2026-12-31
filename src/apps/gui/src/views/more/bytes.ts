const UNITS = [
  { size: 1 << 30, digits: 2, unit: "GB" },
  { size: 1 << 20, digits: 1, unit: "MB" },
  { size: 1 << 10, digits: 0, unit: "KB" },
  { size: 1, digits: 0, unit: "B" },
];

export function bytes(n: number): string {
  const u = UNITS.find((x) => n >= x.size) ?? UNITS[3]!;
  return `${(n / u.size).toFixed(u.digits)} ${u.unit}`;
}

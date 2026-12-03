const RE = /^(1[0-2]|[1-9])([AB])$/;

/** Same key, one step down, one step up, relative major/minor. Mirrors the backend. */
export function compatible(camelot: string | null | undefined): string[] {
  if (!camelot) return [];
  const m = RE.exec(camelot.trim().toUpperCase());
  if (!m) return [];
  const n = Number(m[1]);
  const letter = m[2];
  const down = n === 1 ? 12 : n - 1;
  const up = n === 12 ? 1 : n + 1;
  const other = letter === "A" ? "B" : "A";
  return [`${n}${letter}`, `${down}${letter}`, `${up}${letter}`, `${n}${other}`];
}

const HUES: Record<number, string> = {
  1: "#6cc5c9", 2: "#59b89a", 3: "#7bc46a", 4: "#b7c94c", 5: "#e3c24a", 6: "#eea13c",
  7: "#ee7a3c", 8: "#e85a5a", 9: "#d9568f", 10: "#ad5fc8", 11: "#7a6ad8", 12: "#5b8ddb",
};

/** A colour per Camelot number, darker for minor (A). Grey when unknown. */
export function camelotColor(camelot: string | null | undefined): string {
  if (!camelot) return "#555555";
  const m = RE.exec(camelot.trim().toUpperCase());
  if (!m) return "#555555";
  const hue = HUES[Number(m[1])];
  return m[2] === "A" ? shade(hue, 0.78) : hue;
}

function shade(hex: string, factor: number): string {
  const n = parseInt(hex.slice(1), 16);
  const r = Math.round(((n >> 16) & 255) * factor);
  const g = Math.round(((n >> 8) & 255) * factor);
  const b = Math.round((n & 255) * factor);
  return `#${((r << 16) | (g << 8) | b).toString(16).padStart(6, "0")}`;
}

export function camelotInk(camelot: string | null | undefined): string {
  return camelot && RE.test(camelot.trim().toUpperCase()) ? "#111111" : "#dddddd";
}

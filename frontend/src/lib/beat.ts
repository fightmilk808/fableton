import type { LiveState } from "../types";

/** Beat within the bar (0..3) extrapolated from the last Live position. */
export function beatInBar(live: LiveState, receivedAt: number, now: number): number | null {
  if (!live.is_playing || live.tempo <= 0) return null;
  const elapsedBeats = ((now - receivedAt) / 1000) * (live.tempo / 60);
  return Math.floor(live.song_time + elapsedBeats) % 4;
}

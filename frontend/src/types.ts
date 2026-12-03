export type DeckState = {
  volume: number;
  muted: boolean;
  soloed: boolean;
  stems_muted: boolean[];
  meter: number;
  playing_scenes: number[];
  fired_scenes: number[];
};

export type LiveState = {
  connected: boolean;
  template_ok: boolean;
  reason: string | null;
  tempo: number;
  is_playing: boolean;
  song_time: number;
  quantize: number;
  recording: boolean;
  // Sent by the audio engine only; a server that sends none of these is a Live backend.
  backend?: "engine" | "live";
  tempo_target?: number;
  crossfader?: number;
  device?: string | null;
  last_recording?: string | null;
  decks: DeckState[];
};

export type Track = {
  id: number;
  path: string;
  title: string;
  artist: string | null;
  duration_s: number | null;
  bpm: number | null;
  key_name: string | null;
  camelot: string | null;
  first_downbeat_s: number | null;
  phrase_s: number[];
  stems_state: "none" | "queued" | "running" | "ready" | "failed";
  analysis_state: "none" | "queued" | "running" | "ready" | "failed";
  source: "folder" | "link" | "live";
  source_ref: string | null;
  error: string | null;
  missing: boolean;
  has_peaks: boolean;
  updated_at: string;
};

export type Job = {
  id: number;
  kind: "analyze" | "separate" | "download";
  track_id: number | null;
  state: "queued" | "running" | "done" | "failed";
  progress: number;
  error: string | null;
};

export type Slot = {
  deck: number;
  scene: number;
  track_id: number;
  phrase_index: number;
  pitch: number;
  state: "ok" | "failed";
  title: string;
  camelot: string | null;
};

export type WsMessage =
  | { type: "live"; state: LiveState }
  | ({ type: "job" } & Job)
  | { type: "library"; changed: number[] }
  | { type: "slots" }
  | { type: "meters"; meters: number[]; song_time: number; is_playing: boolean; tempo: number };

export const STEMS = ["Vocals", "Drums", "Bass", "Other"] as const;
export const DECKS = 8;
export const SCENES = 8;

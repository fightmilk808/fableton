import { create } from "zustand";
import { DECKS, type Job, type LiveState, type Slot, type Track, type WsMessage } from "./types";

export function emptyLiveState(): LiveState {
  return {
    connected: false,
    template_ok: false,
    reason: "Connecting…",
    tempo: 0,
    is_playing: false,
    song_time: 0,
    quantize: 4,
    recording: false,
    decks: Array.from({ length: DECKS }, () => ({
      volume: 0.85,
      muted: false,
      soloed: false,
      stems_muted: [false, false, false, false],
      meter: 0,
      playing_scenes: [],
      fired_scenes: [],
    })),
  };
}

export function connectionLabel(live: LiveState): string {
  if (live.backend === "engine") return live.connected ? (live.device ?? "Connected") : (live.reason ?? "Audio engine is not running");
  if (!live.connected) return live.reason ?? "Live is not running";
  if (!live.template_ok) return live.reason ?? "Template not found";
  return "Connected";
}

// What the engine says went wrong while it is connected: a command it dropped, a recording it could not write.
// It goes beside the label, which then names the device. Not connected, the reason is the label itself; Live has none of these.
export function engineReason(live: LiveState): string | null {
  return live.backend === "engine" && live.connected ? live.reason : null;
}

type State = {
  live: LiveState;
  liveReceivedAt: number;
  // How many state messages have come. A meters frame is not one: it carries the meters and the song position only.
  liveMessages: number;
  tracks: Track[];
  slots: Slot[];
  jobs: Record<number, Job>;
  libraryStale: boolean;
  slotsStale: boolean;
  pickedTrackId: number | null;
  focusedDeck: number;
  selectedScene: number;
  wsOpen: boolean;
  notice: string | null;
  setLive: (live: LiveState) => void;
  setTracks: (tracks: Track[]) => void;
  setSlots: (slots: Slot[]) => void;
  setJobs: (jobs: Job[]) => void;
  pickTrack: (id: number | null) => void;
  focusDeck: (deck: number) => void;
  selectScene: (scene: number) => void;
  setWsOpen: (open: boolean) => void;
  reset: () => void;
};

const initial = () => ({
  live: emptyLiveState(),
  liveReceivedAt: 0,
  liveMessages: 0,
  tracks: [] as Track[],
  slots: [] as Slot[],
  jobs: {} as Record<number, Job>,
  libraryStale: false,
  slotsStale: false,
  pickedTrackId: null as number | null,
  focusedDeck: 0,
  selectedScene: 0,
  wsOpen: false,
  notice: null as string | null,
});

export const useStore = create<State>((set) => ({
  ...initial(),
  setLive: (live) => set((prev) => ({ live, liveReceivedAt: Date.now(), liveMessages: prev.liveMessages + 1 })),
  setTracks: (tracks) => set({ tracks, libraryStale: false }),
  setSlots: (slots) => set({ slots, slotsStale: false }),
  setJobs: (jobs) => set({ jobs: Object.fromEntries(jobs.map((j) => [j.id, j])) }),
  pickTrack: (id) => set({ pickedTrackId: id }),
  focusDeck: (deck) => set({ focusedDeck: deck }),
  selectScene: (scene) => set({ selectedScene: scene }),
  setWsOpen: (open) => set({ wsOpen: open }),
  reset: () => set(initial()),
}));

export function applyMessage(msg: WsMessage): void {
  const s = useStore.getState();
  switch (msg.type) {
    case "live":
      s.setLive(msg.state);
      return;
    case "job": {
      const { type: _type, ...job } = msg;
      void _type;
      useStore.setState((prev) => ({ jobs: { ...prev.jobs, [job.id]: job } }));
      return;
    }
    case "library":
      useStore.setState({ libraryStale: true });
      return;
    case "slots":
      useStore.setState({ slotsStale: true });
      return;
    case "meters":
      useStore.setState((prev) => ({
        liveReceivedAt: Date.now(),
        live: {
          ...prev.live,
          song_time: msg.song_time,
          is_playing: msg.is_playing,
          tempo: msg.tempo || prev.live.tempo,
          decks: prev.live.decks.map((d, i) => ({ ...d, meter: msg.meters[i] ?? d.meter })),
        },
      }));
      return;
  }
}

export function runningJobCount(jobs: Record<number, Job>): number {
  return Object.values(jobs).filter((j) => j.state === "running" || j.state === "queued").length;
}

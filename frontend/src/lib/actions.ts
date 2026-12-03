import { api, ApiError } from "../api";
import { useStore } from "../store";
import type { Slot } from "../types";

let noticeTimer: number | undefined;

export function notify(message: string): void {
  useStore.setState({ notice: message });
  window.clearTimeout(noticeTimer);
  noticeTimer = window.setTimeout(() => useStore.setState({ notice: null }), 4000);
}

async function guarded<T>(fn: () => Promise<T>): Promise<T | undefined> {
  try {
    return await fn();
  } catch (e) {
    notify(e instanceof ApiError ? e.reason : String(e));
    return undefined;
  }
}

export function slotAt(slots: Slot[], deck: number, scene: number): Slot | undefined {
  return slots.find((s) => s.deck === deck && s.scene === scene);
}

export async function reloadSlots(): Promise<void> {
  await guarded(async () => {
    const slots = await api.get<Slot[]>("/api/slots");
    if (Array.isArray(slots)) useStore.getState().setSlots(slots);
  });
}

export async function loadPicked(deck: number, scene: number, phraseIndex = 0): Promise<void> {
  const trackId = useStore.getState().pickedTrackId;
  if (trackId === null) return;
  const res = await guarded(() => api.post<{ pending_stems: boolean }>(`/api/decks/${deck}/scenes/${scene}/load`, { track_id: trackId, phrase_index: phraseIndex }));
  if (res) {
    useStore.getState().pickTrack(null);
    useStore.getState().focusDeck(deck);
    useStore.getState().selectScene(scene);
    if (res.pending_stems) notify("Loaded the full mix for now. Stems are separating.");
    await reloadSlots();
  }
}

export async function tapCell(deck: number, scene: number): Promise<void> {
  const s = useStore.getState();
  const slot = slotAt(s.slots, deck, scene);
  if (!slot) {
    if (s.pickedTrackId !== null) await loadPicked(deck, scene);
    else {
      s.focusDeck(deck);
      s.selectScene(scene);
    }
    return;
  }
  // An occupied cell always launches or stops. Replacing its clips is an explicit act
  // from the Detail panel, so a stray tap mid-set never deletes a playing deck.
  s.focusDeck(deck);
  s.selectScene(scene);
  const playing = s.live.decks[deck]?.playing_scenes.includes(scene);
  await guarded(() => api.post(`/api/cells/${deck}/${scene}/${playing ? "stop" : "fire"}`));
}

export async function toggleDeck(deck: number): Promise<void> {
  const s = useStore.getState();
  const scene = s.live.decks[deck]?.playing_scenes[0] ?? s.selectedScene;
  const slot = slotAt(s.slots, deck, scene);
  if (!slot) return;
  const playing = s.live.decks[deck]?.playing_scenes.includes(scene);
  await guarded(() => api.post(`/api/cells/${deck}/${scene}/${playing ? "stop" : "fire"}`));
}

export async function fireScene(scene: number): Promise<void> {
  useStore.getState().selectScene(scene);
  await guarded(() => api.post(`/api/scenes/${scene}/fire`));
}

export async function toggleStem(deck: number, stem: number): Promise<void> {
  const on = !useStore.getState().live.decks[deck]?.stems_muted[stem];
  await guarded(() => api.put(`/api/decks/${deck}/stems/${stem}/mute`, { on }));
}

export async function setDeckVolume(deck: number, value: number): Promise<void> {
  await guarded(() => api.put(`/api/decks/${deck}/volume`, { value: Math.min(1, Math.max(0, value)) }));
}

export async function toggleDeckMute(deck: number): Promise<void> {
  const on = !useStore.getState().live.decks[deck]?.muted;
  await guarded(() => api.put(`/api/decks/${deck}/mute`, { on }));
}

export async function toggleDeckSolo(deck: number): Promise<void> {
  const on = !useStore.getState().live.decks[deck]?.soloed;
  await guarded(() => api.put(`/api/decks/${deck}/solo`, { on }));
}

export async function nudgePitch(deck: number, delta: number): Promise<void> {
  const s = useStore.getState();
  const scene = s.live.decks[deck]?.playing_scenes[0] ?? s.selectedScene;
  const slot = slotAt(s.slots, deck, scene);
  if (!slot) return;
  const semitones = Math.max(-12, Math.min(12, slot.pitch + delta));
  if (semitones === slot.pitch) return;
  const ok = await guarded(() => api.put(`/api/decks/${deck}/pitch`, { semitones, scene }));
  if (ok !== undefined) await reloadSlots();
}

export async function nudgeLoop(deck: number, dir: -1 | 1): Promise<void> {
  const s = useStore.getState();
  const scene = s.live.decks[deck]?.playing_scenes[0] ?? s.selectedScene;
  const slot = slotAt(s.slots, deck, scene);
  if (!slot) return;
  const phrase = Math.max(0, slot.phrase_index + dir);
  if (phrase === slot.phrase_index) return;
  const ok = await guarded(() => api.post(`/api/decks/${deck}/scenes/${scene}/load`, { track_id: slot.track_id, phrase_index: phrase }));
  if (ok !== undefined) await reloadSlots();
}

export async function toggleTransport(): Promise<void> {
  const playing = useStore.getState().live.is_playing;
  await guarded(() => api.post(`/api/transport/${playing ? "stop" : "start"}`));
}

export async function stopAll(): Promise<void> {
  await guarded(() => api.post("/api/transport/stop_all"));
}

export async function setTempo(bpm: number): Promise<void> {
  await guarded(() => api.put("/api/tempo", { bpm }));
}

export async function nudgeTempo(dir: -1 | 1): Promise<void> {
  const { tempo, tempo_target } = useStore.getState().live;
  const bpm = tempo_target ?? tempo;
  if (bpm > 0) await setTempo(Math.round((bpm + dir) * 100) / 100);
}

export async function setCrossfader(value: number): Promise<void> {
  await guarded(() => api.put("/api/crossfader", { value }));
}

export async function setQuantize(value: number): Promise<void> {
  await guarded(() => api.put("/api/quantize", { value }));
}

export async function toggleRecord(): Promise<void> {
  const rec = useStore.getState().live.recording;
  await guarded(() => api.post(`/api/record/${rec ? "stop" : "start"}`));
}

import { beforeEach, describe, expect, it } from "vitest";
import { applyMessage, connectionLabel, emptyLiveState, engineReason, useStore } from "./store";

describe("store", () => {
  beforeEach(() => useStore.getState().reset());

  it("applyMessage live replaces state", () => {
    const live = { ...emptyLiveState(), connected: true, template_ok: true, reason: null, tempo: 126 };
    applyMessage({ type: "live", state: live });
    expect(useStore.getState().live.tempo).toBe(126);
    expect(useStore.getState().live.connected).toBe(true);
  });

  it("applyMessage job updates one job only", () => {
    applyMessage({ type: "job", id: 1, kind: "analyze", track_id: 5, state: "running", progress: 0, error: null });
    applyMessage({ type: "job", id: 2, kind: "separate", track_id: 5, state: "queued", progress: 0, error: null });
    applyMessage({ type: "job", id: 1, kind: "analyze", track_id: 5, state: "done", progress: 1, error: null });
    const jobs = useStore.getState().jobs;
    expect(jobs[1].state).toBe("done");
    expect(jobs[2].state).toBe("queued");
  });

  it("library message marks tracks stale", () => {
    expect(useStore.getState().libraryStale).toBe(false);
    applyMessage({ type: "library", changed: [3] });
    expect(useStore.getState().libraryStale).toBe(true);
  });

  it("slots message marks slots stale", () => {
    applyMessage({ type: "slots" });
    expect(useStore.getState().slotsStale).toBe(true);
  });

  it("connection reason surfaces in connectionLabel", () => {
    expect(connectionLabel({ ...emptyLiveState(), connected: false, reason: "Live is not running" })).toBe("Live is not running");
    expect(connectionLabel({ ...emptyLiveState(), connected: true, template_ok: false, reason: "Template not found: open the Fableton set" })).toBe(
      "Template not found: open the Fableton set",
    );
    expect(connectionLabel({ ...emptyLiveState(), connected: true, template_ok: true, reason: null })).toBe("Connected");
  });

  it("the audio engine names its own state and the output device", () => {
    expect(connectionLabel({ ...emptyLiveState(), backend: "engine", connected: false, reason: null })).toBe("Audio engine is not running");
    expect(connectionLabel({ ...emptyLiveState(), backend: "engine", connected: true, template_ok: true, reason: null, device: "MacBook Pro Speakers" })).toBe("MacBook Pro Speakers");
    expect(connectionLabel({ ...emptyLiveState(), backend: "engine", connected: true, template_ok: true, reason: null, device: null })).toBe("Connected");
  });

  it("the audio engine's reason while it is connected is its own, beside the label", () => {
    const engine = { ...emptyLiveState(), backend: "engine" as const, connected: true, template_ok: true, device: "Speakers" };
    expect(engineReason({ ...engine, reason: "Could not record to take.flac: disk full" })).toBe("Could not record to take.flac: disk full");
    expect(connectionLabel({ ...engine, reason: "Could not record to take.flac: disk full" })).toBe("Speakers");
    expect(engineReason({ ...engine, reason: null })).toBeNull();
    expect(engineReason({ ...engine, connected: false, reason: "Opening Speakers" })).toBeNull(); // not connected: the reason is the label itself
    expect(connectionLabel({ ...engine, connected: false, reason: "Opening Speakers" })).toBe("Opening Speakers");
    expect(engineReason({ ...emptyLiveState(), backend: "live", connected: true, template_ok: true, reason: "anything" })).toBeNull();
    expect(engineReason({ ...emptyLiveState(), connected: true, template_ok: false, reason: "Template not found" })).toBeNull();
  });

  it("counts the state messages, and not the meters frames between them", () => {
    const live = { ...emptyLiveState(), connected: true, template_ok: true, reason: null };
    expect(useStore.getState().liveMessages).toBe(0);
    applyMessage({ type: "live", state: live });
    applyMessage({ type: "meters", meters: [0, 0, 0, 0, 0, 0, 0, 0], song_time: 1, is_playing: true, tempo: 128 });
    expect(useStore.getState().liveMessages).toBe(1);
    applyMessage({ type: "live", state: live }); // the same state again is still a message
    expect(useStore.getState().liveMessages).toBe(2);
  });

  it("picking a track and focusing a deck are stored", () => {
    useStore.getState().pickTrack(7);
    useStore.getState().focusDeck(3);
    expect(useStore.getState().pickedTrackId).toBe(7);
    expect(useStore.getState().focusedDeck).toBe(3);
    useStore.getState().pickTrack(null);
    expect(useStore.getState().pickedTrackId).toBeNull();
  });
});

describe("meters frames", () => {
  beforeEach(() => useStore.getState().reset());
  it("update deck meters and song position without replacing state", () => {
    applyMessage({ type: "live", state: { ...emptyLiveState(), connected: true, template_ok: true, reason: null, tempo: 128 } });
    applyMessage({ type: "meters", meters: [0.5, 0, 0, 0, 0, 0, 0, 0.9], song_time: 12.5, is_playing: true, tempo: 128 });
    const live = useStore.getState().live;
    expect(live.decks[0].meter).toBe(0.5);
    expect(live.decks[7].meter).toBe(0.9);
    expect(live.song_time).toBe(12.5);
    expect(live.is_playing).toBe(true);
    expect(live.connected).toBe(true);
  });
});

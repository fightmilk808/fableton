import { render, screen } from "@testing-library/react";
import { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ConnectionBar } from "./ConnectionBar";
import { applyMessage, emptyLiveState, useStore } from "../store";
import type { LiveState } from "../types";

describe("ConnectionBar", () => {
  beforeEach(() => useStore.getState().reset());

  it("shows the reason when Live is down", () => {
    applyMessage({ type: "live", state: { ...emptyLiveState(), connected: false, reason: "Live is not running" } });
    render(<ConnectionBar />);
    expect(screen.getByText("Live is not running")).toBeInTheDocument();
  });

  it("shows running job count", () => {
    applyMessage({ type: "live", state: { ...emptyLiveState(), connected: true, template_ok: true, reason: null } });
    applyMessage({ type: "job", id: 1, kind: "separate", track_id: 1, state: "running", progress: 0.2, error: null });
    applyMessage({ type: "job", id: 2, kind: "analyze", track_id: 2, state: "queued", progress: 0, error: null });
    render(<ConnectionBar />);
    expect(screen.getByText("Connected")).toBeInTheDocument();
    expect(screen.getByText(/2 jobs/)).toBeInTheDocument();
  });

  describe("saved recording", () => {
    beforeEach(() => vi.useFakeTimers());
    afterEach(() => vi.useRealTimers());

    const engine = (recording: boolean, last_recording: string | null) => ({
      ...emptyLiveState(), backend: "engine" as const, connected: true, template_ok: true, reason: null, device: "Speakers", recording, last_recording,
    });

    it("names the saved file for 10 seconds after a recording stops", () => {
      render(<ConnectionBar />);
      act(() => applyMessage({ type: "live", state: engine(true, null) }));
      expect(screen.queryByText(/Saved /)).not.toBeInTheDocument();
      act(() => applyMessage({ type: "live", state: engine(false, "/x/data/recordings/fableton-20261012-003000.flac") }));
      expect(screen.getByText("Saved fableton-20261012-003000.flac")).toBeInTheDocument();
      act(() => void vi.advanceTimersByTime(9_000));
      expect(screen.getByText("Saved fableton-20261012-003000.flac")).toBeInTheDocument();
      act(() => void vi.advanceTimersByTime(1_500));
      expect(screen.queryByText(/Saved /)).not.toBeInTheDocument();
    });

    it("names the new file after a second recording, and nothing when the second one fails", () => {
      render(<ConnectionBar />);
      act(() => applyMessage({ type: "live", state: engine(true, null) }));
      act(() => applyMessage({ type: "live", state: engine(false, "/r/one.flac") }));
      expect(screen.getByText("Saved one.flac")).toBeInTheDocument();
      act(() => applyMessage({ type: "live", state: engine(true, "/r/one.flac") }));
      expect(screen.queryByText(/Saved /)).not.toBeInTheDocument();
      act(() => applyMessage({ type: "live", state: engine(false, "/r/one.flac") }));
      expect(screen.queryByText(/Saved /)).not.toBeInTheDocument();
      act(() => applyMessage({ type: "live", state: engine(true, "/r/one.flac") }));
      act(() => applyMessage({ type: "live", state: engine(false, "/r/two.flac") }));
      expect(screen.getByText("Saved two.flac")).toBeInTheDocument();
    });

    it("says nothing for a recording that fails when the page loaded mid-recording", () => {
      applyMessage({ type: "live", state: engine(true, "/r/old.flac") });
      render(<ConnectionBar />);
      act(() => applyMessage({ type: "live", state: engine(false, "/r/old.flac") }));
      expect(screen.queryByText(/Saved /)).not.toBeInTheDocument();
    });

    it("says nothing when recording was not stopped", () => {
      render(<ConnectionBar />);
      act(() => applyMessage({ type: "live", state: engine(false, "/x/old.flac") }));
      expect(screen.queryByText(/Saved /)).not.toBeInTheDocument();
    });
  });

  describe("the engine's reason while it is connected", () => {
    beforeEach(() => {
      vi.useFakeTimers();
      useStore.getState().setWsOpen(true);
    });
    afterEach(() => vi.useRealTimers());

    const WHY = "Could not record to take.flac: No space left on device";
    const engine = (reason: string | null, patch: Partial<LiveState> = {}): LiveState => ({
      ...emptyLiveState(), backend: "engine", connected: true, template_ok: true, device: "Speakers", reason, ...patch,
    });
    // What the bar says, piece by piece (the dot has no text).
    const said = (bar: HTMLElement) => Array.from(bar.querySelectorAll("span"), (el) => el.textContent ?? "").filter((text) => text !== "");

    it("shows the reason beside the device name, in amber", () => {
      applyMessage({ type: "live", state: engine(WHY) });
      const { container } = render(<ConnectionBar />);
      expect(said(container)).toEqual(["Speakers", WHY]);
      expect(screen.getByText("Speakers")).toHaveClass("text-[#ddd]");
      expect(screen.getByText(WHY)).toHaveClass("text-[#e2a12b]");
    });

    it("shows the reason beside Connected when the engine names no device", () => {
      applyMessage({ type: "live", state: engine(WHY, { device: null }) });
      const { container } = render(<ConnectionBar />);
      expect(said(container)).toEqual(["Connected", WHY]);
      expect(screen.getByText(WHY)).toHaveClass("text-[#e2a12b]");
    });

    it("keeps a reason that came in a single message for 10 seconds, then drops it", () => {
      const { container } = render(<ConnectionBar />);
      act(() => applyMessage({ type: "live", state: engine(WHY) }));
      act(() => applyMessage({ type: "live", state: engine(null) })); // the engine took its next command, which clears the reason
      expect(said(container)).toEqual(["Speakers", WHY]);
      act(() => applyMessage({ type: "meters", meters: [0, 0, 0, 0, 0, 0, 0, 0], song_time: 1, is_playing: false, tempo: 128 }));
      act(() => void vi.advanceTimersByTime(9_000));
      expect(said(container)).toEqual(["Speakers", WHY]);
      act(() => void vi.advanceTimersByTime(1_500));
      expect(said(container)).toEqual(["Speakers"]);
    });

    it("counts the 10 seconds from when the reason was last in the state", () => {
      const { container } = render(<ConnectionBar />);
      act(() => applyMessage({ type: "live", state: engine(WHY) }));
      act(() => void vi.advanceTimersByTime(30_000)); // nothing else was sent, so the engine goes on giving it
      expect(said(container)).toEqual(["Speakers", WHY]);
      act(() => applyMessage({ type: "live", state: engine(null) }));
      act(() => void vi.advanceTimersByTime(9_000));
      expect(said(container)).toEqual(["Speakers", WHY]);
      act(() => applyMessage({ type: "live", state: engine(WHY) })); // seen again: the count starts over when it next goes
      act(() => applyMessage({ type: "live", state: engine(null) }));
      act(() => void vi.advanceTimersByTime(9_000));
      expect(said(container)).toEqual(["Speakers", WHY]);
      act(() => void vi.advanceTimersByTime(1_500));
      expect(said(container)).toEqual(["Speakers"]);
    });

    it("replaces a kept reason with a newer one at once", () => {
      const { container } = render(<ConnectionBar />);
      act(() => applyMessage({ type: "live", state: engine(WHY) }));
      act(() => applyMessage({ type: "live", state: engine(null) }));
      act(() => applyMessage({ type: "live", state: engine("Already recording to take.flac") }));
      expect(said(container)).toEqual(["Speakers", "Already recording to take.flac"]);
    });

    it("shows the device alone when the engine gives no reason", () => {
      applyMessage({ type: "live", state: engine(null) });
      const { container } = render(<ConnectionBar />);
      expect(said(container)).toEqual(["Speakers"]);
      expect(screen.getByText("Speakers")).toHaveClass("text-[#ddd]");
    });

    it("shows only why the engine is not connected, once, and no reason kept from before", () => {
      const down = "Can't open audio device 'Scarlett': No such card";
      const { container } = render(<ConnectionBar />);
      act(() => applyMessage({ type: "live", state: engine(WHY) }));
      act(() => applyMessage({ type: "live", state: engine(down, { connected: false, device: "Scarlett" }) }));
      expect(said(container)).toEqual([down]);
      expect(screen.getByText(down)).toHaveClass("text-[#e2a12b]");
      act(() => applyMessage({ type: "live", state: engine(null, { connected: false, device: null }) }));
      expect(said(container)).toEqual(["Audio engine is not running"]);
      act(() => applyMessage({ type: "live", state: engine(null) })); // back: what it said before it went is not brought back
      expect(said(container)).toEqual(["Speakers"]);
    });

    it("leaves Live's three labels as they were", () => {
      const live = (patch: Partial<LiveState>): LiveState => ({ ...emptyLiveState(), backend: "live", ...patch });
      const { container } = render(<ConnectionBar />);
      act(() => applyMessage({ type: "live", state: live({ connected: false, reason: "Live is not running" }) }));
      expect(said(container)).toEqual(["Live is not running"]);
      expect(screen.getByText("Live is not running")).toHaveClass("text-[#e2a12b]");
      act(() => applyMessage({ type: "live", state: live({ connected: true, template_ok: false, reason: "Template not found: open the Fableton set (33 tracks missing)" }) }));
      expect(said(container)).toEqual(["Template not found: open the Fableton set (33 tracks missing)"]);
      expect(screen.getByText(/Template not found/)).toHaveClass("text-[#e2a12b]");
      act(() => applyMessage({ type: "live", state: live({ connected: true, template_ok: true, reason: null }) }));
      expect(said(container)).toEqual(["Connected"]);
      expect(screen.getByText("Connected")).toHaveClass("text-[#ddd]");
      // Live gives no reason while it is connected and the template is there. If a state ever carried one, the label would still stand alone.
      act(() => applyMessage({ type: "live", state: live({ connected: true, template_ok: true, reason: "Something Live said" }) }));
      expect(said(container)).toEqual(["Connected"]);
      act(() => applyMessage({ type: "live", state: { ...emptyLiveState(), connected: true, template_ok: true, reason: "From a server that names no backend" } }));
      expect(said(container)).toEqual(["Connected"]);
    });
  });
});

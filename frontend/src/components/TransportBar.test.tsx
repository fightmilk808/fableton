import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { TransportBar } from "./TransportBar";
import { applyMessage, emptyLiveState, useStore } from "../store";
import type { LiveState } from "../types";

function seed(patch: Partial<LiveState>) {
  useStore.setState((prev) => ({ live: { ...prev.live, connected: true, template_ok: true, reason: null, ...patch } }));
}

describe("TransportBar", () => {
  beforeEach(() => {
    useStore.getState().reset();
    globalThis.fetch = vi.fn(async () => new Response(JSON.stringify({}), { status: 200, headers: { "Content-Type": "application/json" } })) as typeof fetch;
  });
  afterEach(() => vi.restoreAllMocks());

  it("shows the pending tempo in amber while the switch has not landed", () => {
    seed({ tempo: 128, tempo_target: 126 });
    render(<TransportBar />);
    const box = screen.getByLabelText("Tempo");
    expect((box as HTMLInputElement).value).toBe("126.0");
    expect(box).toHaveClass("text-[#e2a12b]");
  });

  it("shows the tempo without amber once the target is reached", () => {
    seed({ tempo: 126, tempo_target: 126 });
    render(<TransportBar />);
    const box = screen.getByLabelText("Tempo") as HTMLInputElement;
    expect(box.value).toBe("126.0");
    expect(box).not.toHaveClass("text-[#e2a12b]");
  });

  it("shows the tempo without amber on Live, which sends no target", () => {
    seed({ tempo: 128 });
    render(<TransportBar />);
    const box = screen.getByLabelText("Tempo") as HTMLInputElement;
    expect(box.value).toBe("128.0");
    expect(box).not.toHaveClass("text-[#e2a12b]");
  });

  it("follows the crossfader the server reports", () => {
    seed({ crossfader: 0.2 });
    render(<TransportBar />);
    expect(screen.getByRole("slider", { name: "Crossfader" })).toHaveValue("0.2");
  });

  it("starts the crossfader in the middle when the server reports none", () => {
    seed({});
    render(<TransportBar />);
    expect(screen.getByRole("slider", { name: "Crossfader" })).toHaveValue("0.5");
  });

  it("drops the amber while a tempo is being typed", () => {
    seed({ tempo: 128, tempo_target: 126 });
    render(<TransportBar />);
    const box = screen.getByLabelText("Tempo") as HTMLInputElement;
    fireEvent.change(box, { target: { value: "130" } });
    expect(box.value).toBe("130");
    expect(box).not.toHaveClass("text-[#e2a12b]");
  });

  it("shows the dragged value, not the stale server value, until the server catches up", () => {
    seed({ crossfader: 0.2 });
    render(<TransportBar />);
    const slider = screen.getByRole("slider", { name: "Crossfader" });
    fireEvent.pointerDown(slider);
    fireEvent.change(slider, { target: { value: "0.7" } });
    expect(slider).toHaveValue("0.7");
    act(() => seed({ crossfader: 0.5 }));
    expect(slider).toHaveValue("0.7");
    fireEvent.pointerUp(slider);
    expect(slider).toHaveValue("0.7");
    act(() => seed({ crossfader: 0.7 }));
    expect(slider).toHaveValue("0.7");
    act(() => seed({ crossfader: 0.9 }));
    expect(slider).toHaveValue("0.9");
  });

  it("keeps a keyboard change on screen between the key press and the next state message", () => {
    seed({ crossfader: 0.2 });
    render(<TransportBar />);
    const slider = screen.getByRole("slider", { name: "Crossfader" });
    fireEvent.keyDown(slider, { key: "ArrowRight" });
    fireEvent.change(slider, { target: { value: "0.21" } });
    fireEvent.keyUp(slider, { key: "ArrowRight" });
    expect(slider).toHaveValue("0.21");
    act(() => seed({ crossfader: 0.21 }));
    expect(slider).toHaveValue("0.21");
    act(() => seed({ crossfader: 0.4 }));
    expect(slider).toHaveValue("0.4");
  });

  // A state message as the websocket delivers it: the engine's state, with the crossfader where the server has it.
  const engineSays = (crossfader: number, patch: Partial<LiveState> = {}) =>
    applyMessage({ type: "live", state: { ...emptyLiveState(), backend: "engine", connected: true, template_ok: true, reason: null, tempo: 128, crossfader, ...patch } });
  const metersFrame = () => applyMessage({ type: "meters", meters: [0, 0, 0, 0, 0, 0, 0, 0], song_time: 1, is_playing: false, tempo: 128 });

  it("lets go of a move the server refused when the next state message comes", async () => {
    globalThis.fetch = vi.fn(async () => new Response(JSON.stringify({ reason: "The audio engine stopped; restarting it" }), { status: 409, headers: { "Content-Type": "application/json" } })) as typeof fetch;
    engineSays(0.2);
    render(<TransportBar />);
    const slider = screen.getByRole("slider", { name: "Crossfader" });
    fireEvent.pointerDown(slider);
    fireEvent.change(slider, { target: { value: "0.7" } });
    fireEvent.pointerUp(slider);
    await act(async () => {}); // the refusal comes back
    expect(useStore.getState().notice).toBe("The audio engine stopped; restarting it");
    expect(slider).toHaveValue("0.7"); // nothing has been heard about the crossfader since the hand came off
    act(() => metersFrame()); // a meters frame says nothing about it either
    expect(slider).toHaveValue("0.7");
    act(() => engineSays(0.2)); // the engine is back, its crossfader where it always was
    expect(slider).toHaveValue("0.2");
  });

  it("follows another client back to the earlier value once its own move has been matched", () => {
    engineSays(0.2);
    render(<TransportBar />);
    const slider = screen.getByRole("slider", { name: "Crossfader" });
    fireEvent.pointerDown(slider);
    fireEvent.change(slider, { target: { value: "0.7" } });
    fireEvent.pointerUp(slider);
    act(() => engineSays(0.7)); // the server has the move
    expect(slider).toHaveValue("0.7");
    act(() => engineSays(0.2)); // someone else puts it back where it was
    expect(slider).toHaveValue("0.2");
  });

  it("keeps a move on screen through every message until the hand comes off, then lets go at the next state message", () => {
    engineSays(0.2);
    render(<TransportBar />);
    const slider = screen.getByRole("slider", { name: "Crossfader" });
    fireEvent.pointerDown(slider);
    fireEvent.change(slider, { target: { value: "0.7" } });
    act(() => engineSays(0.2, { tempo: 126 })); // something else changed while the hand is still on it
    expect(slider).toHaveValue("0.7");
    fireEvent.pointerUp(slider);
    fireEvent.blur(slider); // a second end to the same move is not a new one
    expect(slider).toHaveValue("0.7");
    act(() => metersFrame());
    expect(slider).toHaveValue("0.7");
    act(() => engineSays(0.65)); // a state message since the hand came off: the server's value is shown again
    expect(slider).toHaveValue("0.65");
    act(() => engineSays(0.7));
    expect(slider).toHaveValue("0.7");
  });
});

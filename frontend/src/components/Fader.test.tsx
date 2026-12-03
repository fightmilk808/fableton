import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { Fader } from "./Fader";

function rect(el: HTMLElement, top: number, height: number) {
  el.getBoundingClientRect = () => ({ top, height, left: 0, width: 28, bottom: top + height, right: 28, x: 0, y: top, toJSON: () => ({}) });
  el.setPointerCapture = () => {};
  el.releasePointerCapture = () => {};
}

describe("Fader", () => {
  it("two simultaneous pointer ids on two faders update independently", () => {
    const a = vi.fn();
    const b = vi.fn();
    render(
      <>
        <Fader label="A" value={0.5} onChange={a} height={100} />
        <Fader label="B" value={0.5} onChange={b} height={100} />
      </>,
    );
    const fa = screen.getByLabelText("A");
    const fb = screen.getByLabelText("B");
    rect(fa, 0, 100);
    rect(fb, 0, 100);
    fireEvent.pointerDown(fa, { pointerId: 1, clientY: 90 });
    fireEvent.pointerDown(fb, { pointerId: 2, clientY: 10 });
    fireEvent.pointerMove(fa, { pointerId: 1, clientY: 50 });
    fireEvent.pointerMove(fb, { pointerId: 2, clientY: 0 });
    fireEvent.pointerMove(fa, { pointerId: 2, clientY: 0 }); // other finger wandering over A is ignored
    expect(a.mock.calls.map((c) => c[0])).toEqual([0.1, 0.5]);
    expect(b.mock.calls.map((c) => c[0])).toEqual([0.9, 1]);
  });
});

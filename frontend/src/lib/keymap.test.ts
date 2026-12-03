import { describe, expect, it } from "vitest";
import { isTypingTarget, keyToAction } from "./keymap";

describe("keyToAction", () => {
  it("1..8 toggle decks", () => {
    expect(keyToAction("1", false)).toEqual({ kind: "deck", deck: 0 });
    expect(keyToAction("8", false)).toEqual({ kind: "deck", deck: 7 });
  });
  it("QWERTYUI row maps to vocals", () => {
    expect(keyToAction("q", false)).toEqual({ kind: "stem", deck: 0, stem: 0 });
    expect(keyToAction("I", false)).toEqual({ kind: "stem", deck: 7, stem: 0 });
  });
  it("A row drums, Z row bass", () => {
    expect(keyToAction("s", false)).toEqual({ kind: "stem", deck: 1, stem: 1 });
    expect(keyToAction(",", false)).toEqual({ kind: "stem", deck: 7, stem: 2 });
  });
  it("space is transport, arrows are loop and tempo", () => {
    expect(keyToAction(" ", false)).toEqual({ kind: "transport" });
    expect(keyToAction("ArrowLeft", false)).toEqual({ kind: "loop", dir: -1 });
    expect(keyToAction("ArrowRight", false)).toEqual({ kind: "loop", dir: 1 });
    expect(keyToAction("ArrowUp", false)).toEqual({ kind: "tempo", dir: 1 });
    expect(keyToAction("ArrowDown", false)).toEqual({ kind: "tempo", dir: -1 });
  });
  it("shift plus 3 focuses deck 3", () => {
    expect(keyToAction("3", true)).toEqual({ kind: "focus", deck: 2 });
  });
  it("unmapped key returns null", () => {
    expect(keyToAction("p", false)).toBeNull();
    expect(keyToAction("Escape", false)).toBeNull();
  });
  it("typing targets are ignored", () => {
    const input = document.createElement("input");
    const div = document.createElement("div");
    expect(isTypingTarget(input)).toBe(true);
    expect(isTypingTarget(div)).toBe(false);
    div.contentEditable = "true";
    expect(isTypingTarget(div)).toBe(true);
  });
});

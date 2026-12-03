import { describe, expect, it } from "vitest";
import { phraseIndexAt } from "./phrases";

describe("phraseIndexAt", () => {
  it("picks the band containing t", () => {
    expect(phraseIndexAt([2, 17, 32], 20)).toBe(1);
    expect(phraseIndexAt([2, 17, 32], 40)).toBe(2);
  });
  it("before the first phrase returns 0", () => {
    expect(phraseIndexAt([2, 17], 0.5)).toBe(0);
    expect(phraseIndexAt([], 10)).toBe(0);
  });
});

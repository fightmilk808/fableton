import { describe, expect, it } from "vitest";
import { QUANTIZE } from "./quantize";

describe("QUANTIZE", () => {
  it("uses Live's straight values, not triplets", () => {
    const byLabel = Object.fromEntries(QUANTIZE.map((q) => [q.label, q.value]));
    expect(byLabel).toEqual({ Off: 0, "8 bar": 1, "4 bar": 2, "2 bar": 3, "1 bar": 4, "1/2": 5, "1/4": 7 });
  });
});

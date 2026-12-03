import { describe, expect, it } from "vitest";
import { camelotColor, compatible } from "./camelot";

describe("compatible", () => {
  it("8A returns 8A 7A 9A 8B", () => {
    expect(compatible("8A")).toEqual(["8A", "7A", "9A", "8B"]);
  });
  it("wraps 12A to 1A and 1B to 12B", () => {
    expect(compatible("12A")).toEqual(["12A", "11A", "1A", "12B"]);
    expect(compatible("1B")).toEqual(["1B", "12B", "2B", "1A"]);
  });
  it("null or junk returns empty", () => {
    expect(compatible(null)).toEqual([]);
    expect(compatible("x9")).toEqual([]);
  });
  it("camelotColor gives a colour per number and grey for none", () => {
    expect(new Set(Array.from({ length: 12 }, (_, i) => camelotColor(`${i + 1}A`))).size).toBe(12);
    expect(camelotColor(null)).toBe(camelotColor("junk"));
  });
});

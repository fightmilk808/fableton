import { describe, expect, it } from "vitest";
import { layoutMode } from "./layoutMode";

describe("layoutMode", () => {
  it("1023 is performance", () => {
    expect(layoutMode(1023)).toBe("performance");
    expect(layoutMode(820)).toBe("performance");
  });
  it("1024 is desktop", () => {
    expect(layoutMode(1024)).toBe("desktop");
    expect(layoutMode(1920)).toBe("desktop");
  });
});

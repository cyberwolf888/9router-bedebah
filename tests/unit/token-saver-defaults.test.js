import { describe, it, expect } from "vitest";
import { mergeWithDefaults } from "../../src/lib/db/repos/settingsRepo.js";

describe("token saver defaults", () => {
  it.each([
    "rtkEnabled",
    "headroomEnabled",
    "headroomKompress",
    "cavemanEnabled",
    "ponytailEnabled",
    "customPromptEnabled",
    "reaAllowEnabled",
    "pxpipeEnabled",
  ])("%s is off by default", (key) => {
    expect(mergeWithDefaults({})[key]).toBe(false);
  });

  it("headroomCodeAware is not on by default", () => {
    expect(mergeWithDefaults({}).headroomCodeAware).not.toBe(true);
  });

  it("keeps explicitly saved choices", () => {
    expect(mergeWithDefaults({ rtkEnabled: true, headroomKompress: true })).toMatchObject({
      rtkEnabled: true,
      headroomKompress: true,
    });
  });
});

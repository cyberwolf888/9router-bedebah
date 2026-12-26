import { afterEach, expect, it, vi } from "vitest";
import { discoverConnectionModels } from "@/lib/modelCatalog/discovery";

afterEach(() => vi.unstubAllGlobals());

it("tags Gemini image models, including unlisted Nano Banana IDs", async () => {
  const ids = ["gemini-nano-banana-3", "gemini-nano-banana-99", "gemini-99-image", "gemini-99-flash"];
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({
    models: ids.map((id) => ({
      name: `models/${id}`, displayName: id, supportedGenerationMethods: ["generateContent"],
    })),
  })));

  const { models } = await discoverConnectionModels({ provider: "gemini", apiKey: "test-key" });

  expect(models.map((m) => [m.id, m.kind])).toEqual([
    ["gemini-nano-banana-3", "image"],
    ["gemini-nano-banana-99", "image"],
    ["gemini-99-image", "image"],
    ["gemini-99-flash", undefined],
  ]);
});

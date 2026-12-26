// OpenAI → Gemini / Cursor / CommandCode request translation.
import { describe, it, expect } from "vitest";
import "./registerAll.js";
import { translateRequest } from "../../open-sse/translator/index.js";
import { FORMATS } from "../../open-sse/translator/formats.js";

const O2G = (body) => translateRequest(FORMATS.OPENAI, FORMATS.GEMINI, "m", body, true, null, "gemini");
const O2C = (body) => translateRequest(FORMATS.OPENAI, FORMATS.CURSOR, "m", body, true, null, "cursor");
const O2CC = (body) => translateRequest(FORMATS.OPENAI, FORMATS.COMMANDCODE, "m", body, true, null, "commandcode");

describe("OpenAI → Gemini", () => {
  it.each([FORMATS.GEMINI, FORMATS.GEMINI_CLI, FORMATS.ANTIGRAVITY, FORMATS.VERTEX])("keeps every system and developer message in order for %s", (target) => {
    const out = translateRequest(FORMATS.OPENAI, target, "gemini-3.8-flash", {
      messages: [
        { role: "system", content: "RULE_ONE" },
        { role: "developer", content: [{ type: "text", text: "RULE_TWO" }] },
        { role: "user", content: "hi" },
        { role: "system", content: "RULE_THREE" },
      ],
    }, true, { projectId: "p" }, target);
    const { systemInstruction, contents } = out.request || out;
    expect(systemInstruction.parts.map((p) => p.text)).toEqual(["RULE_ONE", "RULE_TWO", "RULE_THREE"]);
    expect(contents).toEqual([{ role: "user", parts: [{ text: "hi" }] }]);
  });

  it("sends a lone developer message as user content, like a lone system message", () => {
    const out = O2G({ messages: [{ role: "developer", content: "RULE" }] });
    expect(out.contents).toEqual([{ role: "user", parts: [{ text: "RULE" }] }]);
  });
});

describe("OpenAI → Gemini output controls", () => {
  const messages = [{ role: "user", content: "hi" }];
  const tools = [{ type: "function", function: { name: "f", parameters: { type: "object", properties: { a: { type: "string" } } } } }];
  const schema = { type: "object", properties: { a: { type: "string" } } };
  const response_format = { type: "json_schema", json_schema: { name: "r", schema } };
  const convert = (body, model = "gemini-3.8-flash") => translateRequest(FORMATS.OPENAI, FORMATS.GEMINI, model, { messages, ...body }, true, null, "gemini");

  it("maps stop and response_format", () => {
    expect(convert({ stop: "END", response_format }).generationConfig).toMatchObject({
      stopSequences: ["END"], responseMimeType: "application/json", responseJsonSchema: schema,
    });
  });

  it("omits JSON mode with tools on Gemini 2.x, which rejects the pair", () => {
    expect(convert({ tools, response_format }, "gemini-2.5-flash").generationConfig.responseMimeType).toBeUndefined();
    expect(convert({ tools, response_format }).generationConfig.responseMimeType).toBe("application/json");
  });

  it.each([
    ["none", { mode: "NONE" }],
    ["required", { mode: "ANY" }],
    [{ type: "function", function: { name: "f" } }, { mode: "ANY", allowedFunctionNames: ["f"] }],
  ])("maps tool_choice %j", (tool_choice, expected) => {
    expect(convert({ tools, tool_choice }).toolConfig.functionCallingConfig).toEqual(expected);
  });

  it("leaves tool config unset for auto or without tools", () => {
    expect(convert({ tools, tool_choice: "auto" }).toolConfig).toBeUndefined();
    expect(convert({ tool_choice: "required" }).toolConfig).toBeUndefined();
  });
});

describe("OpenAI → Cursor", () => {
  // openai-to-cursor.js:12-24 — image content fully dropped (text only)
  // KNOWN BUG
  it.fails("image content is preserved", () => {
    const out = O2C({
      messages: [{ role: "user", content: [
        { type: "text", text: "look" },
        { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } },
      ] }],
    });
    expect(JSON.stringify(out), "image dropped").toContain("AAAA");
  });

  // openai-to-cursor.js:179 — max_tokens hardcoded to 32000
  // KNOWN BUG
  it.fails("respects client max_tokens", () => {
    const out = O2C({ max_tokens: 200, messages: [{ role: "user", content: "hi" }] });
    expect(out.max_tokens).toBe(200);
  });
});

describe("OpenAI → CommandCode", () => {
  it("malformed tool arguments are not silently emptied", () => {
    const out = O2CC({
      messages: [
        { role: "user", content: "go" },
        { role: "assistant", content: "", tool_calls: [
          { id: "c1", type: "function", function: { name: "f", arguments: "{bad" } },
        ] },
        { role: "tool", tool_call_id: "c1", content: "r" },
      ],
    });
    const asst = out.params.messages.find((m) => m.role === "assistant");
    const call = asst.content.find((b) => b.type === "tool-call");
    expect(Object.keys(call.input).length, "arguments preserved").toBeGreaterThan(0);
  });

  it("image content is preserved as native CommandCode image blocks", () => {
    const out = O2CC({
      messages: [{ role: "user", content: [
        { type: "text", text: "look" },
        { type: "image_url", image_url: { url: "data:image/png;base64,BBBB" } },
      ] }],
    });
    expect(JSON.stringify(out)).toContain("BBBB");
    expect(JSON.stringify(out)).not.toContain("[image omitted]");
    expect(out.params.messages[0].content).toEqual([
      { type: "text", text: "look" },
      { type: "image", image: "data:image/png;base64,BBBB", mimeType: "image/png", mediaType: "image/png" },
    ]);
  });
});

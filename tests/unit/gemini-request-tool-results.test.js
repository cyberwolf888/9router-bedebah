import { describe, expect, it } from "vitest";
import { geminiToOpenAIRequest } from "../../open-sse/translator/request/gemini-to-openai.js";

const response = (name, result, id) => ({ functionResponse: { name, response: { result }, ...(id ? { id } : {}) } });
const convert = (parts, role = "user") => geminiToOpenAIRequest("test-model", {
  contents: [{ role, parts }],
}, false).messages;

describe("Gemini request tool results (#2393)", () => {
  it("keeps one tool result with the existing fallback call id", () => {
    expect(convert([response("read", "file contents")])).toEqual([
      { role: "tool", tool_call_id: "call_read", content: '"file contents"' },
    ]);
  });

  it("keeps every parallel tool result in source order with explicit ids", () => {
    expect(convert([response("read", "first", "c1"), response("search", "second", "c2")])).toEqual([
      { role: "tool", tool_call_id: "c1", content: '"first"' },
      { role: "tool", tool_call_id: "c2", content: '"second"' },
    ]);
  });

  it.each(["user", "model"])("keeps co-located text with its original %s role", (role) => {
    expect(convert([{ text: "before" }, response("read", "done"), { text: "after" }], role)).toEqual([
      { role: "tool", tool_call_id: "call_read", content: '"done"' },
      { role: role === "model" ? "assistant" : "user", content: [
        { type: "text", text: "before" }, { type: "text", text: "after" },
      ] },
    ]);
  });

  it("keeps calls and text around a tool result", () => {
    expect(convert([
      { functionCall: { id: "c2", name: "next", args: { path: "a.txt" } } },
      response("previous", "done", "c1"),
      { text: "continuing" },
      { functionCall: { name: "last", args: {} } },
    ], "model")).toEqual([
      { role: "tool", tool_call_id: "c1", content: '"done"' },
      { role: "assistant", content: "continuing", tool_calls: [
        { id: "c2", type: "function", function: { name: "next", arguments: '{"path":"a.txt"}' } },
        { id: "call_last", type: "function", function: { name: "last", arguments: "{}" } },
      ] },
    ]);
  });

  it("flattens converted results without reordering following content turns", () => {
    const out = geminiToOpenAIRequest("test-model", { contents: [
      { role: "user", parts: [response("one", "1"), response("two", "2")] },
      { role: "user", parts: [{ text: "follow up" }] },
    ] }, true);
    expect(out.messages).toEqual([
      { role: "tool", tool_call_id: "call_one", content: '"1"' },
      { role: "tool", tool_call_id: "call_two", content: '"2"' },
      { role: "user", content: "follow up" },
    ]);
    expect(out.stream).toBe(true);
  });

  it("keeps ordinary text-only content", () => {
    expect(convert([{ text: "hello" }])).toEqual([{ role: "user", content: "hello" }]);
  });

  it("does not add messages for empty contents", () => {
    expect(convert([])).toEqual([]);
  });
});

describe("Gemini request fields", () => {
  const request = (body, model = "gemini/gemini-3.8-flash") => geminiToOpenAIRequest(model, { contents: [{ parts: [{ text: "hi" }] }], ...body }, false);
  const tools = [{ functionDeclarations: [
    { name: "a", parameters: { type: "OBJECT", properties: { x: { anyOf: [{ type: "STRING" }] } } } },
    { name: "b", parametersJsonSchema: { type: "object", properties: { y: { type: "integer" } } } },
  ] }];

  it("treats a missing role as user", () => {
    expect(request({}).messages).toEqual([{ role: "user", content: "hi" }]);
  });

  it("pairs repeated id-less calls with their responses across turns", () => {
    const call = (n) => ({ functionCall: { name: "read", args: { n } } });
    const { messages } = request({ contents: [
      { role: "model", parts: [call(1), call(2)] },
      { role: "user", parts: [response("read", "r1"), response("read", "r2")] },
      { role: "model", parts: [call(3)] },
      { role: "user", parts: [response("read", "r3")] },
    ] });
    const callIds = messages.flatMap((m) => m.tool_calls || []).map((tc) => tc.id);
    expect(new Set(callIds).size).toBe(3);
    expect(messages.filter((m) => m.role === "tool").map((m) => m.tool_call_id)).toEqual(callIds);
  });

  it("does not replay thought summaries as assistant text", () => {
    const { messages } = request({ contents: [{ role: "model", parts: [{ text: "hmm", thought: true }, { text: "answer" }] }] });
    expect(messages).toEqual([{ role: "assistant", content: "answer" }]);
  });

  it("maps generation config", () => {
    expect(request({ generationConfig: {
      topK: 5, stopSequences: ["END"], thinkingConfig: { thinkingBudget: 100 },
      responseMimeType: "application/json", responseSchema: { type: "OBJECT", properties: { x: { type: "STRING" } } },
    } })).toMatchObject({
      top_k: 5, stop: ["END"], thinkingConfig: { thinkingBudget: 100 },
      response_format: { type: "json_schema", json_schema: { schema: { type: "object", properties: { x: { type: "string" } } } } },
    });
    expect(request({ generationConfig: { responseMimeType: "application/json" } }).response_format).toEqual({ type: "json_object" });
  });

  it("omits fields other upstreams reject or cannot map", () => {
    const out = request({ generationConfig: { topK: 5, thinkingConfig: { includeThoughts: true } }, tools: [{ googleSearch: {} }] }, "openai/gpt-5");
    for (const key of ["top_k", "thinkingConfig", "tools", "tool_choice"]) expect(out).not.toHaveProperty(key);
  });

  it("maps both tool schema fields", () => {
    expect(request({ tools }).tools.map((t) => t.function.parameters)).toEqual([
      { type: "object", properties: { x: { anyOf: [{ type: "string" }] } } },
      { type: "object", properties: { y: { type: "integer" } } },
    ]);
  });

  it.each([
    ["NONE", undefined, "none", 2],
    ["AUTO", undefined, "auto", 2],
    ["ANY", undefined, "required", 2],
    ["ANY", ["b"], { type: "function", function: { name: "b" } }, 1],
  ])("maps tool mode %s %j", (mode, allowedFunctionNames, expected, count) => {
    const out = request({ tools, toolConfig: { functionCallingConfig: { mode, allowedFunctionNames } } });
    expect(out.tool_choice).toEqual(expected);
    expect(out.tools).toHaveLength(count);
  });
});

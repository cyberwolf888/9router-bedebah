import { afterEach, describe, expect, it, vi } from "vitest";
import gemini from "../../open-sse/providers/registry/gemini.js";
import { getPricingForModel } from "../../open-sse/providers/pricing.js";
import { handleSystemoneCore } from "../../open-sse/handlers/systemoneCore.js";

const REPLY = {
  answers: { q: { type: "noul", noul: 0.99, confidence: 0.99 } },
  usage: { total_input_tokens: 100, total_output_tokens: 0, total_tokens: 100 },
};

async function call(body, reply = REPLY, status = 200) {
  const fetchMock = vi.fn(async () => new Response(JSON.stringify(reply), { status }));
  vi.stubGlobal("fetch", fetchMock);
  const result = await handleSystemoneCore({
    body,
    modelInfo: { provider: "gemini", model: "gemini-decision-2" },
    credentials: { apiKey: "test-key" },
  });
  const [url, init] = fetchMock.mock.calls[0];
  return { result, url, headers: init.headers, sent: JSON.parse(init.body) };
}

const ask = (question, state = "s") => ({ model: "gemini/gemini-decision-2", state, questions: { q: question } });

afterEach(() => vi.unstubAllGlobals());

describe("Gemini System One registration", () => {
  it("lists and prices the decision models", () => {
    expect(gemini.serviceKinds).toContain("systemone");
    const ids = gemini.models.filter((m) => m.kind === "systemone").map((m) => m.id);
    expect(ids).toEqual(["gemini-decision-2", "gemini-decision-1"]);
    for (const id of ids) expect(getPricingForModel("gemini", id)).toMatchObject({ input: 0.1, output: 0 });
  });
});

describe("Gemini Decisions API request", () => {
  it("sends the key only in x-goog-api-key and maps noul criteria", async () => {
    const { url, headers, sent } = await call(ask({
      type: "noul", instructions: "Spam?", criteria: { true: "Ads", false: { covers: "chat" } },
    }));
    expect(url).toBe("https://generativelanguage.googleapis.com/v1beta/decisions");
    expect(headers["x-goog-api-key"]).toBe("test-key");
    expect(headers.Authorization).toBeUndefined();
    expect(sent).toEqual({
      model: "gemini-decision-2",
      input: "s",
      questions: {
        q: {
          type: "noul", instructions: "Spam?",
          criteria: { true_description: "Ads", false_description: '{"covers":"chat"}' },
        },
      },
    });
  });

  it("sends structured state and instructions as JSON text and drops null criteria", async () => {
    const { sent } = await call(ask({ type: "noul", instructions: ["a"], criteria: null }, { tier: "gold" }));
    expect(sent.input).toBe('{"tier":"gold"}');
    expect(sent.questions.q).toEqual({ type: "noul", instructions: '["a"]' });
  });

  it("replaces null choice descriptions and keeps score levels in order", async () => {
    const choice = await call(ask({ type: "choice", instructions: "i", criteria: { "cx/a": null, b: "B" } }));
    expect(choice.sent.questions.q.criteria).toEqual({ "cx/a": "", b: "B" });
    const score = await call(ask({ type: "score", instructions: "i", criteria: ["low", { d: "high" }] }));
    expect(score.sent.questions.q.criteria).toEqual(["low", '{"d":"high"}']);
  });
});

describe("Gemini Decisions API response", () => {
  const question = { type: "noul", instructions: "i" };

  it("returns the System One shape and usage", async () => {
    const { result } = await call(ask(question));
    expect(await result.response.json()).toEqual({
      model: "gemini-decision-2",
      answers: REPLY.answers,
      usage: { input_tokens: 100, output_tokens: 0 },
    });
    expect(result.usage).toEqual({ prompt_tokens: 100, completion_tokens: 0 });
  });

  it("rescales choice confidence and leaves score confidence alone", async () => {
    const score = { type: "score", score: 1, probabilities: { 0: 0.1, 1: 0.8, 2: 0.1 }, confidence: 0.73 };
    const { result } = await call(ask(question), {
      answers: {
        pick: { type: "choice", choice: "a", probabilities: { a: 0.8, b: 0.2 }, confidence: 0.8 },
        even: { type: "choice", choice: "a", probabilities: { a: 0.5, b: 0.5 }, confidence: 0.5 },
        score,
      },
    });
    const { answers } = await result.response.json();
    expect(answers.pick.confidence).toBeCloseTo(0.6);
    expect(answers.even.confidence).toBe(0);
    expect(answers.score).toEqual(score);
  });

  it("passes safety blocks through as 400 and rejects a reply without answers", async () => {
    const blocked = await call(ask(question), { error: { code: "safety", message: "Request blocked" } }, 400);
    expect(blocked.result).toMatchObject({ success: false, status: 400 });
    expect(blocked.result.error).toContain("Request blocked");
    const empty = await call(ask(question), {});
    expect(empty.result).toMatchObject({ success: false, status: 502 });
  });
});

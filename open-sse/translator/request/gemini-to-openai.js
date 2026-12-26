import { register } from "../index.js";
import { FORMATS } from "../formats.js";
import { adjustMaxTokens } from "../formats/maxTokens.js";
import { normalizeSchemaTypes } from "../formats/gemini.js";
import { encodeDataUri } from "../concerns/image.js";
import { collapseTextParts } from "../concerns/message.js";
import { ROLE, GEMINI_ROLE, OPENAI_BLOCK } from "../schema/index.js";

// Convert Gemini request to OpenAI format
export function geminiToOpenAIRequest(model, body, stream) {
  const result = {
    model: model,
    messages: [],
    stream: stream
  };

  // Generation config
  if (body.generationConfig) {
    const config = body.generationConfig;
    if (config.maxOutputTokens) {
      const tempBody = { max_tokens: config.maxOutputTokens, tools: body.tools };
      result.max_tokens = adjustMaxTokens(tempBody);
    }
    if (config.temperature !== undefined) {
      result.temperature = config.temperature;
    }
    if (config.topP !== undefined) {
      result.top_p = config.topP;
    }
    // Strict OpenAI-compatible upstreams reject top_k, so only Gemini-family models get it.
    if (config.topK !== undefined && /gemini|gemma/i.test(model)) {
      result.top_k = config.topK;
    }
    if (config.stopSequences?.length) {
      result.stop = config.stopSequences;
    }
    // Kept in Gemini shape: extractThinking() reads it and applyThinking() maps it per provider.
    // includeThoughts alone carries no thinking intent and would leak upstream unmapped.
    const { thinkingBudget, thinkingLevel } = config.thinkingConfig || {};
    if (thinkingBudget !== undefined || thinkingLevel !== undefined) {
      result.thinkingConfig = config.thinkingConfig;
    }
    if (config.responseMimeType === "application/json") {
      const schema = config.responseJsonSchema || normalizeSchemaTypes(config.responseSchema);
      result.response_format = schema
        ? { type: "json_schema", json_schema: { name: "response", schema } }
        : { type: "json_object" };
    }
  }

  // System instruction
  if (body.systemInstruction) {
    const systemText = extractGeminiText(body.systemInstruction);
    if (systemText) {
      result.messages.push({
        role: ROLE.SYSTEM,
        content: systemText
      });
    }
  }

  // Convert contents to messages
  if (body.contents && Array.isArray(body.contents)) {
    const callIds = createCallIdTracker();
    for (const content of body.contents) {
      const converted = convertGeminiContent(content, callIds);
      if (converted) {
        if (Array.isArray(converted)) result.messages.push(...converted);
        else result.messages.push(converted);
      }
    }
  }

  // Tools
  if (body.tools && Array.isArray(body.tools)) {
    result.tools = [];
    for (const tool of body.tools) {
      if (tool.functionDeclarations) {
        for (const func of tool.functionDeclarations) {
          result.tools.push({
            type: OPENAI_BLOCK.FUNCTION,
            function: {
              name: func.name,
              description: func.description || "",
              parameters: normalizeSchemaTypes(func.parameters) || func.parametersJsonSchema || { type: "object", properties: {} }
            }
          });
        }
      }
    }
  }

  // Only Google built-in tools were declared; some providers reject an empty array.
  if (result.tools?.length === 0) delete result.tools;
  applyToolConfig(result, body.toolConfig?.functionCallingConfig);

  return result;
}

// Gemini functionCallingConfig -> OpenAI tool_choice (rejected upstream when there are no tools)
function applyToolConfig(result, config) {
  if (!config?.mode || !result.tools?.length) return;
  if (config.mode === "NONE") {
    result.tool_choice = "none";
  } else if (config.mode === "ANY") {
    const allowed = config.allowedFunctionNames || [];
    if (allowed.length > 0) {
      result.tools = result.tools.filter((tool) => allowed.includes(tool.function.name));
    }
    result.tool_choice = allowed.length === 1
      ? { type: OPENAI_BLOCK.FUNCTION, function: { name: allowed[0] } }
      : "required";
  } else {
    result.tool_choice = "auto";
  }
}

// Gemini call ids are optional. Derive deterministic ones from the name, numbered when a name
// repeats, and answer id-less responses with the oldest open call of the same name.
function createCallIdTracker() {
  const counts = new Map();
  const open = new Map();
  return {
    forCall({ id, name }) {
      if (!id) {
        const n = (counts.get(name) || 0) + 1;
        counts.set(name, n);
        id = n === 1 ? `call_${name}` : `call_${name}__${n}`;
      }
      open.set(name, [...(open.get(name) || []), id]);
      return id;
    },
    forResponse({ id, name }) {
      const ids = open.get(name) || [];
      const resolved = id || ids[0] || `call_${name}`;
      open.set(name, ids.filter((openId) => openId !== resolved));
      return resolved;
    },
  };
}

// Convert Gemini content to OpenAI message
function convertGeminiContent(content, callIds) {
  // Gemini treats a missing role as user.
  const role = content.role === GEMINI_ROLE.MODEL ? ROLE.ASSISTANT : ROLE.USER;
  
  if (!content.parts || !Array.isArray(content.parts)) {
    return null;
  }

  const parts = [];
  const toolCalls = [];
  const toolResults = [];

  for (const part of content.parts) {
    // Thought summaries are output only; replaying them would turn reasoning into an answer.
    if (part.text !== undefined && part.thought !== true) {
      parts.push({ type: OPENAI_BLOCK.TEXT, text: part.text });
    }

    if (part.inlineData) {
      parts.push({
        type: OPENAI_BLOCK.IMAGE_URL,
        image_url: {
          url: encodeDataUri(part.inlineData.mimeType, part.inlineData.data)
        }
      });
    }

    if (part.functionCall) {
      toolCalls.push({
        id: callIds.forCall(part.functionCall),
        type: OPENAI_BLOCK.FUNCTION,
        function: {
          name: part.functionCall.name,
          arguments: JSON.stringify(part.functionCall.args || {})
        }
      });
    }

    if (part.functionResponse) {
      toolResults.push({
        role: ROLE.TOOL,
        tool_call_id: callIds.forResponse(part.functionResponse),
        content: JSON.stringify(part.functionResponse.response?.result || part.functionResponse.response || {})
      });
    }
  }

  let message = null;
  if (toolCalls.length > 0) {
    message = { role: ROLE.ASSISTANT };
    if (parts.length > 0) {
      message.content = collapseTextParts(parts);
    }
    message.tool_calls = toolCalls;
  } else if (parts.length > 0) {
    message = {
      role,
      content: collapseTextParts(parts)
    };
  }

  // Complete the parts scan before returning: parallel results must all precede
  // any co-located follow-up text or calls in the OpenAI message sequence.
  if (toolResults.length > 0) {
    return message ? [...toolResults, message] : toolResults;
  }
  return message;
}

// Extract text from Gemini content
function extractGeminiText(content) {
  if (typeof content === "string") return content;
  if (content.parts && Array.isArray(content.parts)) {
    return content.parts.map(p => p.text || "").join("\n");
  }
  return "";
}

// Register
register(FORMATS.GEMINI, FORMATS.OPENAI, geminiToOpenAIRequest, null);
register(FORMATS.GEMINI_CLI, FORMATS.OPENAI, geminiToOpenAIRequest, null);


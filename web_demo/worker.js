const MODELS = {
  gemma: "@cf/google/gemma-4-26b-a4b-it",
  qwen: "@cf/qwen/qwen3.8-27b"
};

function plain(body, status = 200) {
  return new Response(body, {
    status,
    headers: {
      "Content-Type": "text/plain; charset=utf-8"
    }
  });
}

function filterSSE(stream, model) {
  let buffer = "";
  let eventData = [];
  let finishReason = null;
  let emitted = 0;

  function emitEvent(controller) {
    const data = eventData.join("\n");
    eventData = [];

    if (!data || data.trim() === "[DONE]") return;

    const json = JSON.parse(data);

    if (json.error) {
      throw new Error(JSON.stringify(json.error));
    }

    const choice = json.choices?.[0];

    if (choice?.finish_reason) {
      finishReason = choice.finish_reason;
    }

    const content = choice?.delta?.content;

    const text = typeof content === "string"
      ? content
      : Array.isArray(content)
        ? content.filter(
            p => p?.type === "text" &&
            typeof p.text === "string"
          ).map(p => p.text).join("")
        : typeof json.response === "string"
          ? json.response
          : "";

    if (text) {
      emitted += text.length;
      controller.enqueue(text);
    }
  }

  function line(value, controller) {
    if (value.endsWith("\r")) {
      value = value.slice(0, -1);
    }

    if (value === "") {
      emitEvent(controller);
    } else if (value.startsWith("data:")) {
      eventData.push(value.slice(5).replace(/^ /, ""));
    }
  }

  return stream
    .pipeThrough(new TextDecoderStream())
    .pipeThrough(new TransformStream({
      transform(chunk, controller) {
        buffer += chunk;

        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";

        for (const value of lines) {
          line(value, controller);
        }
      },

      flush(controller) {
        if (buffer) {
          line(buffer, controller);
        }

        emitEvent(controller);

        console.log("Stream complete", {
          model,
          finishReason,
          emitted
        });
      }
    }))
    .pipeThrough(new TextEncoderStream());
}

export default {
  async fetch(request, env) {
    if (
      env.API_KEY &&
      request.headers.get("Authorization") !==
        `Bearer ${env.API_KEY}`
    ) {
      return plain("Unauthorized", 401);
    }

    if (request.method === "GET") {
      return Response.json({
        version: "multi-model-v1",
        models: MODELS
      });
    }

    if (request.method !== "POST") {
      return plain("Use POST", 405);
    }

    let body;

    try {
      body = await request.json();
    } catch {
      return plain("Invalid JSON", 400);
    }

    if (!body || typeof body !== "object" ||
        Array.isArray(body)) {
      return plain("Invalid JSON object", 400);
    }

    const {
      prompt,
      image,
      model = "gemma",
      thinking = false,
      debug = false
    } = body;

    if (typeof prompt !== "string" || !prompt.trim()) {
      return plain("Missing prompt", 400);
    }

    if (
      typeof model !== "string" ||
      !Object.hasOwn(MODELS, model)
    ) {
      return plain("Unsupported model", 400);
    }

    if (typeof thinking !== "boolean") {
      return plain("Invalid thinking value", 400);
    }

    if (image != null && (
      typeof image !== "string" ||
      !/^data:image\/(jpeg|png);base64,/.test(image) ||
      image.length > 12 * 1024 * 1024
    )) {
      return plain("Invalid or oversized image", 400);
    }

    const content = image
      ? [
          { type: "text", text: prompt },
          {
            type: "image_url",
            image_url: { url: image }
          }
        ]
      : prompt;

    const options = {
      messages: [{ role: "user", content }],
      stream: true,

      seed: body.seed ?? 42,
      temperature: body.temperature ?? 0.0,

      max_completion_tokens: thinking
        ? (model === "qwen" ? 8192 : 16384)
        : 4096,

      chat_template_kwargs: {
        enable_thinking: thinking
      }
    };

    if (model === "qwen" && thinking) {
      options.reasoning_effort = "medium";
    }

    try {
      const stream = await env.AI.run(
        MODELS[model],
        options
      );

      if (debug === true) {
        return new Response(stream, {
          headers: {
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-store"
          }
        });
      }

      return new Response(filterSSE(stream, model), {
        headers: {
          "Content-Type": "text/plain; charset=utf-8",
          "Cache-Control": "no-store, no-transform",
          "X-Content-Type-Options": "nosniff",
          "X-AI-Model": MODELS[model]
        }
      });

    } catch (error) {
      console.error(error);
      return plain("AI request failed: " + String(error), 502);
    }
  }
};

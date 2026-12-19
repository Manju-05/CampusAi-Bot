const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export async function askCampusAI(question, history = []) {
  const res = await fetch(`${API_BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history }),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Failed to get response from Campus AI");
  }
  return res.json();
}

export async function askCampusAIStream(question, history = [], { onMeta, onToken } = {}) {
  const res = await fetch(`${API_BASE}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history }),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Failed to stream response from Campus AI");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed.startsWith("data:")) continue;
      const payload = JSON.parse(trimmed.slice(5).trim());
      if (payload.type === "meta" && onMeta) {
        onMeta(payload);
      } else if (payload.type === "token" && onToken) {
        onToken(payload.text);
      } else if (payload.type === "error") {
        throw new Error(payload.detail || "Streaming error");
      }
    }
  }
}

export async function uploadPolicy(file) {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE}/upload-policy`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Failed to upload policy");
  }
  return res.json();
}
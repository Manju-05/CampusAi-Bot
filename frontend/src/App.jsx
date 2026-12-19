import { useState, useEffect } from "react";
import { askCampusAIStream, uploadPolicy } from "./api";
import "./App.css";

const STORAGE_KEY = "campus_ai_chats_v1";

const STARTER_QUESTIONS = [
  "What is the minimum attendance for labs?",
  "Top 3 students in AIML",
  "Students enrolled in CSE302 with A+",
  "Check placement eligibility for SIT2023CSE001",
];

function createEmptyChat() {
  return {
    id: String(Date.now()),
    title: "New Chat",
    createdAt: new Date().toISOString(),
    messages: [],
    references: [],
  };
}

function formatTime(iso) {
  try {
    return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch {
    return "";
  }
}

function isToday(iso) {
  const d = new Date(iso);
  const now = new Date();
  return (
    d.getFullYear() === now.getFullYear() &&
    d.getMonth() === now.getMonth() &&
    d.getDate() === now.getDate()
  );
}

function FormattedText({ text }) {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return (
    <>
      {parts.map((part, idx) => {
        if (part.startsWith("**") && part.endsWith("**")) {
          return <strong key={idx}>{part.slice(2, -2)}</strong>;
        }
        if (part.startsWith("`") && part.endsWith("`")) {
          return <code key={idx}>{part.slice(1, -1)}</code>;
        }
        return <span key={idx}>{part}</span>;
      })}
    </>
  );
}

export default function App() {
  const [chats, setChats] = useState(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
      if (Array.isArray(saved) && saved.length > 0) return saved;
    } catch {
      // ignore invalid storage
    }
    return [createEmptyChat()];
  });
  const [activeChatId, setActiveChatId] = useState(() => chats[0]?.id);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState("");

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(chats.slice(0, 25)));
    } catch {
      // ignore storage quota errors
    }
  }, [chats]);

  const activeChat = chats.find((c) => c.id === activeChatId) || chats[0];

  function handleNewChat() {
    if (loading) return;
    const fresh = createEmptyChat();
    setChats((prev) => [fresh, ...prev]);
    setActiveChatId(fresh.id);
    setInput("");
  }

  async function sendQuestion(question) {
    const trimmed = question.trim();
    if (!trimmed || loading || !activeChat) return;

    const targetId = activeChat.id;
    const historyPayload = activeChat.messages
      .slice(-6)
      .map((m) => ({ role: m.role, text: m.text }));

    const userMsg = {
      role: "user",
      text: trimmed,
      time: new Date().toISOString(),
    };
    const aiMsgId = String(Date.now() + 1);
    const placeholderAiMsg = {
      id: aiMsgId,
      role: "assistant",
      text: "",
      route: null,
      sources: [],
      references: [],
      time: new Date().toISOString(),
    };

    setChats((prev) =>
      prev.map((c) =>
        c.id === targetId
          ? {
              ...c,
              title: c.messages.length === 0 ? trimmed.slice(0, 36) : c.title,
              messages: [...c.messages, userMsg, placeholderAiMsg],
            }
          : c
      )
    );
    setInput("");
    setLoading(true);

    try {
      await askCampusAIStream(trimmed, historyPayload, {
        onMeta: (meta) => {
          setChats((prev) =>
            prev.map((c) =>
              c.id === targetId
                ? {
                    ...c,
                    references: meta.references?.length ? meta.references : c.references,
                    messages: c.messages.map((m) =>
                      m.id === aiMsgId
                        ? { ...m, route: meta.route, sources: meta.sources || [] }
                        : m
                    ),
                  }
                : c
            )
          );
        },
        onToken: (token) => {
          setChats((prev) =>
            prev.map((c) =>
              c.id === targetId
                ? {
                    ...c,
                    messages: c.messages.map((m) =>
                      m.id === aiMsgId ? { ...m, text: m.text + token } : m
                    ),
                  }
                : c
            )
          );
        },
      });
    } catch (err) {
      setChats((prev) =>
        prev.map((c) =>
          c.id === targetId
            ? {
                ...c,
                messages: c.messages.map((m) =>
                  m.id === aiMsgId ? { ...m, text: `Error: ${err.message}` } : m
                ),
              }
            : c
        )
      );
    } finally {
      setLoading(false);
    }
  }

  function handleSend(e) {
    e.preventDefault();
    sendQuestion(input);
  }

  async function handleUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadStatus("Uploading...");
    try {
      const res = await uploadPolicy(file);
      setUploadStatus(res.message);
    } catch (err) {
      setUploadStatus(`Error: ${err.message}`);
    }
    e.target.value = "";
  }

  const todayChats = chats.filter((c) => isToday(c.createdAt));
  const earlierChats = chats.filter((c) => !isToday(c.createdAt));

  return (
    <div className="app-shell">
      {/* Left Sidebar */}
      <aside className="sidebar">
        <button type="button" className="new-chat-btn" onClick={handleNewChat} disabled={loading}>
          <span>New Chat</span>
          <span className="plus-icon">+</span>
        </button>

        <div className="history-list">
          {todayChats.length > 0 && (
            <div className="history-group">
              <div className="group-label">Today</div>
              {todayChats.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  className={`history-item ${c.id === activeChat?.id ? "active" : ""}`}
                  onClick={() => setActiveChatId(c.id)}
                >
                  {c.title}
                </button>
              ))}
            </div>
          )}

          {earlierChats.length > 0 && (
            <div className="history-group">
              <div className="group-label">Previous</div>
              {earlierChats.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  className={`history-item ${c.id === activeChat?.id ? "active" : ""}`}
                  onClick={() => setActiveChatId(c.id)}
                >
                  {c.title}
                </button>
              ))}
            </div>
          )}
        </div>
      </aside>

      {/* Right Column: Main Chat */}
      <main className="chat-main">
        <header className="chat-header">
          <div className="chat-title">{activeChat?.title || "Campus AI Assistant"}</div>
          <div className="chat-subtitle">Sigma Institute of Technology</div>
        </header>

        <div className="chat-messages">
          {activeChat?.messages.length === 0 ? (
            <div className="empty-chat">
              <h3>Campus AI Assistant</h3>
              <p>Ask about college policies, hostel/lab rules, students, subjects, or enrollments.</p>
              <div className="starter-grid">
                {STARTER_QUESTIONS.map((q) => (
                  <button
                    key={q}
                    type="button"
                    className="starter-btn"
                    onClick={() => sendQuestion(q)}
                    disabled={loading}
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            activeChat?.messages.map((msg, i) =>
              msg.role === "user" ? (
                <div key={i} className="msg-row user-row">
                  <div className="msg-time">You • {formatTime(msg.time)}</div>
                  <div className="user-bubble">{msg.text}</div>
                </div>
              ) : (
                <div key={i} className="msg-row ai-row">
                  <div className="ai-label">Campus AI</div>
                  <div className="ai-text">
                    <FormattedText text={msg.text} />
                  </div>
                  {msg.sources && msg.sources.length > 0 && (
                    <div className="ai-meta">
                      Route: <strong>{msg.route}</strong> • {msg.sources.join(", ")}
                    </div>
                  )}
                </div>
              )
            )
          )}
          {loading && <div className="ai-loading">Campus AI is thinking...</div>}
        </div>

        {uploadStatus && <div className="upload-banner">{uploadStatus}</div>}

        <form className="chat-input-bar" onSubmit={handleSend}>
          <label className="attach-btn" title="Upload Policy (.txt / .pdf)">
            +
            <input type="file" accept=".txt,.pdf" onChange={handleUpload} hidden disabled={loading} />
          </label>
          <input
            type="text"
            placeholder="Ask about campus policies, students, subjects, or enrollments..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            disabled={loading}
          />
          <button type="submit" disabled={loading || !input.trim()}>
            Send
          </button>
        </form>
      </main>
    </div>
  );
}

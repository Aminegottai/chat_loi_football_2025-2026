import React, { useState } from "react";
import axios from "axios";
import "./App.css";

const BACKEND = import.meta.env.VITE_BACKEND_URL || "http://localhost:8000";

export default function App() {
  const [messages, setMessages] = useState([]);
  const [q, setQ] = useState("");

  const send = async () => {
    if (!q.trim()) return;
    const userMsg = { role: "user", text: q };
    setMessages((m) => [...m, userMsg]);

    try {
      const resp = await axios.post(`${BACKEND}/chat`, { question: q, top_k: 4 });
      const bot = {
        role: "bot",
        text: String(resp?.data?.answer ?? ""),
        sources: Array.isArray(resp?.data?.sources) ? resp.data.sources : [],
      };
      setMessages((m) => [...m, bot]);
    } catch (e) {
      const serverDetail = e?.response?.data?.detail || e?.response?.data?.answer || "";
      const msg = serverDetail || e.message || "Erreur inconnue";
      const bot = { role: "bot", text: "Erreur serveur: " + msg };
      setMessages((m) => [...m, bot]);
    }

    setQ("");
  };

  return (
    <div className="page">
      <div className="orb orb-a" />
      <div className="orb orb-b" />
      <main className="chat-shell">
        <header className="chat-header">
          <p className="tag">Assistant officiel non-juridique</p>
          <h1>Lois du Football</h1>
          <p className="subtitle">
            Pose ta question sur les regles du jeu et recois une reponse avec des extraits de source.
          </p>
        </header>

        <section className="chat-stream">
          {messages.length === 0 && (
            <div className="empty-state">
              <h2>Prete pour le coup d envoi</h2>
              <p>
                Exemple: Un tacle par derriere sans contact ballon, c est carton rouge direct ou jaune?
              </p>
            </div>
          )}

          {messages.map((m, i) => (
            <article
              key={`${m.role}-${i}`}
              className={`message ${m.role === "user" ? "message-user" : "message-bot"}`}
            >
              <div className="message-role">{m.role === "user" ? "Vous" : "Assistant"}</div>
              <p className="message-text">{typeof m.text === "string" ? m.text : JSON.stringify(m.text)}</p>
              {!!m.sources?.length && (
                <div className="source-list">
                  {m.sources.map((source, idx) => {
                    const label =
                      typeof source === "string"
                        ? source
                        : source?.meta
                          ? `${source.meta}${source.idx ? ` [${source.idx}]` : ""}`
                          : JSON.stringify(source);
                    return (
                      <span key={`${idx}-${label}`} className="source-chip">
                        {label}
                      </span>
                    );
                  })}
                </div>
              )}
            </article>
          ))}
        </section>

        <footer className="chat-input-wrap">
          <input
            type="text"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="Pose ta question sur les lois du football..."
            onKeyDown={(e) => {
              if (e.key === "Enter") send();
            }}
          />
          <button onClick={send} disabled={!q.trim()}>Envoyer</button>
        </footer>
      </main>
    </div>
  );
}
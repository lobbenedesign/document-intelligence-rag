const STORAGE_KEY = "docrag.onboarding.dismissed.v1";
const THEME_KEY = "docrag.theme";

const SUGGESTED_QUERIES = [
  "quali sono le condizioni per il rimborso anticipato?",
  "qual è il tasso di interesse applicato?",
  "come funziona la ricetta della carbonara?",
];

function initOnboarding() {
  const backdrop = document.getElementById("onboarding-backdrop");
  const dismissBtn = document.getElementById("onboarding-dismiss");
  let dismissed = false;
  try {
    dismissed = !!window.localStorage.getItem(STORAGE_KEY);
  } catch {
    dismissed = false;
  }
  if (!dismissed) backdrop.hidden = false;

  dismissBtn.addEventListener("click", () => {
    backdrop.hidden = true;
    try {
      window.localStorage.setItem(STORAGE_KEY, "1");
    } catch {
      // ignore
    }
  });
}

function initTheme() {
  let theme = "dark";
  try {
    theme = window.localStorage.getItem(THEME_KEY) || "dark";
  } catch {
    // ignore
  }
  document.documentElement.setAttribute("data-theme", theme);
  const btn = document.getElementById("theme-toggle");
  btn.textContent = theme === "dark" ? "☀︎" : "☾";
  btn.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    btn.textContent = next === "dark" ? "☀︎" : "☾";
    try {
      window.localStorage.setItem(THEME_KEY, next);
    } catch {
      // ignore
    }
  });
}

async function fetchJson(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) throw new Error(`${url} failed: ${res.status}`);
  return res.json();
}

async function loadHealthAndDocuments() {
  const [health, docs] = await Promise.all([fetchJson("/healthz"), fetchJson("/documents")]);
  const strip = document.getElementById("stat-strip");
  strip.innerHTML = "";
  const items = [
    ["documenti indicizzati", health.documents_indexed],
    ["chunk indicizzati", health.chunks_indexed],
  ];
  for (const [label, value] of items) {
    const div = document.createElement("div");
    div.className = "stat-item";
    div.innerHTML = `<span class="stat-value">${value}</span><span class="stat-label">${label}</span>`;
    strip.appendChild(div);
  }

  const list = document.getElementById("document-list");
  list.innerHTML = docs.documents
    .map(
      (d) => `
      <li>
        <span class="document-title">${d.title}</span>
        <span class="document-type">${d.source_type}</span>
      </li>
    `
    )
    .join("");
}

function initSuggestions() {
  const container = document.getElementById("suggestions");
  container.innerHTML = SUGGESTED_QUERIES.map((q) => `<button type="button" class="suggestion-chip">${q}</button>`).join("");
  container.querySelectorAll(".suggestion-chip").forEach((btn, i) => {
    btn.addEventListener("click", () => {
      document.getElementById("query-input").value = SUGGESTED_QUERIES[i];
      document.getElementById("ask-form").requestSubmit();
    });
  });
}

function appendChatTurn(question, result) {
  const log = document.getElementById("chat-log");
  const empty = log.querySelector(".chat-empty");
  if (empty) empty.remove();

  const turn = document.createElement("div");
  turn.className = "chat-turn";

  const q = document.createElement("div");
  q.className = "chat-question";
  q.textContent = question;
  turn.appendChild(q);

  const a = document.createElement("div");
  a.className = `chat-answer ${result.grounded ? "" : "refused"}`;
  const badge = `<span class="grounded-badge ${result.grounded ? "grounded" : "refused"}">${result.grounded ? "fondata su citazioni" : "rifiutata"}</span>`;
  const citations = result.citations.length
    ? `<div class="citation-list">${result.citations
        .map(
          (c) => `<div class="citation"><span class="citation-title">${c.document_title}</span> — ${c.snippet}</div>`
        )
        .join("")}</div>`
    : "";
  a.innerHTML = `${badge}<div>${result.answer}</div>${citations}`;
  turn.appendChild(a);

  log.appendChild(turn);
  log.scrollTop = log.scrollHeight;
}

async function submitAsk(event) {
  event.preventDefault();
  const input = document.getElementById("query-input");
  const query = input.value.trim();
  if (!query) return;
  input.value = "";

  try {
    const result = await fetchJson("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });
    appendChatTurn(query, result);
  } catch (err) {
    appendChatTurn(query, { answer: `Errore: ${err.message}`, grounded: false, citations: [] });
  }
}

async function main() {
  initOnboarding();
  initTheme();
  initSuggestions();
  document.getElementById("chat-log").innerHTML = '<p class="chat-empty">Fai una domanda per iniziare, o usa un suggerimento qui sotto.</p>';
  document.getElementById("ask-form").addEventListener("submit", submitAsk);
  await loadHealthAndDocuments();
}

main();

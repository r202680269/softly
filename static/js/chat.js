// Softly chat: live messages over WebSocket, read receipts, typing, presence, hearts,
// and the kinder-version check before sending.
(() => {
  const root = document.getElementById("chat");
  if (!root) return;
  const ME = Number(root.dataset.me);
  const PARTNER = root.dataset.partnerName;
  const urls = { messages: root.dataset.messages, suggest: root.dataset.suggest, send: root.dataset.send };
  const $ = (id) => document.getElementById(id);
  const thread = $("thread"), form = $("composer"), draft = $("draft");
  const sendBtn = form.querySelector(".send"), sheet = $("sheet"), safety = $("safety");
  const presence = $("presence"), presenceText = $("presence-text");
  const csrf = form.querySelector("[name=csrfmiddlewaretoken]").value;
  const baseTitle = document.title;

  const msgs = new Map();     // id -> {data, el}
  let ws = null, wsOpen = false, retry = 0, pollTimer = null;
  let partnerOnline = false, partnerTyping = false, typingClear = null;
  let unread = 0, current = null;

  // ------------------------------------------------------------ helpers ---
  const post = (url, body) => fetch(url, {
    method: "POST", headers: { "Content-Type": "application/json", "X-CSRFToken": csrf },
    body: JSON.stringify(body),
  }).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); });

  const atBottom = () => thread.scrollHeight - thread.scrollTop - thread.clientHeight < 90;
  const toBottom = () => { thread.scrollTop = thread.scrollHeight; };
  const lastId = () => Math.max(0, ...msgs.keys());

  // ------------------------------------------------------------ messages ---
  function render(data) {
    const known = msgs.get(data.id);
    const mine = data.sender_id === ME;
    let el = known?.el;
    if (!el) {
      el = document.createElement("div");
      el.className = "bubble " + (mine ? "mine" : "theirs");
      el.dataset.id = data.id;
      el.innerHTML = '<span class="text"></span><span class="meta"><span class="time"></span><span class="ticks" aria-hidden="true"></span></span>' +
                     '<span class="react" hidden><svg><use href="#heart"/></svg></span>';
      el.querySelector(".text").textContent = data.text;
      if (!mine) el.addEventListener("dblclick", () => sendWs({ type: "heart", id: data.id }));
      // keep order by id (a catch-up can deliver older messages late)
      const after = [...thread.querySelectorAll(".bubble")].find(b => Number(b.dataset.id) > data.id);
      after ? thread.insertBefore(el, after) : thread.insertBefore(el, $("typing-row") || null);
    }
    el.querySelector(".time").textContent = data.time;
    const ticks = el.querySelector(".ticks");
    if (mine) {
      ticks.textContent = data.read_at ? "✓✓" : "✓";
      ticks.classList.toggle("is-read", !!data.read_at);
      el.setAttribute("aria-label", `You, ${data.time}, ${data.read_at ? "read" : "sent"}: ${data.text}`);
    }
    el.querySelector(".react").hidden = !data.hearted;
    el.classList.toggle("is-hearted", !!data.hearted);
    msgs.set(data.id, { data, el });
    updateSeenLine();
  }

  function updateSeenLine() {
    // "Read 22:56" / "Sent" under your most recent message only
    let line = $("seen-line");
    const mine = [...msgs.values()].filter(m => m.data.sender_id === ME).sort((a, b) => a.data.id - b.data.id);
    const last = mine.at(-1);
    if (!last) { line?.remove(); return; }
    if (!line) { line = document.createElement("p"); line.id = "seen-line"; line.className = "seen-line"; }
    const newest = Math.max(...msgs.keys());
    if (last.data.id !== newest) { line.remove(); return; }  // partner replied after; no need to show
    line.textContent = last.data.read_at ? `Read ${last.data.read_at}` : "Sent";
    last.el.after(line);
  }

  function markRead() {
    if (document.visibilityState !== "visible") return;
    const theirs = [...msgs.values()].filter(m => m.data.sender_id !== ME && !m.data.read_at);
    if (theirs.length) sendWs({ type: "read", up_to: Math.max(...theirs.map(m => m.data.id)) });
    unread = 0; document.title = baseTitle;
  }

  async function catchUp(full) {
    try {
      const r = await fetch(`${urls.messages}?after=${full ? 0 : lastId()}`);
      const { messages } = await r.json();
      const stick = atBottom();
      messages.forEach(render);
      if (messages.length && (stick || full)) toBottom();
      markRead();
    } catch (e) { /* will retry */ }
  }

  // ------------------------------------------------------- live connection ---
  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}${root.dataset.ws}`);
    ws.onopen = () => {
      wsOpen = true; retry = 0; clearInterval(pollTimer); pollTimer = null;
      setPresence();
      catchUp(true);  // refresh everything: read receipts and hearts may have changed while away
    };
    ws.onmessage = (e) => handle(JSON.parse(e.data));
    ws.onclose = (e) => {
      wsOpen = false; partnerOnline = false; setPresence();
      if (e.code === 4403) return;                      // not allowed in this chat
      if (!pollTimer) pollTimer = setInterval(() => catchUp(false), 4000);  // fallback while reconnecting
      setTimeout(connect, Math.min(1000 * 2 ** retry++, 15000));
    };
  }
  const sendWs = (obj) => { if (wsOpen) ws.send(JSON.stringify(obj)); };

  function handle(ev) {
    switch (ev.type) {
      case "message": {
        const stick = atBottom() || ev.message.sender_id === ME;
        render(ev.message);
        if (ev.message.sender_id !== ME) {
          showTyping(false);
          if (document.visibilityState === "visible") markRead();
          else { unread++; document.title = `(${unread}) ${PARTNER} · Softly`; }
        }
        if (stick) toBottom();
        break;
      }
      case "read":
        if (ev.reader_id === ME) break;
        msgs.forEach(m => { if (m.data.sender_id === ME && m.data.id <= ev.up_to && !m.data.read_at) render({ ...m.data, read_at: ev.at }); });
        break;
      case "heart": {
        const m = msgs.get(ev.id);
        if (m) render({ ...m.data, hearted: ev.hearted });
        break;
      }
      case "typing":
        if (ev.user_id !== ME) showTyping(ev.typing);
        break;
      case "presence":
        if (ev.user_id === ME) break;
        partnerOnline = ev.online;
        if (!ev.online) showTyping(false);
        if (ev.ask) sendWs({ type: "here" });
        setPresence();
        break;
    }
  }

  function setPresence() {
    presence.classList.toggle("is-online", wsOpen && partnerOnline);
    presenceText.textContent = !wsOpen ? "Reconnecting…" : partnerTyping ? "typing…" : partnerOnline ? "Online" : "Offline";
  }

  function showTyping(on) {
    partnerTyping = on;
    clearTimeout(typingClear);
    let row = $("typing-row");
    if (on) {
      if (!row) {
        row = document.createElement("div");
        row.id = "typing-row"; row.className = "bubble theirs typing";
        row.setAttribute("aria-label", `${PARTNER} is typing`);
        row.innerHTML = "<i></i><i></i><i></i>";
        const stick = atBottom();
        thread.appendChild(row);
        if (stick) toBottom();
      }
      typingClear = setTimeout(() => showTyping(false), 6000);  // in case the "stopped" event is lost
    } else row?.remove();
    setPresence();
  }

  // your own typing: tell the partner, at most every 2 s, and stop after 3 s idle
  let typingSent = 0, typingIdle = null;
  draft.addEventListener("input", () => {
    autosize();
    if (!draft.value.trim()) return stopTyping();
    if (Date.now() - typingSent > 2000) { sendWs({ type: "typing", typing: true }); typingSent = Date.now(); }
    clearTimeout(typingIdle); typingIdle = setTimeout(stopTyping, 3000);
  });
  function stopTyping() { if (typingSent) { sendWs({ type: "typing", typing: false }); typingSent = 0; } }

  // ------------------------------------------------------ sending + Softly ---
  async function send(text, outcome, suggestionId) {
    const res = await post(urls.send, { text, outcome, suggestion_id: suggestionId });
    if (res.message) { render(res.message); toBottom(); }   // shows at once even if the socket is down
    draft.value = ""; autosize(); stopTyping();
    closeSheets(); draft.focus();
  }

  function closeSheets() { sheet.hidden = true; safety.hidden = true; current = null; }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = draft.value.trim();
    if (!text) return;
    sendBtn.setAttribute("aria-busy", "true");
    try {
      const s = await post(urls.suggest, { text });
      if (s.action === "keep") return await send(text, "sent_original", s.id);
      current = s;
      if (s.action === "safety") {
        // Self-harm: a check-in, never a block. Their partner may be exactly who they need to reach,
        // and the message goes unchanged so its meaning isn't softened away.
        const selfHarm = s.safety_kind === "self_harm";
        $("safety-title").textContent = selfHarm ? "Are you okay?" : "Let's pause on this one";
        $("safety-text").textContent = s.support || s.why;
        $("btn-safety-send").hidden = !selfHarm;
        safety.hidden = false; $("btn-safety-edit").focus();
        return;
      }
      $("sheet-heading").textContent = s.action === "pause" ? "Take a breath first" : "A kinder way to say it";
      $("sheet-original").textContent = text;
      $("sheet-suggestion").value = s.suggestion;
      $("sheet-why").textContent = s.why || "";
      sheet.hidden = false; $("btn-suggestion").focus();
    } catch (err) {
      await send(text, "sent_original", null).catch(() => {});  // never block a message
    } finally {
      sendBtn.removeAttribute("aria-busy");
    }
  });

  $("btn-original").onclick = () => send(draft.value.trim(), "sent_original", current?.id);
  $("btn-suggestion").onclick = () => {
    const text = $("sheet-suggestion").value.trim();
    send(text, text === (current?.suggestion || "").trim() ? "sent_suggestion" : "edited", current?.id);
  };
  const cancel = () => {
    if (current?.id) post(urls.send, { outcome: "cancelled", suggestion_id: current.id }).catch(() => {});
    closeSheets(); draft.focus();
  };
  $("btn-cancel").onclick = cancel;
  $("btn-safety-edit").onclick = cancel;
  $("btn-safety-send").onclick = () => send(draft.value.trim(), "sent_original", current?.id);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && current) cancel(); });

  draft.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
  });
  function autosize() { draft.style.height = "auto"; draft.style.height = Math.min(draft.scrollHeight, 140) + "px"; }

  document.addEventListener("visibilitychange", markRead);
  window.addEventListener("focus", markRead);

  catchUp(true);
  connect();
})();

/* Interface web AtlasTech :
   - connexion par clé API (GET /auth/me) ;
   - conversations multiples (GET/POST/PATCH/DELETE /conversations) ;
   - chat avec historique et questions de suivi (POST /conversations/{id}/messages) ;
   - citations cliquables et avertissements de vérification.
   Aucune dépendance externe : tout est local, comme le reste du projet. */
(function () {
  "use strict";

  const SESSION_KEY = "atlastech.apiKey";
  const REMEMBER_KEY = "atlastech.apiKey.remembered";
  const DEFAULT_TITLE = "New conversation";

  const WARNING_LABELS = {
    no_citation: "La réponse ne cite aucune source.",
    invalid_citation: "Le modèle a cité un numéro de source qui n'existe pas.",
    context_full: "La fenêtre du modèle était pleine : des passages ont pu être coupés.",
    tool_unavailable: "L'outil Excel était indisponible ; la réponse vient des documents seuls.",
    tool_error: "Un appel à l'outil Excel a échoué ; la réponse vient des documents seuls.",
    tool_forbidden: "Un classeur demandé n'est pas autorisé pour votre rôle.",
    tool_context_truncated: "Les faits Excel fournis au modèle étaient trop longs et ont été tronqués.",
    tool_not_cited: "Des faits Excel ont été fournis mais aucun n'est cité dans la réponse.",
    unsupported_number: "Un nombre de la réponse n'apparaît pas dans les sources citées.",
    unsupported_entity: "Un nom ou un identifiant de la réponse n'apparaît pas dans les sources citées.",
  };

  const SUGGESTIONS = [
    "How many days of paid annual leave do I get?",
    "What is the minimum password length?",
    "What is the total actual cost across the listed projects?",
    "Which tasks are overdue?",
  ];

  const state = {
    apiKey: null,
    user: null,
    conversations: [],
    currentId: null,
    currentMessages: [],
    sending: false,
    category: "",
    pendingStarted: 0,
    pendingTimer: null,
  };

  const $ = (id) => document.getElementById(id);
  const els = {
    loginView: $("login-view"),
    loginForm: $("login-form"),
    loginError: $("login-error"),
    loginSubmit: $("login-submit"),
    apiKeyInput: $("api-key-input"),
    rememberKey: $("remember-key"),
    toggleKey: $("toggle-key"),
    appView: $("app-view"),
    sidebar: $("sidebar"),
    sidebarOverlay: $("sidebar-overlay"),
    conversationList: $("conversation-list"),
    newConversation: $("new-conversation"),
    userName: $("user-name"),
    userRole: $("user-role"),
    userCategories: $("user-categories"),
    logout: $("logout-button"),
    toggleSidebar: $("toggle-sidebar"),
    conversationTitle: $("conversation-title"),
    categorySelect: $("category-select"),
    renameConversation: $("rename-conversation"),
    deleteConversation: $("delete-conversation"),
    messages: $("messages"),
    chatError: $("chat-error"),
    composerForm: $("composer-form"),
    questionInput: $("question-input"),
    sendButton: $("send-button"),
    charCount: $("char-count"),
    toast: $("toast"),
  };

  class ApiError extends Error {
    constructor(message, status, code, requestId) {
      super(message);
      this.status = status;
      this.code = code || null;
      this.requestId = requestId || null;
    }
  }

  async function api(path, options) {
    const opts = options || {};
    const headers = {};
    if (opts.body !== undefined) headers["Content-Type"] = "application/json";
    const key = opts.key !== undefined ? opts.key : state.apiKey;
    if (key && opts.auth !== false) headers["X-API-Key"] = key;

    let response;
    try {
      response = await fetch(path, {
        method: opts.method || "GET",
        headers,
        body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
      });
    } catch (networkError) {
      throw new ApiError("Impossible de joindre le serveur. Vérifiez que l'API est lancée.", 0);
    }

    const text = await response.text();
    let data = null;
    if (text) {
      try { data = JSON.parse(text); } catch (parseError) { data = null; }
    }
    if (!response.ok) {
      const detail = data && data.detail;
      let message = `Erreur ${response.status}.`;
      let code = null;
      let requestId = response.headers.get("X-Request-ID");
      if (detail && typeof detail === "object" && !Array.isArray(detail)) {
        message = detail.message || message;
        code = detail.code || null;
        requestId = detail.request_id || requestId;
      } else if (typeof detail === "string") {
        message = detail;
      } else if (Array.isArray(detail) && detail.length) {
        message = "Requête invalide : " + detail.map((item) => item.msg || "champ invalide").join(", ");
      }
      throw new ApiError(message, response.status, code, requestId);
    }
    return data;
  }

  function showToast(text, isError) {
    els.toast.textContent = text;
    els.toast.classList.toggle("error", Boolean(isError));
    els.toast.hidden = false;
    window.clearTimeout(showToast._timer);
    showToast._timer = window.setTimeout(() => { els.toast.hidden = true; }, 3200);
  }

  function setLoginError(message) {
    if (!message) {
      els.loginError.hidden = true;
      els.loginError.textContent = "";
      return;
    }
    els.loginError.textContent = message;
    els.loginError.hidden = false;
  }

  function showLogin(message) {
    clearPendingTimer();
    closeSidebar();
    state.apiKey = null;
    state.user = null;
    state.conversations = [];
    state.currentId = null;
    state.currentMessages = [];
    state.sending = false;
    state.category = "";
    els.appView.hidden = true;
    els.loginView.hidden = false;
    els.rememberKey.checked = false;
    setLoginError(message || "");
    els.apiKeyInput.value = "";
    els.apiKeyInput.type = "password";
    els.toggleKey.textContent = "Afficher";
    window.setTimeout(() => els.apiKeyInput.focus(), 30);
  }

  function showApp() {
    els.loginView.hidden = true;
    els.appView.hidden = false;
    const user = state.user || {};
    els.userName.textContent = user.username || "";
    els.userRole.textContent = `Rôle : ${user.role || "—"}`;
    els.userCategories.replaceChildren();
    (user.allowed_categories || []).forEach((category) => {
      const chip = document.createElement("span");
      chip.className = "chip";
      chip.textContent = category;
      els.userCategories.appendChild(chip);
    });
    populateCategories();
    renderConversations();
    renderMessages();
    renderHeader();
    updateControls();
    window.setTimeout(() => els.questionInput.focus(), 30);
  }

  /* ---------- Connexion ---------- */

  async function loginWithKey(key, remember) {
    els.loginSubmit.disabled = true;
    els.loginSubmit.textContent = "Connexion…";
    setLoginError("");
    try {
      const me = await api("/auth/me", { key, auth: true });
      state.apiKey = key;
      state.user = me;
      sessionStorage.setItem(SESSION_KEY, key);
      if (remember) localStorage.setItem(REMEMBER_KEY, key);
      else localStorage.removeItem(REMEMBER_KEY);
      showApp();
      await loadConversations();
    } catch (error) {
      sessionStorage.removeItem(SESSION_KEY);
      localStorage.removeItem(REMEMBER_KEY);
      let message = error.message || "Connexion impossible.";
      if (error.status === 401) message = "Clé API invalide ou désactivée.";
      if (error.status === 503) message = "Le service d'authentification est indisponible (PostgreSQL arrêté ?).";
      els.loginView.hidden = false;
      els.appView.hidden = true;
      setLoginError(message);
    } finally {
      els.loginSubmit.disabled = false;
      els.loginSubmit.textContent = "Se connecter";
    }
  }

  function logout() {
    sessionStorage.removeItem(SESSION_KEY);
    localStorage.removeItem(REMEMBER_KEY);
    showLogin();
  }

  /* ---------- Catégories ---------- */

  function populateCategories() {
    const categories = (state.user && state.user.allowed_categories) || [];
    els.categorySelect.replaceChildren();
    const all = document.createElement("option");
    all.value = "";
    all.textContent = "Toutes mes catégories";
    els.categorySelect.appendChild(all);
    categories.forEach((category) => {
      const option = document.createElement("option");
      option.value = category;
      option.textContent = category;
      els.categorySelect.appendChild(option);
    });
    if (state.category && !categories.includes(state.category)) state.category = "";
    els.categorySelect.value = state.category;
  }

  /* ---------- Conversations ---------- */

  function formatDate(iso) {
    if (!iso) return "";
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return "";
    const now = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    const time = `${pad(date.getHours())}:${pad(date.getMinutes())}`;
    const sameDay = date.getFullYear() === now.getFullYear()
      && date.getMonth() === now.getMonth() && date.getDate() === now.getDate();
    if (sameDay) return `aujourd'hui ${time}`;
    const day = `${pad(date.getDate())}/${pad(date.getMonth() + 1)}`;
    return date.getFullYear() === now.getFullYear() ? `${day} ${time}` : `${day}/${date.getFullYear()}`;
  }

  function renderConversations() {
    els.conversationList.replaceChildren();
    if (!state.conversations.length) {
      const empty = document.createElement("div");
      empty.className = "conversation-empty";
      empty.textContent = "Aucune conversation. Posez une question pour commencer.";
      els.conversationList.appendChild(empty);
      return;
    }
    state.conversations.forEach((conversation) => {
      const item = document.createElement("button");
      item.type = "button";
      item.className = "conversation-item" + (conversation.conversation_id === state.currentId ? " active" : "");
      item.dataset.id = conversation.conversation_id;
      item.setAttribute("aria-current", conversation.conversation_id === state.currentId ? "true" : "false");
      const title = document.createElement("span");
      title.className = "conv-title";
      title.textContent = conversation.title || DEFAULT_TITLE;
      const meta = document.createElement("span");
      meta.className = "conv-meta";
      const count = Number(conversation.message_count || 0);
      const countLabel = count === 0 ? "vide" : `${count} message${count > 1 ? "s" : ""}`;
      meta.textContent = `${countLabel} · ${formatDate(conversation.updated_at || conversation.created_at)}`;
      item.append(title, meta);
      item.addEventListener("click", () => {
        if (state.sending) {
          showToast("Une réponse est en cours dans cette conversation.", true);
          return;
        }
        if (conversation.conversation_id !== state.currentId) {
          selectConversation(conversation.conversation_id);
        } else {
          closeSidebar();
        }
      });
      els.conversationList.appendChild(item);
    });
  }

  async function loadConversations() {
    try {
      const list = await api("/conversations");
      state.conversations = Array.isArray(list) ? list : [];
      renderConversations();
      if (state.conversations.length) {
        await selectConversation(state.conversations[0].conversation_id);
      } else {
        clearCurrent();
      }
    } catch (error) {
      if (error.status === 401) {
        showLogin("Votre clé API n'est plus valide. Reconnectez-vous.");
        return;
      }
      showToast(error.message || "Impossible de charger les conversations.", true);
      clearCurrent();
    }
  }

  async function refreshConversations() {
    try {
      const list = await api("/conversations");
      state.conversations = Array.isArray(list) ? list : [];
      renderConversations();
      renderHeader();
    } catch (error) {
      if (error.status === 401) showLogin("Votre clé API n'est plus valide. Reconnectez-vous.");
    }
  }

  function clearCurrent() {
    state.currentId = null;
    state.currentMessages = [];
    hideError();
    renderMessages();
    renderHeader();
    renderConversations();
    updateControls();
  }

  async function selectConversation(conversationId) {
    try {
      const data = await api(`/conversations/${conversationId}`);
      state.currentId = data.conversation_id;
      state.currentMessages = Array.isArray(data.messages) ? data.messages : [];
      hideError();
      renderMessages();
      renderHeader();
      renderConversations();
      updateControls();
      closeSidebar();
    } catch (error) {
      if (error.status === 401) {
        showLogin("Votre clé API n'est plus valide. Reconnectez-vous.");
        return;
      }
      showToast(error.message || "Conversation introuvable.", true);
      if (error.status === 404) {
        state.currentId = null;
        await loadConversations();
      }
    }
  }

  async function createConversation() {
    if (state.sending) return;
    if (!state.currentId) {
      closeSidebar();
      els.questionInput.focus();
      return;
    }
    const current = state.conversations.find((c) => c.conversation_id === state.currentId);
    if (current && Number(current.message_count || 0) === 0) {
      closeSidebar();
      els.questionInput.focus();
      return;
    }
    try {
      const created = await api("/conversations", { method: "POST", body: {} });
      state.conversations.unshift({ ...created, message_count: 0 });
      state.currentId = created.conversation_id;
      state.currentMessages = [];
      hideError();
      renderConversations();
      renderMessages();
      renderHeader();
      updateControls();
      closeSidebar();
      els.questionInput.focus();
    } catch (error) {
      if (error.status === 401) {
        showLogin("Votre clé API n'est plus valide. Reconnectez-vous.");
        return;
      }
      showToast(error.message || "Impossible de créer une conversation.", true);
    }
  }

  async function renameConversation() {
    if (!state.currentId || state.sending) return;
    const current = state.conversations.find((c) => c.conversation_id === state.currentId);
    const currentTitle = (current && current.title) || els.conversationTitle.textContent || "";
    const proposed = window.prompt("Nouveau titre de la conversation :", currentTitle === DEFAULT_TITLE ? "" : currentTitle);
    if (proposed === null) return;
    const title = proposed.trim();
    if (!title) {
      showToast("Le titre ne peut pas être vide.", true);
      return;
    }
    try {
      const updated = await api(`/conversations/${state.currentId}`, { method: "PATCH", body: { title } });
      const item = state.conversations.find((c) => c.conversation_id === state.currentId);
      if (item) item.title = updated.title;
      renderConversations();
      renderHeader();
    } catch (error) {
      if (error.status === 401) {
        showLogin("Votre clé API n'est plus valide. Reconnectez-vous.");
        return;
      }
      showToast(error.message || "Renommage impossible.", true);
    }
  }

  async function deleteConversation() {
    if (!state.currentId || state.sending) return;
    const current = state.conversations.find((c) => c.conversation_id === state.currentId);
    const title = (current && current.title) || "cette conversation";
    if (!window.confirm(`Supprimer la conversation « ${title} » et tous ses messages ?`)) return;
    try {
      await api(`/conversations/${state.currentId}`, { method: "DELETE" });
      state.conversations = state.conversations.filter((c) => c.conversation_id !== state.currentId);
      const next = state.conversations[0];
      if (next) {
        await selectConversation(next.conversation_id);
      } else {
        clearCurrent();
      }
      showToast("Conversation supprimée.");
    } catch (error) {
      if (error.status === 401) {
        showLogin("Votre clé API n'est plus valide. Reconnectez-vous.");
        return;
      }
      showToast(error.message || "Suppression impossible.", true);
    }
  }

  /* ---------- Affichage des messages ---------- */

  function renderHeader() {
    const current = state.conversations.find((c) => c.conversation_id === state.currentId);
    els.conversationTitle.textContent = current ? (current.title || DEFAULT_TITLE) : "Nouvelle conversation";
    els.conversationTitle.title = els.conversationTitle.textContent;
    els.renameConversation.disabled = state.sending || !state.currentId;
    els.deleteConversation.disabled = state.sending || !state.currentId;
  }

  function updateControls() {
    const hasText = Boolean(els.questionInput.value.trim());
    els.sendButton.disabled = state.sending || !hasText;
    els.sendButton.textContent = state.sending ? "..." : "Envoyer";
    els.newConversation.disabled = state.sending;
    els.renameConversation.disabled = state.sending || !state.currentId;
    els.deleteConversation.disabled = state.sending || !state.currentId;
    els.categorySelect.disabled = state.sending;
    els.questionInput.disabled = state.sending;
    els.charCount.textContent = `${els.questionInput.value.length} / 1000`;
  }

  function hideError() {
    els.chatError.hidden = true;
    els.chatError.textContent = "";
  }

  function showError(message) {
    els.chatError.textContent = message;
    els.chatError.hidden = false;
  }

  function appendWithCitations(container, line, sourcesByN) {
    const parts = line.split(/(\[\d+\])/g);
    parts.forEach((part) => {
      const match = /^\[(\d+)\]$/.exec(part);
      if (match && sourcesByN.has(Number(match[1]))) {
        const n = Number(match[1]);
        const button = document.createElement("button");
        button.type = "button";
        button.className = "cite-btn";
        button.dataset.cite = String(n);
        button.textContent = `[${n}]`;
        button.title = `Voir la source [${n}]`;
        container.appendChild(button);
      } else if (part) {
        container.appendChild(document.createTextNode(part));
      }
    });
  }

  function renderAnswer(container, text, sources) {
    const sourcesByN = new Map((sources || []).map((source) => [Number(source.n), source]));
    const paragraphs = String(text || "").split(/\n{2,}/);
    paragraphs.forEach((paragraph) => {
      const p = document.createElement("p");
      paragraph.split("\n").forEach((line, index) => {
        if (index > 0) p.appendChild(document.createElement("br"));
        appendWithCitations(p, line, sourcesByN);
      });
      container.appendChild(p);
    });
  }

  function renderWarnings(warnings) {
    if (!warnings || !warnings.length) return null;
    const box = document.createElement("div");
    box.className = "warnings";
    const title = document.createElement("strong");
    title.textContent = "Contrôles automatiques";
    const list = document.createElement("ul");
    warnings.forEach((code) => {
      const item = document.createElement("li");
      item.textContent = WARNING_LABELS[code] || code;
      list.appendChild(item);
    });
    box.append(title, list);
    return box;
  }

  function renderSources(sources) {
    if (!sources || !sources.length) return null;
    const section = document.createElement("section");
    section.className = "sources";
    const heading = document.createElement("h4");
    heading.textContent = `Sources (${sources.length})`;
    const grid = document.createElement("div");
    grid.className = "source-grid";
    sources.forEach((source) => {
      const card = document.createElement("div");
      card.className = "source-card";
      card.dataset.sourceN = String(source.n);
      card.tabIndex = -1;
      const titleRow = document.createElement("div");
      titleRow.className = "source-title";
      const n = document.createElement("span");
      n.className = "source-n";
      n.textContent = `[${source.n}]`;
      const label = document.createElement("span");
      label.textContent = source.citation || source.title || source.document_id || "Source";
      titleRow.append(n, label);
      card.appendChild(titleRow);

      const metaParts = [];
      if (source.source_type === "xlsx_tool") {
        metaParts.push(source.tool ? `Outil Excel · ${source.tool}` : "Outil Excel");
      } else if (source.source_type) {
        metaParts.push(source.source_type === "pdf" ? "Document PDF" : source.source_type);
      }
      if (typeof source.score === "number") metaParts.push(`Pertinence ${source.score.toFixed(2)}`);
      if (metaParts.length) {
        const meta = document.createElement("div");
        meta.className = "source-meta";
        meta.textContent = metaParts.join(" · ");
        card.appendChild(meta);
      }
      if (source.excerpt) {
        const details = document.createElement("details");
        const summary = document.createElement("summary");
        summary.textContent = "Aperçu du passage";
        const excerpt = document.createElement("p");
        excerpt.textContent = source.excerpt;
        details.append(summary, excerpt);
        card.appendChild(details);
      }
      grid.appendChild(card);
    });
    section.append(heading, grid);
    return section;
  }

  function createPendingMessage() {
    const row = document.createElement("div");
    row.className = "message-row assistant pending-row";
    row.dataset.pending = "true";
    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    const pending = document.createElement("div");
    pending.className = "pending";
    const dots = document.createElement("span");
    dots.className = "dots";
    dots.innerHTML = "<span></span><span></span><span></span>";
    const text = document.createElement("span");
    text.className = "pending-text";
    text.textContent = "Recherche et rédaction… 0 s (1 à 5 min sur CPU)";
    pending.append(dots, text);
    bubble.appendChild(pending);
    row.appendChild(bubble);
    return row;
  }

  function renderMessage(message) {
    const row = document.createElement("div");
    row.className = `message-row ${message.role}`;
    row.dataset.messageId = message.message_id || "";
    row.dataset.role = message.role || "";

    if (message.role === "user") {
      const bubble = document.createElement("div");
      bubble.className = "message-bubble";
      bubble.textContent = message.content || "";
      row.appendChild(bubble);
      return row;
    }

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    const head = document.createElement("div");
    head.className = "message-head";
    const role = document.createElement("span");
    role.className = "role";
    role.textContent = "Assistant";
    head.appendChild(role);
    if (message.refused) {
      const badge = document.createElement("span");
      badge.className = "badge refused";
      badge.textContent = "Refus — information absente";
      head.appendChild(badge);
    }
    if (message.model) {
      const model = document.createElement("span");
      model.textContent = message.model;
      head.appendChild(model);
    }
    if (typeof message.seconds === "number") {
      const secs = document.createElement("span");
      secs.textContent = `${Math.round(message.seconds)} s`;
      head.appendChild(secs);
    }
    if (message.created_at) {
      const when = document.createElement("span");
      when.textContent = formatDate(message.created_at);
      head.appendChild(when);
    }
    bubble.appendChild(head);

    const body = document.createElement("div");
    body.className = "answer-body";
    renderAnswer(body, message.content || "", message.sources || []);
    bubble.appendChild(body);

    const warnings = renderWarnings(message.warnings);
    if (warnings) bubble.appendChild(warnings);
    const sources = renderSources(message.sources);
    if (sources) bubble.appendChild(sources);

    row.appendChild(bubble);
    return row;
  }

  function renderWelcome() {
    const wrapper = document.createElement("div");
    wrapper.className = "welcome";
    const title = document.createElement("h3");
    title.textContent = "Posez une question à vos documents";
    const subtitle = document.createElement("p");
    subtitle.className = "muted";
    subtitle.textContent = "Réponses citées [n] à partir des documents autorisés pour votre rôle. "
      + "Les questions de suivi gardent le contexte de la conversation.";
    const grid = document.createElement("div");
    grid.className = "suggestion-grid";
    SUGGESTIONS.forEach((question) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "suggestion";
      button.textContent = question;
      button.addEventListener("click", () => {
        els.questionInput.value = question;
        resizeTextarea();
        hideError();
        updateControls();
        els.questionInput.focus();
      });
      grid.appendChild(button);
    });
    wrapper.append(title, subtitle, grid);
    return wrapper;
  }

  function renderMessages() {
    els.messages.replaceChildren();
    if (!state.currentMessages.length) {
      els.messages.appendChild(renderWelcome());
      return;
    }
    state.currentMessages.forEach((message) => {
      if (message.pending) {
        els.messages.appendChild(createPendingMessage());
      } else {
        els.messages.appendChild(renderMessage(message));
      }
    });
    scrollToBottom();
  }

  function scrollToBottom() {
    els.messages.scrollTop = els.messages.scrollHeight;
  }

  function clearPendingTimer() {
    if (state.pendingTimer) {
      window.clearInterval(state.pendingTimer);
      state.pendingTimer = null;
    }
  }

  function startPendingTimer() {
    clearPendingTimer();
    state.pendingStarted = Date.now();
    state.pendingTimer = window.setInterval(() => {
      const node = document.querySelector(".pending-text");
      if (!node) return;
      const seconds = Math.round((Date.now() - state.pendingStarted) / 1000);
      node.textContent = `Recherche et rédaction… ${seconds} s (1 à 5 min sur CPU)`;
    }, 1000);
  }

  /* ---------- Envoi d'une question ---------- */

  async function sendQuestion() {
    const question = els.questionInput.value.trim();
    if (!question || state.sending) return;
    hideError();

    state.sending = true;
    updateControls();
    els.questionInput.value = "";
    resizeTextarea();
    updateControls();
    els.charCount.textContent = "0 / 1000";

    if (!state.currentId) {
      try {
        const created = await api("/conversations", { method: "POST", body: {} });
        state.conversations.unshift({ ...created, message_count: 0 });
        state.currentId = created.conversation_id;
        state.currentMessages = [];
        renderConversations();
        renderHeader();
      } catch (error) {
        state.sending = false;
        els.questionInput.value = question;
        resizeTextarea();
        updateControls();
        if (error.status === 401) {
          showLogin("Votre clé API n'est plus valide. Reconnectez-vous.");
          return;
        }
        showError(error.message || "Impossible de créer la conversation.");
        return;
      }
    }

    const conversationId = state.currentId;
    state.currentMessages.push(
      { message_id: "pending-user", role: "user", content: question, pending: true },
      { message_id: "pending-assistant", role: "assistant", pending: true, content: "" },
    );
    renderMessages();
    startPendingTimer();

    try {
      const response = await api(`/conversations/${conversationId}/messages`, {
        method: "POST",
        body: {
          question,
          category: state.category || null,
        },
      });
      state.currentMessages = state.currentMessages.filter((message) => !message.pending);
      state.currentMessages.push(
        { message_id: response.user_message_id, role: "user", content: question },
        {
          message_id: response.message_id,
          role: "assistant",
          content: response.answer,
          sources: response.sources || [],
          warnings: response.warnings || [],
          refused: Boolean(response.refused),
          model: response.model,
          seconds: response.seconds,
          request_id: response.request_id,
        },
      );
      clearPendingTimer();
      renderMessages();
      await refreshConversations();
      scrollToBottom();
    } catch (error) {
      clearPendingTimer();
      state.currentMessages = state.currentMessages.filter((message) => !message.pending);
      renderMessages();
      els.questionInput.value = question;
      resizeTextarea();
      updateControls();
      if (error.status === 401) {
        showLogin("Votre clé API n'est plus valide. Reconnectez-vous.");
        return;
      }
      if (error.status === 403) {
        showError(error.message || "Votre rôle ne permet pas cette recherche.");
      } else if (error.status === 422) {
        showError(`Question refusée : ${error.message}`);
      } else {
        const ref = error.requestId ? ` (référence ${error.requestId})` : "";
        showError((error.message || "La question n'a pas pu être traitée.") + ref + " Votre question est conservée pour réessayer.");
      }
    } finally {
      state.sending = false;
      clearPendingTimer();
      updateControls();
      els.questionInput.focus();
    }
  }

  /* ---------- Mise en page ---------- */

  function resizeTextarea() {
    els.questionInput.style.height = "auto";
    els.questionInput.style.height = `${Math.min(els.questionInput.scrollHeight, 180)}px`;
  }

  function openSidebar() {
    els.sidebar.classList.add("open");
    els.sidebarOverlay.hidden = false;
  }

  function closeSidebar() {
    els.sidebar.classList.remove("open");
    els.sidebarOverlay.hidden = true;
  }

  /* ---------- Événements ---------- */

  els.loginForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const key = els.apiKeyInput.value.trim();
    if (!key) {
      setLoginError("Saisissez votre clé API.");
      els.apiKeyInput.focus();
      return;
    }
    loginWithKey(key, els.rememberKey.checked);
  });

  els.toggleKey.addEventListener("click", () => {
    const hidden = els.apiKeyInput.type === "password";
    els.apiKeyInput.type = hidden ? "text" : "password";
    els.toggleKey.textContent = hidden ? "Masquer" : "Afficher";
  });

  els.logout.addEventListener("click", logout);

  els.newConversation.addEventListener("click", createConversation);
  els.renameConversation.addEventListener("click", renameConversation);
  els.deleteConversation.addEventListener("click", deleteConversation);

  els.categorySelect.addEventListener("change", () => {
    state.category = els.categorySelect.value;
  });

  els.composerForm.addEventListener("submit", (event) => {
    event.preventDefault();
    sendQuestion();
  });

  els.questionInput.addEventListener("input", () => {
    resizeTextarea();
    updateControls();
  });

  els.questionInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!els.sendButton.disabled) els.composerForm.requestSubmit();
    }
  });

  els.messages.addEventListener("click", (event) => {
    const cite = event.target.closest(".cite-btn");
    if (!cite) return;
    const row = cite.closest(".message-row");
    if (!row) return;
    const n = cite.dataset.cite;
    row.querySelectorAll(".source-card.highlight").forEach((node) => node.classList.remove("highlight"));
    const card = row.querySelector(`.source-card[data-source-n="${n}"]`);
    if (!card) return;
    card.classList.add("highlight");
    const details = card.querySelector("details");
    if (details) details.open = true;
    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    card.focus({ preventScroll: true });
  });

  els.toggleSidebar.addEventListener("click", () => {
    if (els.sidebar.classList.contains("open")) closeSidebar();
    else openSidebar();
  });
  els.sidebarOverlay.addEventListener("click", closeSidebar);

  /* ---------- Démarrage ---------- */

  (async function boot() {
    const saved = sessionStorage.getItem(SESSION_KEY) || localStorage.getItem(REMEMBER_KEY);
    if (!saved) {
      showLogin();
      return;
    }
    els.loginView.hidden = true;
    try {
      const me = await api("/auth/me", { key: saved, auth: true });
      state.apiKey = saved;
      state.user = me;
      showApp();
      await loadConversations();
    } catch (error) {
      sessionStorage.removeItem(SESSION_KEY);
      localStorage.removeItem(REMEMBER_KEY);
      showLogin(error.status === 401 ? "Clé API enregistrée invalide ou désactivée. Reconnectez-vous." : error.message);
    }
  })();
})();

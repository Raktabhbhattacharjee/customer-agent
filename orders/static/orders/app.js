// SupportDesk client interactions (progressive enhancement)

(function () {
  // Mobile sidebar toggle
  const menuBtn = document.getElementById("mobile-menu-btn");
  const sidebar = document.getElementById("app-sidebar");
  if (menuBtn && sidebar) {
    menuBtn.addEventListener("click", () => {
      const collapsed = sidebar.classList.toggle("sidebar--collapsed");
      menuBtn.setAttribute("aria-expanded", String(!collapsed));
    });
  }

  // Open native modal dialogs
  document.querySelectorAll("[data-open-dialog]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-open-dialog");
      const dlg = targetId ? document.getElementById(targetId) : null;
      if (dlg && typeof dlg.showModal === "function") {
        dlg.showModal();
      }
    });
  });

  // Fallback light-dismiss for browsers without <dialog closedby="any">
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const isOutside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    document.querySelectorAll('dialog[closedby="any"]').forEach((dialog) => {
      let pressedOutside = false;
      dialog.addEventListener("pointerdown", (e) => {
        pressedOutside = isOutside(e, dialog);
      });
      dialog.addEventListener("pointerup", (e) => {
        if (pressedOutside && isOutside(e, dialog)) dialog.close();
      });
    });
  }

  // Clear dialog returnValue on close
  document.querySelectorAll("dialog").forEach((dialog) => {
    dialog.addEventListener("close", () => {
      dialog.returnValue = "";
    });
  });

  // Command Search shortcut (Cmd+K / Ctrl+K)
  const searchDialog = document.getElementById("command-search-dialog");
  const searchInput = document.getElementById("command-search-input");
  const searchResults = document.getElementById("command-search-results");

  if (searchDialog) {
    document.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (!searchDialog.open) searchDialog.showModal();
      }
    });
  }

  if (searchInput && searchResults) {
    let timer = null;
    const renderGroup = (label, items) => {
      if (!items || !items.length) return null;
      const section = document.createElement("div");
      section.className = "search-results-group";
      const h = document.createElement("p");
      h.className = "search-results-heading";
      h.textContent = label;
      section.appendChild(h);

      const list = document.createElement("div");
      list.className = "card";
      items.forEach((item) => {
        const a = document.createElement("a");
        a.href = item.url;
        a.className = "row-item";
        const main = document.createElement("div");
        main.className = "row-main";
        const title = document.createElement("span");
        title.className = "row-title";
        title.textContent = item.title;
        const sub = document.createElement("span");
        sub.className = "row-sub";
        sub.textContent = item.subtitle;
        main.appendChild(title);
        main.appendChild(sub);

        const meta = document.createElement("span");
        meta.className = "amount";
        meta.textContent = item.meta;

        a.appendChild(main);
        a.appendChild(meta);
        list.appendChild(a);
      });
      section.appendChild(list);
      return section;
    };

    searchInput.addEventListener("input", () => {
      clearTimeout(timer);
      const q = searchInput.value.trim();
      if (!q) {
        searchResults.textContent = "Start typing to search live from PostgreSQL.";
        return;
      }
      timer = setTimeout(async () => {
        try {
          const res = await fetch(`/api/search/?q=${encodeURIComponent(q)}`);
          if (!res.ok) return;
          const data = await res.json();
          searchResults.textContent = "";
          const groups = [
            renderGroup("Orders", data.orders),
            renderGroup("Products", data.products),
            renderGroup("Refund Requests", data.refunds),
          ].filter(Boolean);
          if (!groups.length) {
            const p = document.createElement("p");
            p.className = "empty-state";
            p.textContent = `No results matching "${q}".`;
            searchResults.appendChild(p);
          } else {
            groups.forEach((g) => searchResults.appendChild(g));
          }
        } catch {
          searchResults.textContent = "Search unavailable right now.";
        }
      }, 150);
    });
  }

  // Accessible tabs with arrow keys + hidden="until-found" sync
  document.querySelectorAll("[data-tabs]").forEach((root) => {
    const tabs = Array.from(root.querySelectorAll('[role="tab"]'));
    const panels = Array.from(root.querySelectorAll('[role="tabpanel"]'));

    const selectTab = (selected, moveFocus = false) => {
      tabs.forEach((tab, idx) => {
        const isActive = tab === selected;
        tab.setAttribute("aria-selected", String(isActive));
        tab.tabIndex = isActive ? 0 : -1;
        const panel = panels[idx];
        if (panel) {
          if (isActive) {
            panel.removeAttribute("hidden");
            panel.tabIndex = 0;
          } else {
            panel.hidden = "until-found";
            panel.removeAttribute("tabindex");
          }
        }
      });
      if (moveFocus) selected.focus();
      selected.scrollIntoView({ block: "nearest", inline: "nearest" });
    };

    tabs.forEach((tab, idx) => {
      tab.addEventListener("click", () => selectTab(tab));
      tab.addEventListener("keydown", (e) => {
        let next = null;
        if (e.key === "ArrowRight") next = (idx + 1) % tabs.length;
        else if (e.key === "ArrowLeft") next = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") next = 0;
        else if (e.key === "End") next = tabs.length - 1;
        if (next !== null) {
          e.preventDefault();
          selectTab(tabs[next], true);
        }
      });
    });

    panels.forEach((panel, idx) => {
      panel.addEventListener("beforematch", () => {
        if (tabs[idx]) selectTab(tabs[idx]);
      });
    });
  });

  // Live filter for Agent Chat left list
  const chatFilter = document.getElementById("chat-filter-input");
  if (chatFilter) {
    const filterItems = Array.from(document.querySelectorAll("[data-filter-text]"));
    chatFilter.addEventListener("input", () => {
      const q = chatFilter.value.trim().toLowerCase();
      filterItems.forEach((el) => {
        const hay = (el.getAttribute("data-filter-text") || "").toLowerCase();
        el.hidden = q !== "" && !hay.includes(q);
      });
    });
  }

  // Actionable Agent Chat (shared by / and /chat/)
  const chatForm = document.getElementById("agent-chat-form");
  const chatInput = document.getElementById("agent-chat-input");
  const chatLog = document.getElementById("agent-chat-log");
  const clearBtn = document.getElementById("clear-chat-btn");

  const getCsrfToken = () => {
    const match = document.cookie.match(/(?:^|;\s*)csrftoken=([^;]+)/);
    return match ? decodeURIComponent(match[1]) : "";
  };

  const nowTime = () =>
    new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });

  const makeTicksSvg = () => {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("class", "tick-icon");
    svg.setAttribute("width", "14");
    svg.setAttribute("height", "14");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2.4");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    ["M18 6 7 17l-5-5", "m22 10-7.5 7.5L13 16"].forEach((d) => {
      const p = document.createElementNS(ns, "path");
      p.setAttribute("d", d);
      svg.appendChild(p);
    });
    return svg;
  };

  const updateContextPane = (ctx) => {
    if (!ctx) return;
    const avatar = document.getElementById("ctx-avatar");
    const title = document.getElementById("ctx-title");
    const sub = document.getElementById("ctx-sub");
    const cta = document.getElementById("ctx-cta");
    const rowsEl = document.getElementById("ctx-rows");
    const cancelWrap = document.getElementById("ctx-cancel-wrap");
    const timelineEl = document.getElementById("ctx-timeline");

    if (avatar) {
      avatar.className = `avatar avatar--lg avatar--${ctx.tone || "slate"}`;
      avatar.textContent = ctx.initials || "?";
    }
    if (title) title.textContent = ctx.title || "";
    if (sub) sub.textContent = ctx.subtitle || "";
    if (cta) {
      cta.textContent = ctx.cta_label || "Open";
      cta.href = ctx.cta_url || "#";
    }
    if (rowsEl && Array.isArray(ctx.rows)) {
      rowsEl.textContent = "";
      ctx.rows.forEach((row) => {
        const div = document.createElement("div");
        div.className = "tinted-row";
        const left = document.createElement("span");
        left.className = "tinted-left";
        const icon = document.createElement("span");
        icon.className = `tinted-icon tinted-icon--${row.tone || "slate"}`;
        icon.setAttribute("aria-hidden", "true");
        icon.textContent = "●";
        left.appendChild(icon);
        left.appendChild(document.createTextNode(row.label));

        const val = document.createElement("span");
        val.className = "tinted-val";
        val.textContent = row.value;

        div.appendChild(left);
        div.appendChild(val);
        rowsEl.appendChild(div);
      });
    }
    if (cancelWrap) {
      cancelWrap.textContent = "";
      if (ctx.can_cancel && ctx.order_number) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn--danger-outline btn--sm";
        btn.style.inlineSize = "100%";
        btn.setAttribute("data-chat-prompt", `cancel ${ctx.order_number}`);
        btn.textContent = `Cancel ${ctx.order_number}`;
        cancelWrap.appendChild(btn);
      }
    }
    if (timelineEl && Array.isArray(ctx.timeline)) {
      timelineEl.textContent = "";
      ctx.timeline.forEach((item) => {
        const wrap = document.createElement("div");
        wrap.className = "mini-feed-item";
        const icon = document.createElement("span");
        icon.className = `tinted-icon tinted-icon--${item.tone || "slate"}`;
        icon.setAttribute("aria-hidden", "true");
        icon.textContent = "•";
        const body = document.createElement("div");
        const t = document.createElement("div");
        t.className = "mini-feed-title";
        t.textContent = item.title;
        const s = document.createElement("div");
        s.className = "mini-feed-sub";
        s.textContent = item.sub;
        body.appendChild(t);
        body.appendChild(s);
        wrap.appendChild(icon);
        wrap.appendChild(body);
        timelineEl.appendChild(wrap);
      });
    }
  };

  if (chatForm && chatInput && chatLog) {
    const appendBubble = (role, text, links = [], actions = []) => {
      const ts = nowTime();
      const row = document.createElement("div");
      row.className = `msg-row ${role === "agent" ? "msg-row--in" : "msg-row--out"}`;

      if (role === "agent") {
        const av = document.createElement("span");
        av.className = "avatar avatar--sm avatar--mint";
        av.setAttribute("aria-hidden", "true");
        av.textContent = "CA";
        row.appendChild(av);
      }

      const col = document.createElement("div");
      col.className = "msg-col";

      const bubble = document.createElement("div");
      bubble.className = `bubble ${role === "agent" ? "bubble--mint" : "bubble--gray"}`;

      const head = document.createElement("div");
      head.className = "bubble-head";
      const sender = document.createElement("span");
      sender.className = "bubble-sender";
      sender.textContent = role === "agent" ? "SupportDesk Agent" : "You";
      const time = document.createElement("span");
      time.className = "bubble-time";
      time.textContent = ts;
      if (role === "user") time.appendChild(makeTicksSvg());
      head.appendChild(sender);
      head.appendChild(time);
      bubble.appendChild(head);

      const body = document.createElement("div");
      body.textContent = text;
      bubble.appendChild(body);

      if (links.length || actions.length) {
        const linkRow = document.createElement("div");
        linkRow.className = "bubble-links";
        links.forEach((l) => {
          const a = document.createElement("a");
          a.href = l.url;
          a.className = "attachment-pill";
          a.textContent = l.label;
          linkRow.appendChild(a);
        });
        actions.forEach((act) => {
          const b = document.createElement("button");
          b.type = "button";
          b.className = `attachment-pill ${/cancel/i.test(act.label) ? "attachment-pill--danger" : ""}`;
          b.setAttribute("data-chat-prompt", act.prompt);
          b.textContent = act.label;
          linkRow.appendChild(b);
        });
        bubble.appendChild(linkRow);
      }

      const caption = document.createElement("span");
      caption.className = "bubble-caption";
      caption.textContent = role === "agent" ? `Message Received · ${ts}` : `Message Sent · ${ts}`;

      col.appendChild(bubble);
      col.appendChild(caption);
      row.appendChild(col);
      chatLog.appendChild(row);
      chatLog.scrollTop = chatLog.scrollHeight;
    };

    const sendChatMessage = async (message) => {
      if (!message) return;
      appendBubble("user", message);
      try {
        const res = await fetch("/api/chat/", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRFToken": getCsrfToken(),
          },
          body: JSON.stringify({ message }),
        });
        const data = await res.json();
        appendBubble("agent", data.reply || "No response.", data.links || [], data.actions || []);
        if (data.context) updateContextPane(data.context);
      } catch {
        appendBubble("agent", "Could not reach the support agent right now.");
      }
    };

    chatForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const message = chatInput.value.trim();
      chatInput.value = "";
      await sendChatMessage(message);
    });

    // Event delegation so dynamically rendered action pills (e.g. Cancel ORD-...) work immediately
    document.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-chat-prompt]");
      if (!btn) return;
      const prompt = btn.getAttribute("data-chat-prompt");
      document.querySelectorAll(".conv-row--active").forEach((el) => el.classList.remove("conv-row--active"));
      if (btn.classList.contains("conv-row")) btn.classList.add("conv-row--active");
      sendChatMessage(prompt);
    });

    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        chatLog.textContent = "";
        appendBubble("agent", "Chat cleared. Ask about your order, arrival timeline, account data, or say 'cancel' to cancel an active order.");
      });
    }
  }
})();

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

  // Clear dialog returnValue on close to avoid stale values across opens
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
        searchResults.textContent = "Type an order ID, customer email, product SKU, or refund ticket number.";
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
      if (moveFocus) {
        selected.focus();
      }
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

  // Live Customer Agent lookup chat widget
  const chatForm = document.getElementById("agent-chat-form");
  const chatInput = document.getElementById("agent-chat-input");
  const chatLog = document.getElementById("agent-chat-log");

  const getCsrfToken = () => {
    const match = document.cookie.match(/(?:^|;\s*)csrftoken=([^;]+)/);
    return match ? decodeURIComponent(match[1]) : "";
  };

  if (chatForm && chatInput && chatLog) {
    const appendBubble = (role, text, links = []) => {
      const wrap = document.createElement("div");
      wrap.className = `bubble-wrap bubble-wrap--${role}`;
      const bubble = document.createElement("div");
      bubble.className = `bubble ${role === "agent" ? "bubble--mint" : "bubble--gray"}`;
      bubble.textContent = text;

      if (links.length) {
        const linkRow = document.createElement("div");
        linkRow.className = "bubble-links";
        links.forEach((l) => {
          const a = document.createElement("a");
          a.href = l.url;
          a.className = "attachment-pill";
          a.textContent = l.label;
          linkRow.appendChild(a);
        });
        bubble.appendChild(linkRow);
      }

      const meta = document.createElement("span");
      meta.className = "bubble-meta";
      meta.textContent = role === "agent" ? "SupportDesk · PostgreSQL" : "You";

      wrap.appendChild(bubble);
      wrap.appendChild(meta);
      chatLog.appendChild(wrap);
      chatLog.scrollTop = chatLog.scrollHeight;
    };

    chatForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const message = chatInput.value.trim();
      if (!message) return;
      appendBubble("user", message);
      chatInput.value = "";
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
        appendBubble("agent", data.reply || "No response.", data.links || []);
      } catch {
        appendBubble("agent", "Could not reach the lookup endpoint right now.");
      }
    });
  }
})();

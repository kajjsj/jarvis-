let pyBridge = null;
let searchOpen = false;
let activeHistorySessionId = "";

function initBridge() {
    if (typeof QWebChannel !== "undefined" && typeof qt !== "undefined") {
        new QWebChannel(qt.webChannelTransport, function(channel) {
            pyBridge = channel.objects.pyBridge;
            runChatSearch("");
            attachDOMListeners();
        });
    } else {
        // Fallback if QWebChannel is not available (e.g. testing in a standard browser)
        attachDOMListeners();
    }
}

let sidebarExpanded = true;

function attachDOMListeners() {
    const newChatBtn = document.getElementById('newChatBtn');
    if (newChatBtn) {
        newChatBtn.addEventListener('click', () => {
            if (pyBridge && typeof pyBridge.newChat === "function") {
                pyBridge.newChat();
            }
        });
    }

    const sidebarToggleBtn = document.getElementById('sidebarToggleBtn');
    if (sidebarToggleBtn) {
        sidebarToggleBtn.addEventListener('click', () => {
            sidebarExpanded = !sidebarExpanded;
            document.body.classList.toggle('sidebar-collapsed', !sidebarExpanded);
            if (pyBridge && typeof pyBridge.setSidebarExpanded === 'function') {
                pyBridge.setSidebarExpanded(sidebarExpanded);
            }
        });
    }

    const searchToggleBtn = document.getElementById('searchToggleBtn');
    const searchPanel = document.getElementById('chatSearchPanel');
    const searchInput = document.getElementById('chatSearchInput');
    if (searchToggleBtn && searchPanel) {
        searchToggleBtn.addEventListener('click', () => {
            searchOpen = !searchOpen;
            searchToggleBtn.classList.toggle('active', searchOpen);
            searchPanel.style.display = searchOpen ? 'flex' : 'none';
            if (searchOpen && searchInput) {
                searchInput.focus();
                runChatSearch(searchInput.value || "");
            } else {
                runChatSearch("");
            }
        });
    }

    if (searchInput) {
        searchInput.addEventListener('input', () => {
            runChatSearch(searchInput.value || "");
        });
    }

    document.querySelectorAll('.screen-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const screenIdx = parseInt(btn.getAttribute('data-screen'), 10);
            if (pyBridge && typeof pyBridge.changeScreen === 'function') {
                pyBridge.changeScreen(screenIdx);
            }
        });
    });

    document.querySelectorAll('[data-flyout]').forEach(btn => {
        btn.addEventListener('click', () => {
            if (pyBridge && typeof pyBridge.toggleModelsFlyout === 'function') {
                pyBridge.toggleModelsFlyout();
            }
        });
    });

    const modelsBackBtn = document.getElementById('modelsBackBtn');
    if (modelsBackBtn) {
        modelsBackBtn.addEventListener('click', hideModelsDrilldown);
    }

    const modelsSearchInput = document.getElementById('modelsSearchInput');
    if (modelsSearchInput) {
        modelsSearchInput.addEventListener('input', () => {
            runModelsSearch(modelsSearchInput.value || "");
        });
    }
}

function showModelsDrilldown() {
    const body = document.getElementById('sidebarBody');
    if (body) body.classList.add('drilldown-active');
    if (pyBridge && typeof pyBridge.searchModels === 'function') {
        runModelsSearch((document.getElementById('modelsSearchInput') || {}).value || "");
    }
}

function hideModelsDrilldown() {
    const body = document.getElementById('sidebarBody');
    if (body) body.classList.remove('drilldown-active');
}

function runModelsSearch(query) {
    if (pyBridge && typeof pyBridge.searchModels === 'function') {
        pyBridge.searchModels(query || "");
    }
}

function renderModelsList(resultsJson) {
    const listEl = document.getElementById("modelsDrilldownList");
    if (!listEl) return;
    const items = parseResultsPayload(resultsJson);
    listEl.innerHTML = "";
    if (!items.length) {
        const empty = document.createElement("div");
        empty.className = "history-chat-snippet";
        empty.style.padding = "6px 10px";
        empty.textContent = 'No models yet. Say "build me a cabin".';
        listEl.appendChild(empty);
        return;
    }
    items.forEach((item) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "history-chat-item model-history-item" + (item.active ? " active" : "");

        if (item.thumbnail) {
            const img = document.createElement("img");
            img.className = "model-history-thumb";
            img.src = item.thumbnail;
            img.onerror = () => img.remove();
            btn.appendChild(img);
        }

        const title = document.createElement("span");
        title.className = "history-chat-title";
        title.textContent = item.title || item.id || "Model";

        const snip = document.createElement("span");
        snip.className = "history-chat-snippet";
        const bits = [];
        if (item.snippet) bits.push(item.snippet);
        if (item.when) bits.push(item.when);
        snip.textContent = bits.join("  ·  ");

        btn.appendChild(title);
        if (bits.length) btn.appendChild(snip);

        btn.onclick = () => {
            document.querySelectorAll(".model-history-item").forEach((el) => el.classList.remove("active"));
            btn.classList.add("active");
            if (pyBridge && typeof pyBridge.openHistoryModel === "function") {
                pyBridge.openHistoryModel(String(item.id || ""));
            }
        };
        listEl.appendChild(btn);
    });
}

function runChatSearch(query) {
    if (pyBridge && typeof pyBridge.searchChats === "function") {
        pyBridge.searchChats(query || "");
    }
}

function parseResultsPayload(resultsJson) {
    if (Array.isArray(resultsJson)) return resultsJson;
    if (typeof resultsJson === "string") {
        try {
            const parsed = JSON.parse(resultsJson || "[]");
            return Array.isArray(parsed) ? parsed : [];
        } catch (_) {
            return [];
        }
    }
    return [];
}

function renderSearchResults(resultsJson) {
    const resultsEl = document.getElementById("chatSearchResults");
    if (!resultsEl) return;
    const items = parseResultsPayload(resultsJson);
    resultsEl.innerHTML = "";
    if (!items.length) {
        const empty = document.createElement("div");
        empty.className = "search-result-snippet";
        empty.style.padding = "4px 6px";
        empty.textContent = "No matching chats.";
        resultsEl.appendChild(empty);
        return;
    }
    items.forEach((item) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "search-result-item";
        btn.textContent = item.title || item.session_id || "Chat session";
        if (item.snippet) {
            const snip = document.createElement("span");
            snip.className = "search-result-snippet";
            snip.textContent = item.snippet;
            btn.appendChild(snip);
        }
        btn.onclick = () => {
            activeHistorySessionId = String(item.session_id || "");
            if (pyBridge && typeof pyBridge.openHistoryChat === "function") {
                pyBridge.openHistoryChat(activeHistorySessionId, String(item.transcript || ""));
            }
        };
        resultsEl.appendChild(btn);
    });
}

function buildHistoryItemButton(item, activeId) {
    const sid = String(item.session_id || "");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-chat-item" + (sid && sid === activeId ? " active" : "");

    const title = document.createElement("span");
    title.className = "history-chat-title";
    title.textContent = item.title || sid || "Chat session";

    const snip = document.createElement("span");
    snip.className = "history-chat-snippet";
    snip.textContent = item.snippet || "";

    btn.appendChild(title);
    if (item.snippet) btn.appendChild(snip);

    btn.onclick = () => {
        activeHistorySessionId = sid;
        document.querySelectorAll(".history-chat-item").forEach((el) => el.classList.remove("active"));
        btn.classList.add("active");
        if (pyBridge && typeof pyBridge.openHistoryChat === "function") {
            pyBridge.openHistoryChat(sid, String(item.transcript || ""));
        }
    };
    return btn;
}

function renderHistoryList(resultsJson) {
    const listEl = document.getElementById("chatHistoryList");
    const items = parseResultsPayload(resultsJson);
    if (listEl) {
        listEl.innerHTML = "";
        if (!items.length) {
            const empty = document.createElement("div");
            empty.className = "history-chat-snippet";
            empty.style.padding = "6px 10px";
            empty.textContent = "No previous chats yet.";
            listEl.appendChild(empty);
        } else {
            items.forEach((item) => listEl.appendChild(buildHistoryItemButton(item, activeHistorySessionId)));
        }
    }
    if (searchOpen) {
        renderSearchResults(items);
    }
}

// Initialize bridge when DOM is ready or immediately if already loaded
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initBridge);
} else {
    initBridge();
}
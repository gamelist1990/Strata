/* Strata Studio UI v2.1 — Quick Prompts, Clean 1-5 Shortcuts, Bidirectional Mode Sync, Touch Experts */
(function () {
  "use strict";

  // 1. Quick-start prompt chips
  function wireQuickPrompts() {
    document.querySelectorAll(".st-quick-chip[data-prompt]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const ta = document.getElementById("input");
        if (!ta) return;
        ta.value = btn.getAttribute("data-prompt") || "";
        ta.dispatchEvent(new Event("input", { bubbles: true }));
        ta.focus();
      });
    });
  }

  // 2. Consistent 1-5 tab shortcuts — deferred click prevents key leak into Chat textarea!
  function isEditable(el) {
    if (!el) return false;
    const tag = (el.tagName || "").toLowerCase();
    return tag === "input" || tag === "textarea" || tag === "select" || el.isContentEditable;
  }

  function wireNumberShortcuts() {
    const map = {
      "1": "tab-btn-chat",
      "2": "tab-btn-monitor",
      "3": "tab-btn-experts",
      "4": "tab-btn-eval",
      "5": "tab-btn-about",
    };
    document.addEventListener("keydown", (e) => {
      if (e.isComposing || e.keyCode === 229) return;
      if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return;
      if (isEditable(document.activeElement)) return;
      const modalOpen = Array.from(document.querySelectorAll(".st-modal-backdrop")).some((m) => !m.hidden);
      if (modalOpen) return;
      const id = map[e.key];
      if (!id) return;
      const btn = document.getElementById(id);
      if (btn && !btn.hidden) {
        e.preventDefault();
        e.stopImmediatePropagation();
        setTimeout(() => btn.click(), 0);
      }
    }, true);
  }

  // 3. Bidirectional Mode Preset Sync between Header Popover (.ms-panel) and Chat Settings Drawer (#ms-preset-group)
  let syncingPreset = false;

  function applyPresetVisual(activePresetId) {
    if (!activePresetId) return;
    document.querySelectorAll("#ms-preset-group [data-preset], .ms-panel [data-preset]").forEach((el) => {
      const match = el.getAttribute("data-preset") === activePresetId;
      el.classList.toggle("is-active", match);
      el.setAttribute("aria-pressed", match ? "true" : "false");
    });
  }

  function inferActivePresetFromHeader() {
    const activeCard = document.querySelector(".ms-panel [data-preset].is-active, .ms-panel [data-preset][aria-pressed='true']");
    if (activeCard) return activeCard.getAttribute("data-preset");
    const pill = document.querySelector(".ms-trigger__preset");
    if (!pill) return null;
    const txt = (pill.textContent || "").trim();
    if (txt.includes("高速") || txt.toLowerCase().includes("fast")) return "fast";
    if (txt.includes("標準") || txt.toLowerCase().includes("balanced")) return "balanced";
    if (txt.includes("じっくり") || txt.includes("深") || txt.toLowerCase().includes("deep")) return "deep";
    return null;
  }

  function wirePresetSync() {
    document.addEventListener("click", (e) => {
      if (syncingPreset) return;
      const btn = e.target && e.target.closest("[data-preset]");
      if (!btn) return;
      const pid = btn.getAttribute("data-preset");
      if (!pid) return;

      const inDrawer = !!btn.closest("#ms-preset-group");
      if (inDrawer) {
        // Forward drawer click to header popover's preset button so header pill & backend state stay 100% synced
        const headerCard = document.querySelector(`.ms-panel [data-preset="${CSS.escape(pid)}"]`);
        if (headerCard && headerCard !== btn) {
          syncingPreset = true;
          try { headerCard.click(); } finally { setTimeout(() => { syncingPreset = false; }, 60); }
        }
      }
      setTimeout(() => applyPresetVisual(pid), 50);
    }, true);

    const syncInit = () => {
      const pid = inferActivePresetFromHeader();
      if (pid) applyPresetVisual(pid);
    };

    const pill = document.querySelector(".ms-trigger__preset");
    if (pill && typeof MutationObserver !== "undefined") {
      new MutationObserver(syncInit).observe(pill, { childList: true, characterData: true, subtree: true });
    }
    setTimeout(syncInit, 500);
    setTimeout(syncInit, 1500);
  }

  // 4. Touch / Tap inspection on Experts Heatmap canvas
  function wireExpertsTouch() {
    const canvas = document.getElementById("experts-grid");
    if (!canvas) return;
    const forwardPointer = (ev) => {
      const touch = ev.touches && ev.touches[0];
      if (!touch) return;
      canvas.dispatchEvent(new MouseEvent("mousemove", {
        clientX: touch.clientX,
        clientY: touch.clientY,
        bubbles: true,
      }));
    };
    canvas.addEventListener("touchstart", forwardPointer, { passive: true });
    canvas.addEventListener("touchmove", forwardPointer, { passive: true });
  }

  // 5. Add subtle mobile swipe hint above scrollable tables
  function addMobileScrollHints() {
    document.querySelectorAll(".req-card table, #view-eval table").forEach((tbl) => {
      const parent = tbl.parentElement;
      if (!parent || parent.dataset.v2Hinted) return;
      parent.dataset.v2Hinted = "1";
      parent.classList.add("req-table-wrap");
      const hint = document.createElement("div");
      hint.className = "st-scroll-hint";
      hint.textContent = "← 横スクロールで表全体を表示 →";
      parent.parentElement && parent.parentElement.insertBefore(hint, parent);
    });
  }

  function boot() {
    wireQuickPrompts();
    wireNumberShortcuts();
    wirePresetSync();
    wireExpertsTouch();
    addMobileScrollHints();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();

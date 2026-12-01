    const $ = (id) => document.getElementById(id);
    let currentPersona = "";
    let pollTimer = null;

    function toast(msg) {
      const el = $("toast");
      el.textContent = msg;
      el.classList.add("show");
      setTimeout(() => el.classList.remove("show"), 2600);
    }

    function escapeHtml(s) {
      return String(s ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;");
    }

    async function api(url, opts = {}) {
      const res = await fetch(url, {
        headers: { "Content-Type": "application/json" },
        ...opts,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      return data;
    }

    async function loadSettings() {
      const s = await api("/api/settings");
      $("apiDot").className = s.has_api_key ? "dot ok" : "dot";
      $("inpBaseUrl").value = s.base_url || "https://api.deepseek.com/v1";
      $("inpModel").value = s.model || "deepseek-chat";
      $("inpApiKey").placeholder = s.has_api_key ? `已配置 (${s.api_key_masked})` : "sk-...";
    }

    async function loadPersonas(selectId) {
      const { personas } = await api("/api/personas");
      const sel = $("personaSelect");
      sel.innerHTML = "";
      if (!personas.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "暂无人物（请点击新建）";
        sel.appendChild(opt);
        currentPersona = "";
        return;
      }
      personas.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p;
        opt.textContent = p;
        sel.appendChild(opt);
      });
      currentPersona = selectId && personas.includes(selectId) ? selectId : personas[0];
      sel.value = currentPersona;
      await refreshAll();
    }

    async function refreshAll() {
      if (!currentPersona) return;
      const ov = await api(`/api/overview?persona=${encodeURIComponent(currentPersona)}`);
      $("statRaw").textContent = ov.counts.raw.toLocaleString();
      $("statCleaned").textContent = ov.counts.cleaned.toLocaleString();
      $("statMicro").textContent = ov.counts.micro_reactions.toLocaleString();
      $("statCards").textContent = ov.counts.memory_cards.toLocaleString();
      $("statSplits").textContent = ov.split_summary
        ? `mem ${ov.split_summary.memory_pool} / train ${ov.split_summary.train_pool} / holdout ${ov.split_summary.holdout_pool}`
        : "尚未切分";
      $("statEval").textContent = `train ${ov.counts.train_eval} / holdout ${ov.counts.holdout_eval}`;

      // Micro reactions summary
      if (ov.micro_summary) {
        const phrases = (ov.micro_summary.top_phrases || [])
          .slice(0, 14)
          .map(([w, c]) => `<span class="tag blue">${escapeHtml(w)} (${c})</span>`)
          .join("");
        const emojis = (ov.micro_summary.top_emojis_and_symbols || [])
          .slice(0, 10)
          .map(([w, c]) => `<span class="tag amber">${escapeHtml(w)} (${c})</span>`)
          .join("");
        $("microTags").innerHTML = `
          <div style="margin-bottom:8px;font-size:12px;color:var(--muted)">
            共 ${ov.micro_summary.total_micro_reactions} 条（带上下文可测 ${ov.micro_summary.with_context_for_eval} 条 / 风格统计 ${ov.micro_summary.without_context_for_style} 条）
          </div>
          <div style="margin-bottom:6px">${phrases}</div>
          <div>${emojis}</div>
        `;
      } else {
        $("microTags").textContent = "暂无统计，请先运行 clean。";
      }

      await Promise.all([loadCorpus(), loadAssets(), loadYaml()]);
    }

    async function loadCorpus() {
      if (!currentPersona) return;
      const kind = $("corpusKind").value;
      const q = $("corpusQuery").value;
      const { items } = await api(
        `/api/records?persona=${encodeURIComponent(currentPersona)}&kind=${encodeURIComponent(kind)}&q=${encodeURIComponent(q)}&limit=30`
      );
      if (!items.length) {
        $("corpusList").innerHTML = `<div style="color:var(--muted);font-size:13px">暂无记录</div>`;
        return;
      }
      $("corpusList").innerHTML = items
        .map(
          (it) => `
        <div class="record-item">
          <div class="record-meta">
            <span class="tag blue">${escapeHtml(it.event_date || "无日期")}</span>
            <span>来源: ${escapeHtml(it.source_id || "")}</span>
            <span>分组: ${escapeHtml(it.event_group || "")}</span>
            ${it.word_count != null ? `<span>${it.word_count} 词</span>` : ""}
          </div>
          <div class="record-text">${escapeHtml(it.text || "")}</div>
        </div>`
        )
        .join("");
    }

    async function loadAssets() {
      if (!currentPersona) return;
      const bde = await api(`/api/bde-prompt?persona=${encodeURIComponent(currentPersona)}`);
      $("bdePromptBox").textContent = bde.exists ? bde.content : "尚未生成，请先运行 extract 与 export。";

      const cardsRes = await api(`/api/records?persona=${encodeURIComponent(currentPersona)}&kind=cards&limit=40`);
      if (!cardsRes.items.length) {
        $("cardsList").innerHTML = `<div style="color:var(--muted);font-size:13px">尚未抽取情景记忆卡片。</div>`;
      } else {
        $("cardsList").innerHTML = cardsRes.items
          .map(
            (c) => `
          <div class="record-item">
            <div class="record-meta">
              <span class="tag green">${escapeHtml(c.event_date)}</span>
              ${(c.topic || []).map((t) => `<span class="tag blue">${escapeHtml(t)}</span>`).join("")}
              <span>出处: ${escapeHtml(c.source)}</span>
            </div>
            <div style="font-size:13.5px;font-weight:500">${escapeHtml(c.stance_summary)}</div>
            <div class="evidence-quote">“${escapeHtml(c.evidence)}”</div>
          </div>`
          )
          .join("");
      }

      const evalKind = $("evalKind").value;
      const evalRes = await api(`/api/records?persona=${encodeURIComponent(currentPersona)}&kind=${evalKind}&limit=40`);
      if (!evalRes.items.length) {
        $("evalList").innerHTML = `<div style="color:var(--muted);font-size:13px">尚未抽取评测题。</div>`;
      } else {
        $("evalList").innerHTML = evalRes.items
          .map(
            (it) => `
          <div class="record-item">
            <div class="record-meta">
              <span class="tag ${it.is_boundary_negative ? "amber" : "blue"}">
                ${it.is_boundary_negative ? "知识边界拒答负样本" : "真实问答"}
              </span>
              <span>日期: ${escapeHtml(it.event_date || "N/A")}</span>
              <span>维度: ${escapeHtml((it.rubric_focus || []).join(", "))}</span>
            </div>
            <div style="font-weight:600;margin-bottom:6px">Q: ${escapeHtml(it.question)}</div>
            <div style="font-size:13px;color:#374151">A (真实立场): ${escapeHtml(it.ground_truth)}</div>
          </div>`
          )
          .join("");
      }
    }

    async function loadYaml() {
      if (!currentPersona) return;
      try {
        const res = await api(`/api/persona-yaml?persona=${encodeURIComponent(currentPersona)}`);
        $("yamlEditor").value = res.yaml;
      } catch (e) {
        $("yamlEditor").value = "";
      }
    }

    async function pollTask() {
      const t = await api("/api/task");
      const box = $("logBox");
      if (t.logs && t.logs.length) {
        box.textContent = t.logs.join("\n");
        box.scrollTop = box.scrollHeight;
      }
      const badge = $("taskStatusBadge");
      badge.textContent = t.running ? `运行中: ${t.action}` : t.status === "done" ? "已完成" : t.status === "error" ? "出错" : "空闲";
      badge.className = "tag " + (t.running ? "blue" : t.status === "done" ? "green" : t.status === "error" ? "amber" : "");
      document.querySelectorAll(".run-btn").forEach((b) => (b.disabled = t.running));

      if (!t.running && pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
        await refreshAll();
        toast(t.status === "done" ? "任务执行完成" : "任务执行出错，请看日志");
      }
    }

    async function triggerRun(action) {
      if (!currentPersona) return toast("请先选择或新建人物");
      const payload = { action, persona: currentPersona };
      if (action === "extract") {
        payload.stage = $("extractStage").value;
        payload.max_docs = $("extractMaxDocs").value || null;
        payload.max_chunks = $("extractMaxChunks").value || null;
      } else if (action === "export") {
        payload.dsh_memories_dir = $("exportDshDir").value.trim();
      }
      try {
        await api("/api/run", { method: "POST", body: JSON.stringify(payload) });
        if (!pollTimer) pollTimer = setInterval(pollTask, 1000);
        await pollTask();
      } catch (e) {
        toast(e.message);
      }
    }

    // Event bindings
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
        btn.classList.add("active");
        $(`view-${btn.dataset.view}`).classList.add("active");
      });
    });

    document.querySelectorAll(".run-btn").forEach((btn) => {
      btn.addEventListener("click", () => triggerRun(btn.dataset.action));
    });

    $("personaSelect").addEventListener("change", (e) => {
      currentPersona = e.target.value;
      refreshAll();
    });
    $("btnRefresh").addEventListener("click", refreshAll);
    $("btnSearchCorpus").addEventListener("click", loadCorpus);
    $("corpusKind").addEventListener("change", loadCorpus);
    $("evalKind").addEventListener("change", loadAssets);

    $("btnCopyBde").addEventListener("click", async () => {
      await navigator.clipboard.writeText($("bdePromptBox").textContent);
      toast("已复制 BDES System Prompt");
    });

    $("btnSaveYaml").addEventListener("click", async () => {
      try {
        await api("/api/persona-yaml", {
          method: "POST",
          body: JSON.stringify({ persona: currentPersona, yaml: $("yamlEditor").value }),
        });
        toast("YAML 保存并校验通过");
      } catch (e) {
        toast(e.message);
      }
    });

    $("btnNewPersona").addEventListener("click", async () => {
      const pid = prompt("输入新人物英文 ID（小写字母/数字/短横线，如 steve-jobs）：");
      if (!pid) return;
      try {
        const res = await api("/api/personas/create", {
          method: "POST",
          body: JSON.stringify({ persona_id: pid.trim() }),
        });
        toast(`已创建人物 ${res.created}`);
        await loadPersonas(res.created);
      } catch (e) {
        toast(e.message);
      }
    });

    $("btnSettings").addEventListener("click", () => $("settingsModal").classList.add("open"));
    $("btnCloseSettings").addEventListener("click", () => $("settingsModal").classList.remove("open"));
    $("btnSaveSettings").addEventListener("click", async () => {
      try {
        await api("/api/settings", {
          method: "POST",
          body: JSON.stringify({
            api_key: $("inpApiKey").value,
            base_url: $("inpBaseUrl").value,
            model: $("inpModel").value,
          }),
        });
        $("inpApiKey").value = "";
        $("settingsModal").classList.remove("open");
        await loadSettings();
        toast("API 配置已保存到本地 .env");
      } catch (e) {
        toast(e.message);
      }
    });

    (async () => {
      await loadSettings();
      await loadPersonas();
      await pollTask();
    })();

"use strict";

(() => {
  const stageNames = {
    queued: "工作台已接收请求", sent: "正在请求 DeepSeek", connected: "DeepSeek 已响应",
    thinking: "已收到推理阶段数据", content: "正在接收回答",
    succeeded: "已完成", failed: "失败", interrupted: "已中断"
  };
  const statuses = {active: "进行中", succeeded: "已完成", failed: "失败", interrupted: "已中断"};
  const panel = node("dialog", "ai-activity");
  panel.id = "ai-log-dialog";
  panel.setAttribute("aria-labelledby", "ai-log-title");
  panel.innerHTML = `
    <div class="dialog-head">
      <span class="icon-tile"><svg class="icon"><use href="#i-clock"/></svg></span>
      <div><h2 id="ai-log-title">消息与日志</h2><p>DeepSeek API</p></div>
      <button type="button" id="ai-log-close" class="icon-btn dismiss" aria-label="关闭消息与日志"><svg class="icon"><use href="#i-close"/></svg></button>
    </div>
    <div class="ai-activity-tools">
      <div class="tabs"><button type="button" id="ai-tab-log" class="tab on" aria-pressed="true">请求日志</button>
      <button type="button" id="ai-tab-messages" class="tab" aria-pressed="false">本页消息</button></div>
      <button type="button" id="ai-log-refresh" class="btn soft">刷新</button>
    </div>
    <div id="ai-log-notice" class="ai-log-notice" role="status" hidden></div>
    <div id="ai-log-layout"><div id="ai-log-list" aria-label="最近请求"></div>
      <div id="ai-log-details" aria-label="请求详情"></div></div>
    <div id="ai-page-messages" hidden></div>`;
  document.body.append(panel);
  const chatTools = node("div", "ai-chat-tools");
  const live = node("span", "ai-chat-status", "等待发送");
  live.id = "ai-chat-status";
  live.setAttribute("role", "status");
  const logButton = node("button", "source-btn", "查看请求日志");
  logButton.type = "button";
  logButton.id = "ai-chat-log";
  chatTools.append(live, logButton);
  $("chat-thread").before(chatTools);

  const messagePane = $("ai-page-messages");
  const dateFmt = new Intl.DateTimeFormat("zh-CN", {month:"2-digit", day:"2-digit", hour:"2-digit", minute:"2-digit", second:"2-digit", hour12:false});
  const clockFmt = new Intl.DateTimeFormat("zh-CN", {hour:"2-digit", minute:"2-digit", second:"2-digit", hour12:false});
  let requests = [], selectedId = "", chatId = "", logTab = true, followLatest = true, poll = null, fetchSerial = 0;
  let dirtyMessages = false;

  function time(value, formatter = dateFmt) {
    const dt = new Date(value);
    return value && Number.isFinite(dt.getTime()) ? formatter.format(dt) : "—";
  }
  function duration(ms) {
    if (!Number.isFinite(ms) || ms < 0) return "—";
    if (ms < 1000) return Math.round(ms) + " 毫秒";
    if (ms < 60000) return (ms / 1000).toFixed(1) + " 秒";
    return Math.floor(ms / 60000) + " 分 " + Math.floor(ms % 60000 / 1000) + " 秒";
  }
  function stage(value) { return stageNames[value] || "处理中"; }
  function kind(r) { return ({test:"连接测试", plan:"分步计划", identify:"识别 INPUT", input_draft:"编写 INPUT", workflow_draft:"编排工作流"})[r.kind] || "对话请求"; }
  function count(n) { return Number.isFinite(n) && n >= 0; }

  function details(row) {
    const view = $("ai-log-details");
    view.replaceChildren();
    if (!row) {
      view.append(node("p", "ai-empty", "在助手中发送消息或测试连接后，阶段和耗时会显示在这里。"));
      return;
    }
    const head = node("div", "ai-detail-head");
    head.append(node("h3", "", kind(row)), node("span", "ai-badge " + row.status, statuses[row.status] || "未知"));
    const metadata = [row.model, "开始于 " + time(row.started_at), "耗时 " + duration(row.elapsed_ms)].filter(Boolean);
    view.append(head, node("p", "ai-meta", metadata.join(" · ")));
    if (row.error) {
      const prefix = row.http_status ? "HTTP " + row.http_status + " · " : "";
      view.append(node("p", "ai-request-error", prefix + row.error));
    }
    if (row.finish_reason === "length") view.append(node("p", "ai-meta", "已达到输出长度上限，回答可能不完整。"));
    const timeline = node("ol", "ai-timeline");
    for (const ev of row.events || []) {
      const li = node("li");
      li.append(node("span", "", stage(ev.stage)), node("time", "", time(ev.at, clockFmt)), node("small", "", "+" + duration(ev.elapsed_ms)));
      timeline.append(li);
    }
    view.append(timeline);
    const metrics = [];
    if (row.kind === "test" && count(row.model_count)) metrics.push("可用模型 " + row.model_count + " 个");
    if (row.kind === "chat" && count(row.chars)) metrics.push("回答 " + row.chars + " 字符");
    if (count(row.usage?.prompt_tokens)) metrics.push("输入 " + row.usage.prompt_tokens + " tokens");
    if (count(row.usage?.completion_tokens)) metrics.push("输出 " + row.usage.completion_tokens + " tokens");
    if (metrics.length) view.append(node("p", "ai-meta", metrics.join(" · ")));
    view.append(node("p", "ai-request-id", "请求 ID　" + row.id));
  }

  function renderRequests() {
    const list = $("ai-log-list");
    if (followLatest || !requests.some(r => r.id === selectedId)) selectedId = requests[0]?.id || "";
    const focused = document.activeElement?.closest("[data-request]");
    const regainFocus = focused && list.contains(focused) ? focused.dataset.request : "";
    list.replaceChildren();
    if (!requests.length) list.append(node("p", "ai-empty", "暂无 DeepSeek 请求"));
    for (const r of requests) {
      const b = node("button", "ai-log-row");
      b.type = "button";
      b.dataset.request = r.id;
      b.setAttribute("aria-pressed", String(r.id === selectedId));
      const meta = [time(r.started_at), statuses[r.status] || "未知"];
      b.append(node("strong", "", kind(r)), node("small", "", meta.join(" · ")));
      if (r.model) b.title = r.model;
      b.addEventListener("click", () => { followLatest = false; selectedId = r.id; renderRequests(); });
      list.append(b);
      if (r.id === regainFocus) b.focus({preventScroll:true});
    }
    details(requests.find(r => r.id === selectedId));
  }
  async function refresh() {
    if (!panel.open || !logTab || document.hidden) return;
    const n = ++fetchSerial;
    clearTimeout(poll);
    try {
      const data = await api("/api/deepseek/activity");
      if (n !== fetchSerial || !panel.open || !logTab) return;
      requests = data.requests || [];
      $("ai-log-notice").hidden = true;
      renderRequests();
    } catch (e) {
      if (n !== fetchSerial || !panel.open || !logTab) return;
      $("ai-log-notice").textContent = "日志读取失败：" + e.message;
      $("ai-log-notice").hidden = false;
    } finally {
      if (n === fetchSerial && panel.open && logTab && !document.hidden)
        poll = setTimeout(refresh, requests.some(r => r.status === "active") ? 1000 : 3500);
    }
  }

  function renderMessages() {
    dirtyMessages = false;
    if (!panel.open || logTab) return;
    const bottom = messagePane.scrollHeight - messagePane.scrollTop - messagePane.clientHeight < 32;
    const rows = $("chat-thread").querySelectorAll(".chat-msg");
    messagePane.replaceChildren(node("p", "ai-meta", "消息正文仅在当前页面显示，刷新后仍可查看请求日志。"));
    if (!rows.length) messagePane.append(node("p", "ai-empty", "本页尚未发送消息。"));
    for (const row of rows) {
      const copy = row.cloneNode(true);
      copy.removeAttribute("id");
      copy.querySelectorAll("button").forEach(button => button.remove());
      messagePane.append(copy);
    }
    if (bottom) messagePane.scrollTop = messagePane.scrollHeight;
  }
  function messagesChanged() {
    if (!logTab && panel.open && !dirtyMessages) {
      dirtyMessages = true;
      requestAnimationFrame(renderMessages);
    }
  }
  function selectTab(log) {
    logTab = log;
    clearTimeout(poll);
    fetchSerial++;
    for (const [id, active] of [["ai-tab-log", log], ["ai-tab-messages", !log]]) {
      $(id).classList.toggle("on", active);
      $(id).setAttribute("aria-pressed", String(active));
    }
    $("ai-log-layout").hidden = !log;
    $("ai-log-refresh").hidden = !log;
    $("ai-log-notice").hidden = true;
    messagePane.hidden = log;
    if (log) refresh(); else renderMessages();
  }
  function openLog(id) {
    selectedId = id || "";
    followLatest = !id;
    if (!panel.open) panel.showModal();
    selectTab(true);
  }
  $("open-ai-log").addEventListener("click", () => openLog());
  logButton.addEventListener("click", () => openLog(chatId));
  $("ai-tab-log").addEventListener("click", () => selectTab(true));
  $("ai-tab-messages").addEventListener("click", () => selectTab(false));
  $("ai-log-refresh").addEventListener("click", refresh);
  $("ai-log-close").addEventListener("click", () => panel.close());
  panel.addEventListener("close", () => { fetchSerial++; clearTimeout(poll); });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) clearTimeout(poll); else if (panel.open && logTab) refresh();
  });

  async function stream(body, consume) {
    const response = await fetch("/api/deepseek/stream", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw Error(data.error || "工作台返回 HTTP " + response.status);
    }
    if (!response.body) throw Error("浏览器没有收到响应流。");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "", complete = false;
    const line = value => {
      if (!value.trim()) return;
      let frame;
      try { frame = JSON.parse(value); } catch { throw Error("工作台返回了无效的数据帧，请查看请求日志。"); }
      if (frame.type === "error") {
        if (frame.id) chatId = frame.id;
        throw Error(frame.message || "DeepSeek 请求失败。");
      }
      consume(frame);
      if (frame.type === "done") complete = true;
    };
    try {
      while (!complete) {
        const {value, done} = await reader.read();
        buffer += done ? decoder.decode() : decoder.decode(value, {stream:true});
        let end;
        while ((end = buffer.indexOf("\n")) >= 0) {
          line(buffer.slice(0,end));
          buffer = buffer.slice(end + 1);
        }
        if (done) { line(buffer); break; }
      }
      if (!complete) throw Error("响应流提前结束，回答可能不完整。请查看请求日志。");
    } finally {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }
  }
  function openChat() {
    if (!$("chat-dialog").open) $("chat-dialog").showModal();
    window.guidedTask?.scheduleChatPoll();
    if (!$("chat-settings").open) $("question").focus();
  }
  async function test() {
    if ($("test-key").disabled) return;
    if (!$("send").disabled) chatId = "";
    $("test-key").disabled = true;
    $("test-status").textContent = "正在测试连接…";
    try {
      const response = await fetch("/api/deepseek/test", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(keyPayload())});
      const result = await response.json().catch(() => ({}));
      if (result.id && !$("send").disabled) chatId = result.id;
      if (!response.ok || result.error) throw Error(result.error || "工作台返回 HTTP " + response.status);
      const models = result.models || [];
      const options = models.map(name => { const option = document.createElement("option"); option.value = name; return option; });
      $("model-options").replaceChildren(...options);
      $("test-status").textContent = models.length ? "连接成功 · " + models.length + " 个可用模型" : "连接成功";
    } catch (e) { $("test-status").textContent = e.message; }
    finally { $("test-key").disabled = false; if (panel.open && logTab) refresh(); }
  }
  async function send(ev) {
    ev.preventDefault();
    const question = $("question").value.trim();
    if (!question || $("send").disabled) return;
    if ($("chat-mode").value === "auto") {
      const route = window.guidedTask?.route(question);
      if (route) {
          live.textContent = route === "canvas" ? "请在工作流画布上核对节点和连线" :
            route === "input-draft" ? "请在「写 INPUT」中核对任务要求" :
            route === "lookup" ? "正在识别 INPUT" : route === "status" ? "正在读取本机计划" : "请在分步执行窗口核对任务";
        return;
      }
    }
    $("send").disabled = true;
    $("question").value = "";
    chatId = "";
    chatLine("user", question);
    const reply = chatLine("assistant", "");
    reply.setAttribute("aria-live", "off");
    const output = reply.lastChild;
    const phase = node("small", "ai-reply-status", "等待工作台接收");
    reply.append(phase);
    live.textContent = phase.textContent;
    const sent = [...state.chat.slice(-78), {role:"user", content:question}];
    let chars = 0;
    messagesChanged();
    try {
      await stream({...keyPayload(), model:$("chat-model").value.trim() || "deepseek-flash", messages:sent,
        context:{skill:currentSkill()?.id || "", action:currentAction()?.id || ""}}, frame => {
        if (frame.type === "start") { chatId = frame.id; live.textContent = stage("queued"); }
        if (frame.type === "phase") live.textContent = stage(frame.stage);
        if (frame.type === "delta" && typeof frame.text === "string") {
          const thread = $("chat-thread");
          const scroll = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 48;
          output.appendData(frame.text);
          chars += Array.from(frame.text).length;
          live.textContent = stage("content") + " · " + chars + " 字符";
          if (scroll) thread.scrollTop = thread.scrollHeight;
        }
        if (frame.type === "done") live.textContent = (frame.finish_reason === "length" ? "已达到输出长度上限" : stage("succeeded")) + " · " + chars + " 字符";
        phase.textContent = live.textContent;
        messagesChanged();
      });
      state.chat = [...sent, {role:"assistant", content:output.data}];
      if (live.textContent.startsWith(stage("succeeded"))) phase.remove();
    } catch (e) {
      live.textContent = "请求未完成";
      phase.classList.add("ai-failure");
      phase.textContent = e.message || "连接中断。";
      if (!$("question").value) $("question").value = question;
    } finally {
      $("send").disabled = false;
      $("chat-thread").querySelector(".ai-to-guided")?.remove();
      const guided = node("button", "source-btn ai-to-guided", "用这条指令分步执行");
      guided.type = "button";
      guided.addEventListener("click", () => window.guidedTask.startFromChat(question));
      reply.append(guided);
      if ($("chat-dialog").open && !panel.open) $("question").focus();
      messagesChanged();
      if (panel.open && logTab) refresh();
    }
  }
  function planned(question, workflow) {
    $("chat-thread").querySelector(".ai-to-guided")?.remove();
    chatLine("user", question);
    chatId = workflow.request_id || "";
    live.textContent = "分步计划已生成";
    messagesChanged();
  }
  const planCards = new Map();
  function showPlan(id, status, lines, focus) {
    let card = planCards.get(id);
    if (!card) {
      const row = chatLine("assistant", "");
      row.firstChild.textContent = "本机分步计划";
      const title = node("b", "ai-plan-state");
      const detail = node("div", "ai-plan-detail");
      const open = node("button", "source-btn", "打开这个计划");
      open.type = "button";
      open.addEventListener("click", () => window.guidedTask.openChatPlan(id));
      row.append(title, detail, open);
      card = {row, title, detail, signature:""};
      planCards.set(id, card);
    }
    const signature = JSON.stringify([status, lines]);
    if (signature !== card.signature) {
      card.signature = signature;
      card.title.textContent = status;
      card.detail.replaceChildren(...lines.map(line => node("div", "", line)));
      messagesChanged();
    }
    if (focus) {
      $("chat-thread").append(card.row);
      $("chat-thread").scrollTop = $("chat-thread").scrollHeight;
      messagesChanged();
    }
    if (!$("send").disabled) live.textContent = "本机计划 · " + status;
  }
  window.deepSeekUI = {send, test, openChat, openLog, planned, showPlan};
})();

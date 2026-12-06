"use strict";

(() => {
  const panel = $("input-recommendation");
  let folder = "", version = 0, report = null, manualChoice = false, lastAuto = "", timer;
  let firstFolder = true, chatSeq = 0, loading = false;
  const configured = () => Boolean(keyPayload().key || state.deepSeekConfigured);
  const detect = path => api("/api/skills/detect?folder=" + encodeURIComponent(path));
  const identify = path => api("/api/skills/identify", {
    folder:path, model:$("chat-model").value.trim(), ...keyPayload()
  });
  const automatic = () => { try { return localStorage.getItem("input-agent-auto") === "yes"; } catch { return false; } };
  const active = n => n === version && folder === target();

  function control(label, callback) {
    const b = node("button", "source-btn", label);
    b.type = "button";
    b.addEventListener("click", callback);
    return b;
  }
  function present() {
    panel.replaceChildren();
    panel.hidden = !report;
    if (panel.hidden) return;
    if (report.status === "missing") {
      panel.append(node("span", "", report.reason));
      return;
    }
    const match = report.status === "match";
    panel.append(node("strong", "", match ? (manualChoice ? "INPUT 推荐 · " : "INPUT 匹配 · ") + report.name :
      report.status === "ambiguous" ? "INPUT 有多个匹配" : "识别 INPUT"));
    panel.append(node("span", "", loading ? "DeepSeek 正在判断…" : report.reason));
    const controls = node("div", "input-actions");
    if (match) {
      controls.append(control("分步执行", () => window.guidedTask.startFromChat("按当前目录的 INPUT 分步运行",
        report.skill, folder, {action:report.action, params:report.params})));
    }
    for (const candidate of report.candidates || []) {
      controls.append(control(candidate.name, () => {
        manualChoice = true; lastAuto = ""; chooseSkill(candidate.id); present();
      }));
    }
    if (report.status !== "unavailable") {
      const retry = control("让 DeepSeek 判断", () => {
        if (!configured()) {
          window.deepSeekUI.openChat(); $("chat-settings").open = true; $("api-key").focus();
          $("ai-chat-status").textContent = "填写 API Key 后，再点击「让 DeepSeek 判断」。"; return;
        }
        remote(folder);
      });
      retry.title = "发送当前 INPUT 的节选和已注册 Skill 的说明进行匹配";
      retry.disabled = loading;
      controls.append(retry);
    }
    panel.append(controls);
    if (["unknown", "ambiguous"].includes(report.status) || automatic()) {
      const label = node("label", "input-auto"), check = document.createElement("input");
      check.type = "checkbox"; check.checked = automatic();
      check.addEventListener("change", () => {
        try { localStorage.setItem("input-agent-auto", check.checked ? "yes" : "no"); } catch { /* browser storage unavailable */ }
        if (check.checked && configured() && !loading && ["unknown", "ambiguous"].includes(report.status)) remote(folder);
      });
      label.append(check, document.createTextNode("自动让 DeepSeek 识别陌生 INPUT"));
      label.title = "只在本机判断不出时发送 INPUT 节选和 Skill 说明";
      panel.append(label);
    }
  }
  function apply(result) {
    report = result;
    if (result.status === "match" && !manualChoice && !$("run-dialog").open) {
      lastAuto = result.skill;
      chooseSkill(result.skill, result.action, result.params);
    } else if (lastAuto && !manualChoice && result.status !== "match" && !$("run-dialog").open) {
      lastAuto = ""; chooseSkill("");
    }
    present();
  }
  async function remote(path) {
    const n = ++version;
    loading = true; present();
    try {
      const result = await identify(path);
      if (active(n)) apply(result);
    } catch (e) {
      if (active(n) && report) { report = {...report, reason:"DeepSeek 识别失败。" + e.message}; }
    } finally {
      if (active(n)) { loading = false; present(); }
    }
  }
  function lookup() {
    const n = ++version, path = folder;
    clearTimeout(timer);
    if (!path) return;
    timer = setTimeout(async () => {
      try {
        const result = await detect(path);
        if (!active(n)) return;
        apply(result);
        if (!manualChoice && automatic() && configured() && ["unknown", "ambiguous"].includes(result.status)) remote(path);
      } catch (e) {
        if (active(n)) apply({status:"unavailable", reason:e.message});
      }
    }, 110);
  }
  function locationChanged(path) {
    if (folder === path) return;
    folder = path; report = null; loading = false;
    manualChoice = firstFolder && Boolean(new URLSearchParams(location.search).get("skill")) && Boolean(state.skill);
    if (path) firstFolder = false;
    if (lastAuto && !manualChoice) { lastAuto = ""; chooseSkill(""); }
    present(); lookup();
  }
  function manual(path) {
    if (path !== folder) return;
    manualChoice = true; lastAuto = ""; present();
  }
  function chatMessage(question, result) {
    chatLine("user", question);
    if ($("question").value.trim() === question) $("question").value = "";
    const explanation = result.status === "match" ? "推荐「" + result.name + "」。" + result.reason :
      result.reason + ((result.candidates || []).length ? " 候选：" + result.candidates.map(c => c.name).join("、") + "。" : "");
    const line = chatLine("assistant", explanation);
    line.firstChild.textContent = result.source === "DeepSeek" ? "DeepSeek · INPUT 识别" : "本机 · INPUT 识别";
    return line;
  }
  async function beforeChat(question, path) {
    const seq = ++chatSeq, origin = target();
    let result;
    try {
      if (!path) throw Error("请先选择包含 INPUT 的目录。");
      result = await detect(path);
      if (!["missing", "unavailable"].includes(result.status) && configured()
          && (result.status !== "match" || /deepseek/i.test(question))) result = await identify(path);
    } catch (e) {
      result = {status:"unavailable", reason:e.message};
    }
    if (seq !== chatSeq) return {handled:true};
    if (origin !== target()) {
      $("ai-chat-status").textContent = "工作目录已切换，请在当前目录重新识别。"; return {handled:true};
    }
    if (path === target()) {
      ++version; loading = false; apply(result);
    }
    const wantsRun = /运行|执行|提交|开始计算/i.test(question) &&
      !/(?:别|不要|不用|不必|先不|暂不|不|禁止)(?:自动|直接|马上|实际|再)?(?:运行|执行|提交)|只(?:判断|识别|推荐|选择|看看|选用)/i.test(question);
    if (result.status === "match" && wantsRun) {
      $("ai-chat-status").textContent = "已匹配 " + result.name;
      return {...result, handled:false};
    }
    const msg = chatMessage(question, result);
    if (result.status === "match") msg.append(control("分步执行", () =>
      window.guidedTask.startFromChat("按 INPUT 分步运行", result.skill, path, result)));
    $("ai-chat-status").textContent = result.status === "match" ? "已识别 INPUT" : "需要选择 Skill 或检查 INPUT";
    return {handled:true};
  }
  window.inputSkillAgent = {locationChanged, manual, beforeChat,
    current:path => path === folder && !manualChoice && report?.status === "match" ? report : null,
    refresh:() => { loading = false; lookup(); }};
  locationChanged(target());
})();

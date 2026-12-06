"use strict";

(() => {
  const dialog = $("input-writer-dialog");
  const instruction = $("iw-instruction"), content = $("iw-content");
  const mode = $("iw-mode"), modelList = $("iw-local-models");
  let session = null;

  function pathField(container, title, kind, required) {
    const label = node("label", "form-field", title);
    const input = node("input");
    input.type = "text"; input.required = required; input.spellcheck = false;
    input.placeholder = "选择文件或填写 WSL 路径";
    label.append(input);
    const browse = node("button", "btn soft", "浏览");
    browse.type = "button"; browse.setAttribute("aria-label", "浏览" + title);
    browse.addEventListener("click", async () => {
      const s = session;
      const value = input.value.trim();
      const chosen = await chooseLocalPath({kind:kind(), start:value.startsWith("/") ? value : s.folder, title});
      if (chosen && session === s && input.isConnected) {
        input.value = chosen;
        input.dispatchEvent(new Event("change", {bubbles:true}));
      }
    });
    const wrapper = node("div", "iw-path-row");
    wrapper.append(label, browse); container.append(wrapper);
    return input;
  }
  function textField(container, title, placeholder = "") {
    const label = node("label", "form-field", title);
    const input = node("input");
    input.placeholder = placeholder; label.append(input); container.append(label);
    return input;
  }
  const testPath = pathField($("iw-test-field"), "参考测试集", () => "file", true);
  const parameterPath = pathField($("iw-parameters-field"), "参数文件（可选）", () => "file", false);

  function resultPicker(card, path, kind, modelId, testId) {
    const panel = node("div", "iw-run-choices");
    const read = node("button", "btn soft", "读取可选结果");
    read.type = "button";
    const label = node("label", "form-field", "模型与测试集");
    const select = node("select");
    label.hidden = true; label.append(select);
    const message = node("span", "iw-note");
    message.setAttribute("role", "status");
    panel.append(read, message, label);
    let request, pairs = [], lastPath = path.value.trim();
    function reset() {
      request?.abort(); request = null;
      pairs = []; label.hidden = true; select.replaceChildren(); message.textContent = "";
      modelId.value = ""; testId.value = "";
      lastPath = path.value.trim(); read.disabled = !lastPath;
    }
    function applyPair(index) {
      if (!pairs[index]) return;
      select.value = String(index);
      modelId.value = pairs[index].model_id;
      testId.value = pairs[index].test_id;
    }
    select.addEventListener("change", () => {
      if (select.value) applyPair(Number(select.value));
      else { modelId.value = ""; testId.value = ""; }
    });
    function syncManualIds() {
      request?.abort(); request = null; read.disabled = !path.value.trim(); message.textContent = "";
      const index = pairs.findIndex(p => p.model_id === modelId.value.trim() && p.test_id === testId.value.trim());
      select.value = index < 0 ? "" : String(index);
    }
    for (const input of [modelId, testId]) input.addEventListener("input", syncManualIds);
    function pathChanged() { if (lastPath !== path.value.trim()) reset(); }
    for (const event of ["input", "change"]) path.addEventListener(event, pathChanged);
    kind.addEventListener("change", reset);
    card.addEventListener("locationchange", () => { if (!path.value.startsWith("/")) reset(); });
    read.disabled = !lastPath;
    read.addEventListener("click", async () => {
      const run = path.value.trim(), s = session, folder = s.folder;
      request?.abort(); const current = new AbortController(); request = current;
      const relevant = () => request === current && dialog.open && s === session && s.folder === folder &&
        card.isConnected && kind.value === "run" && path.value.trim() === run && !$("iw-local").hidden;
      read.disabled = true; message.textContent = "正在读取预测记录…";
      try {
        const result = await api("/api/input/run-choices", {folder, run}, current.signal);
        if (!relevant()) return;
        pairs = result.choices;
        select.replaceChildren(new Option("请选择", ""));
        for (const [index, pair] of pairs.entries()) {
          select.add(new Option(pair.model_id + " · " + pair.test_id, String(index)));
        }
        label.hidden = !pairs.length;
        if (pairs.length === 1) applyPair(0);
        else {
          const match = pairs.findIndex(p => p.model_id === modelId.value.trim() && p.test_id === testId.value.trim());
          select.value = match < 0 ? "" : String(match);
        }
        message.textContent = pairs.length ? "" : "这份记录没有可选结果。";
      } catch (error) {
        if (relevant()) { label.hidden = true; message.textContent = error.message; }
      } finally {
        if (request === current) { request = null; read.disabled = !path.value.trim(); }
      }
    });
    return panel;
  }

  function addLocalModel(initial = {}) {
    const plotting = mode.value === "pipeline";
    const card = node("section", "iw-model-card");
    const header = node("div", "iw-model-head"), title = node("strong", "", plotting ? "预测结果" : "模型权重");
    const remove = node("button", "source-btn", "移除");
    remove.type = "button"; remove.addEventListener("click", () => {
      card.remove();
      updateModelRows();
    });
    header.append(title, remove); card.append(header);
    let choice, modelId, testId;
    if (plotting) {
      const label = node("label", "form-field", "输入类型");
      choice = node("select");
      choice.append(new Option("预测文件（NPZ / CSV）", "file"), new Option("预测运行目录（含 prediction_report.json）", "run"));
      choice.value = initial.kind || "file"; label.append(choice); card.append(label);
    }
    const path = pathField(card, plotting ? "结果路径" : "权重文件", () => choice?.value === "run" ? "dir" : "file", true);
    const name = textField(card, plotting ? "图例名称" : "模型名称（可选）");
    name.value = initial.name || ""; name.required = plotting;
    path.value = initial.path || "";
    if (plotting) {
      const filters = node("details");
      filters.append(node("summary", "", "手动填写模型和测试集 ID"));
      modelId = textField(filters, "报告中的模型 ID");
      testId = textField(filters, "报告中的测试集 ID");
      modelId.value = initial.modelId || ""; testId.value = initial.testId || "";
      filters.open = Boolean(modelId.value || testId.value);
      const lookup = resultPicker(card, path, choice, modelId, testId);
      const updateType = () => {
        filters.hidden = lookup.hidden = choice.value !== "run";
        path.placeholder = choice.value === "run" ? "选择含 prediction_report.json 的运行目录" : "选择 .npz 或 .csv 预测文件";
      };
      choice.addEventListener("change", () => { path.value = ""; path.dispatchEvent(new Event("change")); updateType(); });
      updateType(); card.append(lookup, filters);
    }
    card.readRow = () => ({kind:choice?.value || "file", path:path.value.trim(), name:name.value.trim(),
                            modelId:modelId?.value.trim(), testId:testId?.value.trim()});
    modelList.append(card); updateModelRows();
  }
  function updateModelRows() {
    for (const card of modelList.children) card.querySelector(".iw-model-head button").hidden = modelList.childElementCount === 1;
  }
  function switchMode(value) {
    const s = session;
    if (s.mode && s.mode !== "deepseek") {
      s.local[s.mode] = {rows:Array.from(modelList.children, card => card.readRow()), test:testPath.value,
                          output:$("iw-output").value, parameters:parameterPath.value};
    }
    mode.value = value; s.mode = value;
    if (value !== "deepseek") {
      const saved = s.local[value] || {};
      modelList.replaceChildren(); (saved.rows || [{}]).forEach(addLocalModel);
      testPath.value = saved.test || ""; testPath.required = value === "mlip-compare";
      $("iw-test-field").hidden = !testPath.required;
      parameterPath.value = saved.parameters || "";
      $("iw-output").value = saved.output ?? (value === "pipeline" ? "./pic" : "./compare_results");
      $("iw-add-model").textContent = value === "pipeline" ? "添加预测结果" : "添加模型";
    }
    s.draft = null; s.conflict = false; $("iw-back").hidden = $("iw-log").hidden = true;
    feedback("iw-error"); feedback("iw-progress"); preview(false);
  }
  function localTask() {
    const plotting = mode.value === "pipeline";
    const rows = Array.from(modelList.children, card => card.readRow());
    if (!rows.length || rows.some(row => !row.path || (plotting && !row.name))) throw Error("请补齐模型或结果路径及必填名称。");
    const task = {skill:mode.value, inputs:{}, output:$("iw-output").value.trim()};
    const parameter = parameterPath.value.trim();
    if (parameter) task.parameters = parameter;
    if (!task.output) throw Error("请填写输出目录。");
    if (plotting) {
      if (new Set(rows.map(row => row.name)).size !== rows.length) throw Error("请为每个绘图模型使用不同的图例名称。");
      task.inputs.models = rows.map(row => {
        const spec = {name:row.name, [row.kind]:row.path};
        if (row.kind === "run" && row.modelId) spec.model_id = row.modelId;
        if (row.kind === "run" && row.testId) spec.test_id = row.testId;
        return spec;
      });
    } else {
      task.inputs.test_set = testPath.value.trim();
      if (!task.inputs.test_set) throw Error("请选择参考测试集。");
      if (rows.length === 1 && !rows[0].name) task.inputs.model = rows[0].path;
      else task.inputs.models = rows.map((row, i) => ({id:"model_" + (i+1), file:row.path, ...(row.name ? {label:row.name} : {})}));
    }
    return task;
  }
  async function draftLocal() {
    const s = session;
    if (!s || s.busy || !sameDirectory(s)) return;
    feedback("iw-error");
    if (!s.folder) { feedback("iw-error", "请先选择保存 INPUT 的目录。"); return; }
    s.request = new AbortController(); s.busy = "local"; controls();
    try {
      const result = await api("/api/input/local-draft", {folder:s.folder, task:localTask()}, s.request.signal);
      if (s !== session || !dialog.open || !sameDirectory(s)) return;
      s.draft = result; s.conflict = false; renderDraft(result);
    } catch (err) {
      if (s === session && dialog.open) feedback("iw-error", err.message);
    } finally {
      if (s === session) { s.busy = ""; s.request = null; controls(); }
    }
  }

  function requestsDraft(question) {
    // A request to follow a guide may mention INPUT twice. The guide itself is not a draft.
    const q = question.replace(/\bINPUT\b\s*(?:的)?\s*(?:(?:编写|写作|使用)?(?:指南|规则|说明|教程)|怎么写|如何编写)/gi, "指南");
    if (!/\bINPUT\b/i.test(q)) return false;
    if (/(?:怎么|如何|怎样).{0,8}(?:写|编写|起草|生成)|(?:只|仅)(?:想|要|需|需要|做|请)?(?:你)?(?:问问|问答|识别|推荐|判断|讲解|了解|解释)|(?:不要|不用|别|先不|不必|暂不)(?:帮我|替我|实际|直接)?(?:写|生成|起草|创建)|\bhow (?:do|can|to)\b/i.test(q)) return false;
    const targetFile = /\bINPUT\b(?!\s*(?:对应的|里(?:面)?的?|中的?|的)?\s*(?:写法|图片|图表|图|报告|结果|命令|说明|教程|指南|文档))/gi;
    for (const hit of q.matchAll(targetFile)) {
      const before = q.slice(0, hit.index), after = q.slice(hit.index + hit[0].length);
      if (/(?:编写|写|起草|生成|创建|新建|拟一|准备|制作|重写|修改|调整|补全|改写)[^。！？?；;\n]{0,90}$|\b(?:write|draft|generate|create)\b[^.!?\n]{0,70}$/i.test(before)) return true;
      if (/^(?:文件|配置|草稿)?[，,\s]*(?:请|能否|能不能|可以)?(?:你)?(?:帮我|给我|替我)(?:重新)?(?:写|生成|起草|编写|改写)/.test(after)) return true;
    }
    return false;
  }

  function inputPath(folder) {
    if (!folder) return "请选择任务目录";
    return folder.replace(/[\\/]+$/, "") + (/^[A-Za-z]:\\|^\\\\/.test(folder) ? "\\" : "/") + "INPUT";
  }
  function preview(visible) {
    const aiMode = session?.mode === "deepseek";
    $("iw-form").hidden = visible || !aiMode;
    $("iw-local").hidden = visible || aiMode;
    $("iw-mode-label").hidden = visible;
    $("iw-preview").hidden = !visible;
    $("iw-folder").hidden = visible;
    if (visible) content.focus();
    else if (aiMode) instruction.focus();
    else mode.focus();
  }
  function controls() {
    const busy = Boolean(session?.busy);
    const saving = session?.busy === "save";
    const draft = session?.draft;
    mode.disabled = busy; $("iw-local-fields").disabled = busy;
    for (const id of ["iw-instruction", "iw-generate", "iw-folder", "iw-back", "iw-key", "iw-model", "iw-revise"]) $(id).disabled = busy;
    $("iw-close").disabled = saving;
    content.readOnly = saving;
    $("iw-replace").disabled = saving;
    $("iw-save").disabled = busy || !draft || session.conflict || !content.value.trim() ||
      (draft.existing && !$("iw-replace").checked);
  }
  function show(folder, text, fromChat) {
    if (dialog.open) return;
    session = {folder, origin:target(), fromChat, draft:null, conflict:false, busy:"", request:null, logId:"", local:{}};
    $("iw-path").textContent = inputPath(folder);
    $("iw-skill").textContent = "";
    $("iw-back").hidden = $("iw-log").hidden = true;
    instruction.value = text;
    content.value = "";
    $("iw-key").value = $("api-key").value;
    $("iw-key").placeholder = $("api-key").placeholder;
    $("iw-model").value = $("chat-model").value;
    $("iw-settings").open = !keyPayload().key && !state.deepSeekConfigured;
    feedback("iw-progress"); feedback("iw-error");
    dialog.showModal();
    switchMode(fromChat || (state.skill && !["pipeline", "mlip-compare"].includes(state.skill)) ? "deepseek" : state.skill || "mlip-compare");
    controls();
    if (fromChat && folder && !$("iw-settings").open) generate();
  }
  function fromChat(question, override) {
    chatLine("user", question);
    if ($("question").value.trim() === question) $("question").value = "";
    show(override ?? target(), question, true);
  }
  function sameDirectory(s) {
    if (s.origin === target()) return true;
    feedback("iw-error", "工作台选中的目录已变化。请关闭草稿后，在目标目录重新打开。");
    return false;
  }
  function renderDraft(result) {
    $("iw-skill").textContent = result.name || result.skill;
    $("iw-format").textContent = String(result.format || "").toUpperCase();
    $("iw-reason").textContent = result.reason || "";
    const needs = result.needs || [];
    $("iw-needs").replaceChildren(...needs.map(text => node("li", "", text)));
    $("iw-missing").hidden = needs.length === 0;
    $("iw-overwrite").hidden = !result.existing;
    $("iw-replace").checked = false;
    content.value = result.content;
    $("iw-back").hidden = false;
    $("iw-revise").textContent = session.mode === "deepseek" ? "修改需求" : "修改选择";
    preview(true);
  }
  async function generate() {
    const s = session;
    if (!s || s.busy || !sameDirectory(s)) return;
    feedback("iw-error");
    if (!s.folder) { feedback("iw-error", "请先选择保存 INPUT 的任务目录。"); return; }
    if (!instruction.value.trim()) { feedback("iw-error", "请填写实验要求。"); instruction.focus(); return; }
    if (!keyPayload().key && !state.deepSeekConfigured) {
      $("iw-settings").open = true; $("iw-key").focus();
      feedback("iw-error", "填写 DeepSeek API Key 后即可生成草稿。"); return;
    }
    s.request = new AbortController();
    s.busy = "draft"; s.logId = "";
    controls();
    $("iw-log").hidden = false;
    feedback("iw-progress", "DeepSeek 正在按编写指南生成 INPUT…");
    try {
      const result = await api("/api/input/draft", {folder:s.folder, instruction:instruction.value.trim(),
        model:$("chat-model").value.trim(), ...keyPayload()}, s.request.signal);
      if (s !== session || !dialog.open) return;
      s.logId = result.id || "";
      if (!sameDirectory(s)) { feedback("iw-progress"); return; }
      s.draft = result; s.conflict = false;
      renderDraft(result);
      feedback("iw-progress", "草稿已生成。可编辑后保存，再在工作台检验输入。");
      if (s.fromChat) {
        chatLine("assistant", "已生成「" + (result.name || result.skill) + "」的 INPUT 草稿，等待你确认保存。");
        $("ai-chat-status").textContent = "INPUT 草稿已生成";
      }
    } catch (e) {
      if (s === session && dialog.open) {
        s.logId = e.requestId || ""; feedback("iw-progress"); feedback("iw-error", e.message);
        if (s.fromChat) $("ai-chat-status").textContent = "INPUT 草稿生成失败";
      }
    } finally {
      if (s === session) { s.busy = ""; s.request = null; controls(); }
    }
  }
  async function save() {
    const s = session, draft = s?.draft;
    if (!draft || $("iw-save").disabled || !sameDirectory(s)) return;
    s.busy = "save"; controls(); feedback("iw-error"); feedback("iw-progress", "正在保存 INPUT…");
    try {
      const result = await api("/api/input/save", {folder:s.folder, content:content.value, skill:draft.skill,
        base_hash:draft.base_hash, replace:draft.existing && $("iw-replace").checked});
      if (s !== session) return;
      const message = "已保存 " + result.path;
      if (s.fromChat) { chatLine("assistant", message); $("ai-chat-status").textContent = "已保存 INPUT"; }
      dialog.close(); toast(message);
      if (s.origin === target() && s.folder === state.folder) await openDirectory(state.folder, true);
      else if (s.folder === target()) window.inputSkillAgent?.refresh();
    } catch (e) {
      if (s !== session) return;
      s.conflict = e.status === 409;
      feedback("iw-progress");
      feedback("iw-error", e.message + (s.conflict ? " 请返回上一步，重新预览后保存。" : ""));
    } finally {
      if (s === session) { s.busy = ""; controls(); }
    }
  }
  $("open-input-writer").addEventListener("click", () => show(target(), "", false));
  mode.addEventListener("change", () => { switchMode(mode.value); controls(); });
  $("iw-add-model").addEventListener("click", () => addLocalModel());
  $("iw-local").addEventListener("submit", event => { event.preventDefault(); draftLocal(); });
  $("iw-form").addEventListener("submit", event => { event.preventDefault(); generate(); });
  $("iw-key").addEventListener("input", () => { $("api-key").value = $("iw-key").value.trim(); });
  $("iw-model").addEventListener("input", () => { $("chat-model").value = $("iw-model").value; });
  $("iw-folder").addEventListener("click", async () => {
    const s = session;
    const chosen = await chooseLocalPath({kind:"dir", start:s.folder, title:"选择保存 INPUT 的目录"});
    if (!chosen || s !== session || chosen === s.folder) return;
    s.folder = chosen; s.origin = target(); s.draft = null; s.conflict = false;
    for (const card of modelList.children) card.dispatchEvent(new Event("locationchange"));
    $("iw-back").hidden = true; $("iw-path").textContent = inputPath(chosen);
    feedback("iw-progress"); feedback("iw-error"); controls();
  });
  $("iw-revise").addEventListener("click", () => { preview(false); feedback("iw-progress"); feedback("iw-error"); });
  $("iw-back").addEventListener("click", () => { preview(true); feedback("iw-error"); });
  $("iw-log").addEventListener("click", () => window.deepSeekUI.openLog(session?.logId));
  $("iw-replace").addEventListener("change", controls);
  content.addEventListener("input", () => { controls(); feedback("iw-progress", "草稿已编辑，保存后可在工作台检验输入。"); });
  $("iw-save").addEventListener("click", save);
  $("iw-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("cancel", event => { if (session?.busy === "save") event.preventDefault(); });
  dialog.addEventListener("close", () => {
    if (dialog.open) return;
    session?.request?.abort(); session = null; $("iw-key").value = "";
  });
  window.inputWriter = {requestsDraft, fromChat};
})();

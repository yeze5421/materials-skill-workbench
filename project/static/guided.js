"use strict";

(() => {
  const dialog = $("guided-dialog");
  const history = $("guided-history");
  const stepLabels = {pending:"待处理", ready:"等你确认", running:"执行中", done:"已完成",
    blocked:"需处理", failed:"失败", cancelled:"已取消"};
  const flowLabels = {waiting:"等你确认", running:"执行中", completed:"已完成", cancelled:"已取消", blocked:"需处理", failed:"失败"};
  const approveLabels = {search:"确认查找文件", draft:"确认读取输入并起草", write:"确认写入配置", check:"确认检验输入", prepare:"确认准备命令", run:"确认提交运行"};
  const storageKey = "workbench-guided-selection";
  const chatPlanKey = "workbench-chat-plan";
  let workflow = null, recent = [], busy = false, serial = 0, timer, initialized = false, lastRequestId = "";
  let chatInstruction = "", openingDraft = false;
  let detectedAction = null;
  const chatPlans = new Map();
  let lastChatPlan = "", chatTimer;
  try { lastChatPlan = sessionStorage.getItem(chatPlanKey) || ""; } catch {}

  function rememberChatPlan(id) {
    lastChatPlan = id;
    try { sessionStorage.setItem(chatPlanKey, id); } catch {}
  }
  function chatTracking(w) { return w && (chatPlans.has(w.id) || w.id === lastChatPlan); }
  function resultLines(result) {
    if (!result) return [];
    const lines = [];
    if (Number.isInteger(result.total_frames)) {
      let counts = "成功 " + result.successful_frames + " / " + result.total_frames + " 个结构，失败 " + result.failed_frames + " 个";
      if (result.excluded_frames) counts += "，排除 " + result.excluded_frames + " 个";
      lines.push(counts);
    }
    for (const metric of result.metrics || []) {
      const value = typeof metric.value === "number" ? Number(metric.value.toPrecision(6)) : metric.value;
      lines.push(metric.label + " RMSE　" + value + " " + metric.unit);
    }
    if (result.message) lines.push(result.message);
    if (result.folder) lines.push("结果目录　" + result.folder);
    return lines;
  }
  function showChatStatus(w, focus = false, question = "") {
    chatPlans.set(w.id, w);
    const current = w.steps.find(step => step.id === w.current);
    const latest = [...w.steps].reverse().find(step => step.confirmed);
    const lines = [w.folder];
    if (latest?.id === "search" || w.current === "check" || /找|查到|搜到/.test(question)) {
      const paths = w.candidates?.config ?? w.matches ?? [];
      if (paths.length) {
        lines.push("已找到 " + paths.length + " 项");
        lines.push(...paths.slice(0, 4));
        if (paths.length > 4) lines.push("完整路径列表可在计划中查看。");
      }
    }
    if (latest?.job_id && ["blocked", "failed"].includes(latest.status)) {
      lines.push(latest.title + "未通过，可打开计划查看运行日志。");
    } else if (latest?.result) {
      lines.push(latest.result.slice(0, 320));
    }
    if (current) lines.push((w.state === "running" ? "正在处理" : "当前步骤") + " · " + current.title);
    lines.push(...resultLines(w.comparison_result));
    window.deepSeekUI.showPlan(w.id, flowLabels[w.state] || w.state, lines, focus);
    scheduleChatPoll();
  }
  function scheduleChatPoll() {
    clearTimeout(chatTimer);
    const w = chatPlans.get(lastChatPlan);
    if (!lastChatPlan || document.hidden || !$("chat-dialog").open || dialog.open ||
        (w && !["running", "waiting", "blocked"].includes(w.state))) return;
    chatTimer = setTimeout(() => readChatStatus(lastChatPlan), w?.state === "running" ? 2000 : 7000);
  }
  async function readChatStatus(id, question) {
    if (question) {
      chatLine("user", question);
      $("question").value = "";
    }
    try {
      const {workflow:w} = await api("/api/guided/get?id=" + encodeURIComponent(id));
      const previous = chatPlans.get(id);
      showChatStatus(previous && previous.revision > w.revision ? previous : w, Boolean(question), question);
    } catch (e) {
      if (e.status === 404 && id === lastChatPlan) rememberChatPlan("");
      if (question) {
        const reply = chatLine("assistant", "读取计划状态失败：" + e.message);
        reply.firstChild.textContent = "工作台";
        $("ai-chat-status").textContent = "读取本机计划失败";
      }
      scheduleChatPoll();
    }
  }
  async function openChatPlan(id) {
    if (busy) { toast("正在处理当前步骤，请稍候再打开计划。"); return; }
    rememberChatPlan(id);
    if (!dialog.open) dialog.showModal();
    await readWorkflow(id, true);
  }

  function taskSkill(text) {
    const runnable = state.skills.filter(s => s.kind === "runnable");
    const mentions = runnable.filter(s => text.toLowerCase().includes(s.id.toLowerCase()) || text.includes(s.name));
    if (mentions.length) return mentions.length === 1 ? mentions[0].id : "";
    const rules = [
      ["vasp-gpu-batch", /VASP\s*(?:GPU)?\s*(?:(?:逐帧|批量|循环)\s*(?:算|计算|跑|运行)|(?:逐帧|批量|循环)?\s*(?:静态)?单点)|(?:循环|批量|逐帧)\s*(?:运行|跑|计算)\s*VASP/i],
      ["mlip-phonon", /声子谱|声子色散|声子频率|声子能带|\bphonons?\b/i],
      ["mlip-compare", /compare\.ya?ml|(?:comper|预测|比较).{0,30}(?:测试集|结构|误差|模型)|(?:计算|预测).{0,30}(?:RMSE|能量|原子力|应力)|\bRMSE\b/i],
      ["pipeline", /(?:绘图|画图|画.{0,6}图|拼图|拼接图片)/],
      ["vasp-to-train", /(?:VASP|OUTCAR).{0,25}(?:提取|转换|生成)|(?:提取|转换).{0,15}(?:VASP|OUTCAR)/i],
      ["mace-wsl-md", /分子动力学|单点计算|晶胞弛豫/],
      ["mace_Fine-tuning_omat", /(?:开始|进行|提交|准备|帮我|请|再)微调|微调(?:这个|一下|任务|模型的输入)/],
      ["mace_nep_submit", /从头训练|(?:MACE|NEP).{0,8}训练|训练.{0,8}(?:MACE|NEP)/i]
    ];
    for (const [id, pattern] of rules) {
      if (pattern.test(text) && runnable.some(s => s.id === id)) return id;
    }
    return runnable.some(s => s.id === state.skill) ? state.skill : "";
  }

  function targetFromText(text) {
    // Only a path explicitly identified as the task folder can override the workspace selection.
    const label = /(?:目标(?:目录|文件夹)|工作(?:目录|文件夹)|任务目录|运行目录)\s*(?:[：:=]|设为|设置为|选为|填(?:写)?|是|为)?\s*|[在到]\s*(?=["'“\x60]?(?:\/|~\/|[a-z]:[\\/]|\\\\))/gim;
    const dirs = new Set();
    for (const match of text.matchAll(label)) {
      const rest = text.slice(match.index + match[0].length);
      const quoted = rest.match(/^(["'“\x60])(.+?)(?:["'”\x60])/);
      const value = quoted?.[2] || rest.match(/^(?:\/|~\/|[a-z]:[\\/]|\\\\)[^\s，。；、,;）)]+/i)?.[0];
      if (!value || !/^(?:\/|~\/|[a-z]:[\\/]|\\\\)/i.test(value)) continue;
      const folder = value.replace(/(?:目录|文件夹)?(?:中|里|下)(?:面)?(?:查|找|搜|寻|运行|执行|检验|检查|预测|微调|写|编写|生成|起草).*$/, "");
      if (/^[在到]$/.test(match[0].trim())) {
        const afterPath = rest.slice(quoted ? quoted[0].length : folder.length);
        if (!/^\s*(?:这个)?(?:目录|文件夹)?\s*(?:下|中|里)?面?\s*(?:先)?(?:查|找|搜索|寻|运行|执行|检|核|预测|微调|训练|计算|提交|转换|画|生成|写|编写|起草)/.test(afterPath)) continue;
      }
      if (/\.(?:model|nep|xyz|extxyz|ya?ml|json|csv|pt|pth|txt|in)$/i.test(folder)) continue;
      dirs.add(folder);
    }
    return dirs.size === 1 ? [...dirs][0] : dirs.size ? "" : null;
  }
  let inputLookup = 0;
  function route(question) {
    const request = ++inputLookup;
    const hasSkill = state.skills.some(s => s.kind === "runnable" &&
      (question.toLowerCase().includes(s.id.toLowerCase()) || question.includes(s.name)));
    const explanationOnly = /只(?:需要|要|想)?(?:你)?(?:教|讲解|解释|问答|告诉我怎么)|(?:不要|别|暂不)(?:接管|操作电脑)/.test(question);
    const inputQuestion = /\bINPUT\b/i.test(question) && /(?:只|仅)(?:是|想|需要|要)?(?:问(?:问|一下)?|了解|咨询)|(?:如何|怎么|怎样)[^，。！？\n]{0,28}(?:写|起草|生成)|\bhow (?:do|to|can)\b/i.test(question);
    if (explanationOnly || inputQuestion) return false;
    if (window.workflowCanvas && /工作流|流程图|workflow/i.test(question) &&
        /帮我|创建|生成|新建|编排|连接|拖动|串[起成]|打开|画一|设计|搭建|添加|移到/.test(question) &&
        !/怎么|如何|只想了解|是什么/.test(question)) {
      window.workflowCanvas.fromChat(question, targetFromText(question) ?? target());
      return "canvas";
    }
    if (window.inputWriter?.requestsDraft(question)) {
      window.inputWriter.fromChat(question, targetFromText(question));
      return "input-draft";
    }
    const fromInput = /\bINPUT\b/i.test(question) &&
      (/(?:只|仅)(?:做|要|需)?(?:识别|判断)|(?:判断|推荐|选择|识别|选用|该用|用什么|用哪个|适合).{0,25}(?:skill|技能|工具)|(?:skill|技能|工具).{0,20}(?:适合|合适|选|用哪)/i.test(question) ||
       /(?:根据|按|按照|依据|用).{0,25}\bINPUT\b.{0,25}(?:运行|执行|提交)|(?:运行|执行).{0,20}\bINPUT\b/i.test(question));
    if (window.inputSkillAgent?.beforeChat && fromInput && !hasSkill) {
      const folder = targetFromText(question) ?? target();
      window.inputSkillAgent.beforeChat(question, folder).then(decision => {
        if (request !== inputLookup || !decision || decision.handled) return;
        if (decision.skill) startFromChat(question, decision.skill, folder, decision);
      }).catch(error => {
        if (request === inputLookup) $("ai-chat-status").textContent = "读取 INPUT 失败：" + error.message;
      });
      return "lookup";
    }
    const statusText = question.replace(/^(?:(?:请问|告诉我|帮我看看|刚才|上次|现在|目前|之前|这次|这个|当前|任务|计划|它|的|那|所以)[\s，,]*)+/, "")
      .replace(/(?:了|吗|呢|么|嘛|[\s？?。！!])+$/, "");
    const followup = /^(?:(?:找|查|搜)到(?:了)?(?:没(?:有)?|哪些文件|什么文件|哪些配置)?|(?:进度|结果|运行状态)(?:怎样|怎么样|如何|是什么)?|到哪(?:里|一步)?|跑完|结束|完成|还在跑|成功|失败|下一步(?:做什么|是什么)?|(?:能量|力|应力)?(?:误差|RMSE)(?:是多少)?)$/i;
    if (lastChatPlan && followup.test(statusText)) {
      readChatStatus(lastChatPlan, question);
      return "status";
    }
    if (/(?:如何|怎么)(?:使用|操作|用|做|运行|提交|预测|找)|什么意思|是什么|有什么用|你在本机终端运行|请把.{0,18}输出(?:贴|发)给我/.test(question)) return false;
    const fileLookup = /(?:\.ya?ml\b|\.xyz\b|\.model\b|\.extxyz\b|INPUT\b)/i.test(question) &&
      /是否(?:存在|有)|有(?:没有|无)|在(?:哪|什么位置)|放在什么地方/.test(question);
    const action = /找|搜(?:索|一下)|检(?:验|查)|核(?:对|验)|运行|执行|提交|预测|比较|计算|转换|生成|拼图|绘图|画图|微调|训练|弛豫/i;
    const instruction = /^(?:我想|我要|麻烦|先|请|在|到|用|找|查找|寻找|搜索|检验|检查|运行|执行|提交|预测|比较|画|计算|生成|训练|微调|核对)|(?:请|帮我|替我)(?:先|使用|用|查|找|搜|看看|检|核|预测|计算|运行|提交|在|画)|每一步.{0,10}确认|(?:再|然后)(?:运行|预测|提交|计算)|(?:能否|能不能|可以)(?:替我|帮我|在.{0,50}找)/;
    if (!fileLookup && (!action.test(question) || !instruction.test(question))) return false;
    if (!fileLookup && /(?:为什么|区别|原理|这个参数|是什么意思)|(?:吗|么|[?？])\s*$/.test(question) &&
        !/(?:能否|能不能|可以)(?:替我|帮我)|帮我(?:查找|检查|提交|预测|运行|画)/.test(question)) return false;
    startFromChat(question);
    return "draft";
  }
  function startFromChat(question, skillOverride = "", folderOverride = null, detection = null) {
    if (busy) { toast("正在处理上次确认，请稍候再提新任务。"); return; }
    draft(true);
    chatInstruction = question;
    $("guided-instruction").value = question;
    const folder = folderOverride ?? targetFromText(question);
    const selected = target() || "";
    const root = state.roots.some(r => r.path === selected);
    $("guided-folder").value = folder ?? (root && !state.selectedPath ? "" : selected);
    $("guided-skill").value = skillOverride || taskSkill(question);
    const actions = skillById(skillOverride)?.actions || [];
    const detected = detection && (detection.action || (actions.length === 1 ? actions[0].id : ""));
    if (detected) {
      detectedAction = {skill:skillOverride, folder:$("guided-folder").value.trim(), instruction:question.trim(),
        action:detected, params:detection.params || {}};
    }
    $("guided-ask").hidden = false;
    openPanel();
    $("guided-folder").focus();
  }
  window.guidedTask = {route, startFromChat, openChatPlan, scheduleChatPoll};

  function selectedId() {
    try { return sessionStorage.getItem(storageKey) || ""; } catch { return ""; }
  }
  function rememberId(id) {
    try {
      if (id) sessionStorage.setItem(storageKey, id);
      else sessionStorage.removeItem(storageKey);
    } catch { /* Browsers can disable session storage. */ }
  }
  function skillById(id) { return state.skills.find(s => s.id === id); }
  function option(value, label) {
    const item = node("option", "", label);
    item.value = value;
    return item;
  }
  function currentStep() { return workflow?.steps.find(item => item.id === workflow.current); }
  function fillDraft(reset) {
    const skills = state.skills.filter(s => s.kind === "runnable" && s.actions.length);
    const previous = $("guided-skill").value;
    $("guided-skill").replaceChildren(option("", "请选择 Skill"), ...skills.map(s => option(s.id, s.name)));
    const selected = !reset && previous ? previous : state.skill;
    if (skills.some(s => s.id === selected)) $("guided-skill").value = selected;
    if (!initialized || reset) {
      $("guided-folder").value = target() || "";
      $("guided-instruction").value = reset ? "" : $("question").value.trim();
      initialized = skills.length > 0;
    }
  }
  function renderHistory() {
    history.replaceChildren(option("", "新计划"));
    for (const w of recent) {
      const label = [flowLabels[w.state], w.summary || skillById(w.skill)?.name || w.skill, shortPath(w.folder)].filter(Boolean);
      history.append(option(w.id, label.join(" · ")));
    }
    history.value = workflow?.id || "";
  }
  function updateControls() {
    const waiting = ["waiting", "blocked"].includes(workflow?.state);
    const step = currentStep();
    const terminal = ["completed", "failed", "cancelled"].includes(workflow?.state);
    for (const field of $("guided-form").elements) field.disabled = busy;
    for (const field of $("guided-choices").querySelectorAll("select,input,button")) field.disabled = busy;
    history.disabled = busy;
    $("guided-logs").hidden = Boolean(workflow && !workflow.request_id);
    $("guided-confirm").disabled = busy;
    $("guided-confirm").hidden = !waiting || !step;
    $("guided-confirm").textContent = openingDraft ? approveLabels.draft
      : (workflow?.state === "blocked" ? "重试 · " : "") + (approveLabels[step?.id] || "确认本步");
    if (workflow?.skill === "mlip-compare" && step?.id === "run" && workflow.params.overlap_pair) {
      $("guided-confirm").textContent = "确认保留已核对的重合并提交预测";
    }
    $("guided-draft-config").hidden = !(waiting && workflow.can_draft && !openingDraft);
    $("guided-draft-config").disabled = busy;
    $("guided-cancel").hidden = !waiting;
    $("guided-cancel").disabled = busy;
    $("guided-new").hidden = !terminal;
    $("guided-new").disabled = busy;
  }
  function addInfo(label, value) {
    if (value) $("guided-overview").append(node("span", "", label), node("strong", "", value));
  }
  function stepView(step) {
    const item = node("li", "guided-step " + step.status);
    const head = node("header");
    const label = stepLabels[step.status] || step.status;
    head.append(node("h4", "", step.title), node("span", "", label));
    item.append(head);
    if (step.description) item.append(node("p", "", step.description));
    if (step.id === "run" && workflow.skill === "mlip-compare" && workflow.params.overlap_pair) {
      item.append(node("p", "", "这次探索性复测会保留 " + workflow.params.overlap_pair +
        " 在验证报告 " + workflow.params.approval_run + " 中记录的相同重合结构。"));
    }
    if (step.result) {
      if (["failed","blocked"].includes(step.status)) {
        const full = step.result.trim();
        const lines = full.split(/\r?\n/);
        let tip = lines[0];
        if (workflow.skill === "mlip-compare" && /conventions: expected a mapping/.test(full)
            && /test_sets: expected a non-empty list/.test(full)) {
          tip = "选中的 YAML 缺少测试集和参考字段。请选择预测目录里的 compare.yaml，或在预测目录新建计划并起草配置。";
        }
        if (tip.length > 220) tip = tip.slice(0, 220) + "…";
        item.append(node("p", "guided-failure", tip));
        if (tip !== full) {
          const details = node("details");
          details.append(node("summary", "", "完整错误"), node("pre", "", full));
          item.append(details);
        }
      } else item.append(node("p", "", step.result));
    }
    if (step.id === "search" && workflow.matches?.length) {
      const details = node("details");
      details.append(node("summary", "", "查看找到的文件（" + workflow.matches.length + "）"),
        node("pre", "", workflow.matches.join("\n")));
      item.append(details);
    }
    const command = step.command || (step.id === "run" ? workflow.command : "");
    if (command && (step.id === workflow.current || step.status !== "pending")) {
      if (step.id === workflow.current && step.id === "run") {
        item.append(node("pre", "", command));
      } else {
        const details = node("details");
        details.append(node("summary", "", "查看命令"), node("pre", "", command));
        item.append(details);
      }
    }
    if (step.job_id) {
      const log = node("button", "source-btn", "查看运行日志");
      log.type = "button";
      log.addEventListener("click", () => showLog(step.job_id));
      item.append(log);
    }
    if (step.confirmed && step.id !== workflow.current) {
      const times = ["确认于 " + timeFmt(step.confirmed)];
      if (step.finished) times.push("结束于 " + timeFmt(step.finished));
      item.append(node("small", "guided-time", times.join(" · ")));
    }
    if (step.attempts?.length) {
      const retries = node("details");
      retries.append(node("summary", "", "之前的确认记录（" + step.attempts.length + "）"));
      for (const attempt of step.attempts) {
        retries.append(node("p", "", timeFmt(attempt.confirmed) + " · " + (stepLabels[attempt.status] || attempt.status)),
          node("p", "", attempt.result));
        if (attempt.job_id) {
          const log = node("button", "source-btn", "查看这次运行日志");
          log.type = "button";
          log.addEventListener("click", () => showLog(attempt.job_id));
          retries.append(log);
        }
      }
      item.append(retries);
    }
    return item;
  }
  function renderSteps() {
    const list = $("guided-steps");
    const steps = workflow.steps;
    const current = currentStep();
    list.replaceChildren();
    if (current) {
      const card = stepView(current);
      card.classList.add("guided-current");
      card.prepend(node("small", "guided-count", "第 " + (steps.indexOf(current) + 1) + " 步，共 " + steps.length + " 步"));
      list.append(card);
    } else {
      list.append(node("li", "guided-terminal", flowLabels[workflow.state] || workflow.state));
    }
    const other = steps.filter(step => step !== current);
    if (!other.length) return;
    const row = node("li");
    const details = node("details", "guided-history-details");
    details.append(node("summary", "", current ? "查看其余步骤" : "查看执行记录"));
    const timeline = node("ol");
    for (const step of other) timeline.append(stepView(step));
    details.append(timeline);
    row.append(details);
    list.append(row);
  }
  function renderComparisons(area, previousConfig, previousOverlap) {
    const options = workflow.comparisons;
    const field = node("label", "form-field", "这次使用的模型和测试集");
    const select = node("select");
    select.dataset.field = "config";
    select.required = true;
    select.append(option("", "请选择模型和测试集"));
    for (const item of options) {
      const modelNames = item.models.map(model => model.name).join("、");
      const testNames = item.tests.map(test => test.name).join("、");
      select.append(option(item.config, modelNames + " · " + testNames + (options.length > 1 ? " · " + item.config : "")));
    }
    const saved = previousConfig || workflow.selected_config;
    select.value = options.some(o => o.config === saved) ? saved : options.length === 1 ? options[0].config : "";
    field.append(select);
    // A single option appears in the confirmation card; reserve the dropdown for a real choice.
    if (options.length === 1) field.hidden = true;
    const card = node("div", "guided-comparison");
    function show(keep) {
      card.replaceChildren();
      const item = options.find(o => o.config === select.value);
      if (!item) return;
      for (const model of item.models) {
        const name = node("p", "", "模型　" + model.path.split("/").pop());
        name.title = model.path;
        card.append(name);
      }
      for (const test of item.tests) {
        const title = test.path.split("/").pop() + (Number.isInteger(test.count) ? " · " + test.count + " 个结构" : "");
        const name = node("p", "", "测试集　" + title);
        name.title = test.path;
        card.append(name);
      }
      card.append(node("p", "", "预测工作目录　" + item.folder));
      const details = node("details");
      details.append(node("summary", "", "查看文件路径"), node("p", "", "比较配置　" + item.config));
      for (const file of [...item.models, ...item.tests]) details.append(node("p", "", file.path));
      if (item.overlap) details.append(node("p", "", "重合验证报告　" + item.overlap.validation));
      card.append(details);
      if (item.overlap && workflow.action === "execute" && !workflow.overlap_specified) {
        const label = node("label", "guided-trust");
        const toggle = node("input");
        toggle.type = "checkbox";
        toggle.dataset.knownOverlap = "yes";
        toggle.checked = Boolean(keep);
        label.append(toggle, document.createTextNode("包含此前核对的 " + item.overlap.count + " 个重合结构作探索性复测"));
        card.append(label, node("p", "", "勾选后，误差会包含训练或验证中出现过的结构。保持未勾选时，正式验证会因重合而停止。"));
      }
      if (item.warning) card.append(node("p", "", item.warning));
    }
    select.addEventListener("change", () => show(false));
    area.append(field, card);
    show(previousConfig === select.value && previousOverlap);
  }

  function renderChoices(action) {
    const area = $("guided-choices");
    const previous = Object.fromEntries([...area.querySelectorAll("select")].map(select => [select.dataset.field, select.value]));
    const previousOverlap = area.querySelector("[data-known-overlap]")?.checked;
    const draftValues = {};
    for (const input of area.querySelectorAll("[data-draft]")) draftValues[input.dataset.draft] = input.type === "checkbox" ? input.checked : input.value;
    const detailsOpen = Boolean(area.querySelector("details")?.open);
    area.replaceChildren();
    if ((openingDraft || workflow.current === "draft") && ["waiting","blocked"].includes(workflow.state)) {
      renderDraftInputs(area, {...workflow.draft_inputs, ...draftValues}, detailsOpen);
      return;
    }
    if (workflow.current !== "check" || !["waiting","blocked"].includes(workflow.state)) return;
    if (workflow.comparisons?.length) {
      renderComparisons(area, previous.config, previousOverlap);
      return;
    }
    for (const [key, paths] of Object.entries(workflow.candidates || {})) {
      if (!Array.isArray(paths) || !paths.length) continue;
      const field = action?.fields.find(f => f.key === key);
      const title = field?.label || key;
      const label = node("label", "form-field", title);
      const select = node("select");
      select.required = true;
      select.dataset.field = key;
      select.append(option("", "请选择要检验的文件"), ...paths.map(path => option(path, path)));
      const saved = previous[key] || workflow.params?.[key];
      select.value = paths.includes(saved) ? saved : paths.length === 1 ? paths[0] : "";
      label.append(select);
      area.append(label);
    }
  }
  function renderDraftInputs(area, inputs, detailsOpen) {
    area.append(node("p", "", "核对要读取的模型和测试集。确认起草后，将先显示完整 YAML 供你审阅。"));
    function addField(parent, key, title, required = false) {
      const label = node("label", "form-field", title);
      const row = node("span", "guided-location");
      const input = node("input");
      input.dataset.draft = key;
      input.value = inputs[key] ?? "";
      input.required = required;
      row.append(input);
      if (["model", "test", "pool"].includes(key)) {
        const pick = node("button", "btn soft", "选文件");
        pick.type = "button";
        pick.addEventListener("click", async () => {
          const path = await chooseLocalPath({kind:"file", start:input.value || workflow.folder, title:"选择" + title});
          if (path) input.value = path;
        });
        row.append(pick);
      }
      label.append(row);
      parent.append(label);
    }
    addField(area, "model", "预测使用的模型文件", true);
    addField(area, "test", "带参考值的测试集", true);
    const detail = node("details", "guided-advanced");
    detail.open = detailsOpen;
    detail.append(node("summary", "", "参考字段与训练来源（可选）"));
    const fields = {energy_key:"能量字段", forces_key:"力字段", stress_key:"应力字段", device:"计算设备",
      pool:"原始训练数据池", method:"训练方法", seed:"训练种子", stress_unit:"应力单位", stress_sign:"应力符号",
      vasp_energy_kind:"VASP 能量类型", energy_reference:"能量基准", energy_unit:"能量单位", forces_unit:"力单位"};
    for (const [key,label] of Object.entries(fields)) addField(detail, key, label);
    const trustedLabel = node("label", "guided-trust");
    const trusted = node("input");
    trusted.type = "checkbox";
    trusted.dataset.draft = "trusted";
    trusted.checked = inputs.trusted === true;
    trustedLabel.append(trusted, document.createTextNode("我确认这个外部模型文件的来源可信"));
    detail.append(trustedLabel);
    area.append(detail);
  }
  function render() {
    const review = Boolean(workflow);
    $("guided-review").hidden = !review;
    $("guided-form").hidden = review;
    if (review) {
      const skill = skillById(workflow.skill);
      const action = skill?.actions.find(item => item.id === workflow.action);
      $("guided-summary").textContent = workflow.summary || "执行计划";
      $("guided-overview").replaceChildren();
      addInfo("进度", flowLabels[workflow.state] || workflow.state);
      addInfo("计划来源", workflow.request_id ? "DeepSeek" : "本机工作台");
      addInfo("工作目录", workflow.folder);
      addInfo("Skill", skill?.name || workflow.skill);
      addInfo("使用说明", workflow.guide);
      addInfo("最终操作", action?.name || workflow.action);
      if (Object.keys(workflow.params || {}).length) {
        const values = Object.entries(workflow.params).filter(([,v]) => v !== "").map(([k,v]) => {
          const field = action?.fields.find(f => f.key === k);
          return (field?.label || k) + " = " + v;
        });
        addInfo("操作参数", values.join("　"));
      }
      if (workflow.hints?.length) addInfo("查找条件", workflow.hints.join("、"));
      let location = $("guided-active-location");
      if (!location) {
        location = node("p", "guided-active-location");
        location.id = "guided-active-location";
        $("guided-summary").after(location);
      }
      location.textContent = (workflow.requested_folder && ["search","check"].includes(workflow.current)
        && !workflow.selected_config ? "起始目录　" : "工作目录　") + workflow.folder;
      renderSteps();
      $("guided-result").replaceChildren();
      if (workflow.draft?.text) {
        const preview = node("details", "guided-config-preview");
        preview.open = workflow.current === "write";
        preview.append(node("summary", "", "配置草稿 · " + workflow.draft.path), node("pre", "", workflow.draft.text));
        $("guided-result").append(preview);
      }
      const result = workflow.comparison_result;
      if (result) {
        const box = $("guided-result");
        box.append(node("h4", "", "预测结果"));
        for (const line of resultLines(result)) box.append(node("p", "", line));
        window.jobOutputs?.showGuided(box, result);
      }
      renderChoices(action);
    }
    updateControls();
  }
  function adopt(w) {
    if (!w || !w.id || !Array.isArray(w.steps)) throw Error("服务返回的计划格式不完整。");
    if (workflow?.id !== w.id || workflow?.current !== w.current) {
      openingDraft = false;
      $("guided-choices").replaceChildren();
    }
    workflow = w;
    recent = [w, ...recent.filter(item => item.id !== w.id)];
    rememberId(w.id);
    renderHistory();
    render();
    if (chatTracking(w)) showChatStatus(w);
  }
  function draft(reset = false) {
    serial++;
    clearTimeout(timer);
    workflow = null;
    openingDraft = false;
    chatInstruction = "";
    detectedAction = null;
    $("guided-ask").hidden = true;
    lastRequestId = "";
    rememberId("");
    fillDraft(reset);
    renderHistory();
    render();
    feedback("guided-notice");
    feedback("guided-error");
  }
  function schedulePoll() {
    clearTimeout(timer);
    if (!workflow || !dialog.open || document.hidden || busy || !["running","waiting","blocked"].includes(workflow.state)) return;
    timer = setTimeout(() => readWorkflow(workflow.id, false), workflow.state === "running" ? 1500 : 6000);
  }
  async function readWorkflow(id, selecting) {
    const request = ++serial;
    if (selecting) { busy = true; updateControls(); }
    try {
      const {workflow:w} = await api("/api/guided/get?id=" + encodeURIComponent(id));
      if (request !== serial) return;
      if (selecting || workflow?.id !== id || w.revision !== workflow.revision || w.state !== workflow.state) adopt(w);
      if (selecting) { feedback("guided-error"); feedback("guided-notice"); }
    } catch (e) {
      if (request === serial) {
        feedback("guided-error", "读取计划失败：" + e.message);
        renderHistory();
      }
    } finally {
      if (request === serial) {
        if (selecting) { busy = false; updateControls(); }
        schedulePoll();
      }
    }
  }
  async function openPanel() {
    if (!dialog.open) dialog.showModal();
    if (busy) return;
    fillDraft(false);
    if (!workflow && !$("guided-instruction").value.trim()) $("guided-instruction").value = $("question").value.trim();
    render();
    const request = ++serial;
    try {
      const data = await api("/api/guided/list");
      if (request !== serial || !dialog.open) return;
      recent = data.workflows;
      renderHistory();
      const id = workflow?.id || selectedId();
      if (id && recent.some(w => w.id === id)) await readWorkflow(id, true);
    } catch (e) {
      if (request === serial) feedback("guided-error", "读取计划列表失败：" + e.message);
    }
  }
  async function change(endpoint, payload, pending, recover) {
    if (busy) return;
    busy = true;
    serial++;
    clearTimeout(timer);
    feedback("guided-error");
    feedback("guided-notice", pending);
    updateControls();
    try {
      const {workflow:w} = await api("/api/guided/" + endpoint, payload);
      adopt(w);
      if (endpoint === "plan" && chatInstruction) {
        window.deepSeekUI.planned(payload.instruction, w);
        rememberChatPlan(w.id);
        showChatStatus(w);
        if ($("question").value.trim() === chatInstruction) $("question").value = "";
        chatInstruction = "";
        $("guided-ask").hidden = true;
      }
      if (w.steps.some(step => step.job_id)) pollJobs();
      feedback("guided-notice");
    } catch (e) {
      feedback("guided-notice");
      lastRequestId = e.requestId || "";
      feedback("guided-error", endpoint === "plan" && e.status === 422
        ? "请在指令中补充以下信息，再生成计划：" + e.message : e.message);
      if (recover) await readWorkflow(recover, false);
    } finally {
      busy = false;
      updateControls();
      schedulePoll();
    }
  }
  $("open-guided").addEventListener("click", () => {
    const folder = target(), detection = window.inputSkillAgent?.current?.(folder);
    const question = $("question").value.trim();
    if (detection?.skill && (!question || /(?:按|依据|根据|用).{0,25}\bINPUT\b.{0,25}(?:运行|执行|提交)/i.test(question))) {
      startFromChat(question || "按当前目录的 INPUT 分步运行", detection.skill, folder, detection);
    } else {
      openPanel();
    }
  });
  $("guided-ask").addEventListener("click", () => {
    $("question").value = $("guided-instruction").value;
    $("chat-mode").value = "chat";
    dialog.close();
    $("question").focus();
  });
  $("guided-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => { clearTimeout(timer); scheduleChatPoll(); });
  $("chat-dialog").addEventListener("close", () => clearTimeout(chatTimer));
  document.addEventListener("visibilitychange", schedulePoll);
  document.addEventListener("visibilitychange", scheduleChatPoll);
  $("guided-logs").addEventListener("click", () => window.deepSeekUI.openLog(workflow?.request_id || lastRequestId));
  $("guided-settings").addEventListener("click", () => {
    dialog.close();
    window.deepSeekUI.openChat();
    $("chat-settings").open = true;
    $("api-key").focus();
  });
  $("guided-browse").addEventListener("click", async () => {
    const path = await chooseLocalPath({kind:"dir", start:$("guided-folder").value.trim(), title:"选择 Skill 工作目录"});
    if (path) $("guided-folder").value = path;
  });
  history.addEventListener("change", () => {
    if (history.value) readWorkflow(history.value, true); else draft(true);
  });
  $("guided-new").addEventListener("click", () => draft(true));
  $("guided-form").addEventListener("submit", event => {
    event.preventDefault();
    if (busy) return;
    const instruction = $("guided-instruction").value.trim(), folder = $("guided-folder").value.trim();
    if (!instruction || !folder) { feedback("guided-error", "请填写指令和目录路径。"); return; }
    lastRequestId = "";
    const skill = $("guided-skill").value;
    const resolved = detectedAction?.skill === skill && detectedAction.folder === folder && detectedAction.instruction === instruction
      ? {action:detectedAction.action, params:detectedAction.params, input_routed:true} : {};
    change("plan", {...keyPayload(), model:$("chat-model").value.trim(), folder, skill, instruction, ...resolved},
      "正在生成分步计划…");
  });
  $("guided-approval").addEventListener("submit", event => {
    event.preventDefault();
    const step = currentStep();
    if (busy || !step || !["waiting","blocked"].includes(workflow.state)) return;
    const choices = Object.fromEntries([...$("guided-choices").querySelectorAll("select[data-field]")].map(s => [s.dataset.field, s.value]));
    const keepOverlap = $("guided-choices").querySelector("[data-known-overlap]");
    if (keepOverlap?.checked) choices.include_overlap = true;
    for (const input of $("guided-choices").querySelectorAll("[data-draft]")) {
      const val = input.type === "checkbox" ? input.checked : input.value.trim();
      if (val !== "" && val !== false || Object.hasOwn(workflow.draft_inputs || {}, input.dataset.draft)) {
        choices[input.dataset.draft] = val;
      }
    }
    const stepId = openingDraft ? "draft" : step.id;
    change("confirm", {id:workflow.id, step:stepId, revision:workflow.revision, choices},
      "正在处理本次确认…", workflow.id);
  });
  $("guided-draft-config").addEventListener("click", () => {
    if (busy || !workflow?.can_draft) return;
    openingDraft = true;
    render();
    $("guided-choices").querySelector("input")?.focus();
  });
  $("guided-cancel").addEventListener("click", () => {
    if (busy || !workflow || !window.confirm("取消这个计划和后续待确认的步骤？")) return;
    change("cancel", {id:workflow.id, revision:workflow.revision}, "正在取消计划…", workflow.id);
  });
})();

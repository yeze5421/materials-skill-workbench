"use strict";

const $ = id => document.getElementById(id);
const ns = "http://www.w3.org/2000/svg";
const state = {skills: [], roots: [], entries: [], jobs: [], files: [], folder: "", parent: "",
  selectedPath: "", selectedKind: "", skill: "", action: "", entryId: "", tab: "entries",
  dirRequest: 0, fileRequest: 0, logId: "", logRequest: 0, busy: false, chat: [], jobsBusy: false};
const statusText = {queued:"排队中", pending:"等待中", starting:"启动中", running:"运行中",
  stopping:"停止中", stopped:"已停止", cancelled:"已取消", canceled:"已取消", completed:"已完成",
  complete:"已完成", success:"已完成", succeeded:"已完成", finished:"已结束", failed:"失败",
  error:"失败", interrupted:"已中断", lost:"已中断", unknown:"状态未知"};
const activeStatuses = new Set(["queued","pending","starting","running","stopping"]);
let toastTimer;
let compareReview = null;
let compareFolder = "";
function node(tag, cls, text) {
  const el = document.createElement(tag); if (cls) el.className = cls;
  if (text !== undefined && text !== null) el.textContent = String(text); return el;
}
function icon(id, cls="") {
  const svg = document.createElementNS(ns,"svg"); svg.setAttribute("class","icon " + cls);
  svg.setAttribute("aria-hidden","true");
  const use = document.createElementNS(ns,"use"); use.setAttribute("href","#i-" + id);
  svg.append(use); return svg;
}
function button(cls, title, graphic) {
  const el=node("button",cls); el.type="button"; el.title=title; el.setAttribute("aria-label",title);
  if(graphic) el.append(icon(graphic)); return el;
}
function toast(message) {
  $("toast").textContent=message; $("toast").hidden=false;
  clearTimeout(toastTimer); toastTimer=setTimeout(() => { $("toast").hidden=true; },3500);
}
function feedback(id,message="") { $(id).textContent=message; $(id).hidden=!message; }
async function api(url, payload, signal) {
  const settings = payload === undefined ? {cache:"no-store"} :
    {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)};
  if (signal) settings.signal = signal;
  const response = await fetch(url,settings);
  let data; try { data=await response.json(); } catch { throw Error("服务返回了无法读取的响应（" + response.status + "）。"); }
  if (!response.ok || data.error) {
    const error = Error(data.error || "请求失败（" + response.status + "）。");
    error.status = response.status;
    error.requestId = data.id;
    throw error;
  }
  return data;
}
function shortPath(p) { return String(p || "").replace(/[\\/]+$/,"").split(/[\\/]/).pop() || p || ""; }
function target() { return state.selectedKind==="dir" ? state.selectedPath : state.folder; }
function compareSource() {
  return state.selectedKind === "file" && /(?:\.model$|(?:^|\/)compare[^/]*\.ya?ml$)/i.test(state.selectedPath)
    ? state.selectedPath : target();
}
function currentSkill() { return state.skills.find(s=>s.id===state.skill); }
function currentAction() { return (currentSkill()?.actions || []).find(a=>a.id===state.action); }
function status(job) { return job.stop_requested && activeStatuses.has(job.status) ? "正在停止" : (statusText[job.status] || job.status || "状态未知"); }
function timeFmt(value) {
  if (value===null || value===undefined || value==="") return "—";
  const d=new Date(typeof value==="number" ? value*1000 : value);
  if (Number.isNaN(d.getTime())) return String(value);
  return d.toLocaleString("zh-CN",{month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit",hour12:false});
}
function sizeFmt(n) {
  if (typeof n!=="number" || n<0) return "—";
  if (n<1024) return n+" B";
  if (n<1048576) return (n/1024).toFixed(1)+" KB";
  if (n<1073741824) return (n/1048576).toFixed(1)+" MB";
  return (n/1073741824).toFixed(1)+" GB";
}
function service(label, css) {
  $("service").className="service "+css; $("service").querySelector("span").textContent=label;
}
function setTab(tab) {
  state.tab=tab;
  for (const key of ["entries","jobs"]) {
    $("tab-"+key).classList.toggle("on",tab===key);
    $("tab-"+key).setAttribute("aria-pressed",String(tab===key));
  }
  renderNav();
}
function renderNav() {
  $("entry-count").textContent=state.entries.length; $("job-count").textContent=state.jobs.length;
  const parent=$("nav-items"); parent.replaceChildren();
  const entriesMode=state.tab==="entries", records=entriesMode?state.entries:state.jobs;
  if (!records.length) {
    const empty=node("div","nav-empty"); empty.append(node("strong","",entriesMode?"尚无已保存的连接":"尚无运行记录"),
      node("span","",entriesMode?"在运行设置中可保存常用连接。":"运行后可在这里查看日志。"));
    parent.append(empty); return;
  }
  for (const item of records) {
    const skill=state.skills.find(s=>s.id===item.skill), action=skill?.actions?.find(a=>a.id===item.action);
    const title=item.skill==="structure-projection" ? "结构二维图 · "+(item.params?.material || "生成图像") :
      (skill?.name || item.skill || "任务")+" · "+(action?.name || item.action || "");
    const row=node("div","nav-row"+(entriesMode&&item.id===state.entryId?" on":""));
    const main=button("nav-main",title+"\n"+(item.folder||""),entriesMode?"link":"clock");
    const info=node("span");
    info.append(node("strong","",title),node("small","",entriesMode ? (shortPath(item.folder)||item.folder) :
        status(item)+" · "+timeFmt(item.created)));
    main.append(info); main.addEventListener("click",()=>{
      if(entriesMode) useEntry(item);
      else if(item.skill==="structure-projection") window.structureProjection.open(item.params,item);
      else showLog(item.id);
    }); row.append(main);
    if(entriesMode) {
      const remove=button("icon-btn","移除保存的连接","trash");
      remove.addEventListener("click",async()=>{
        if (!window.confirm("移除这个已保存的连接？\n"+title+"\n"+item.folder)) return;
        try { await api("/api/remove",{id:item.id}); state.entries=state.entries.filter(e=>e.id!==item.id);
          if(state.entryId===item.id) state.entryId=""; renderNav(); toast("已移除连接"); }
        catch(e) { toast(e.message); }
      }); row.append(remove);
    }
    parent.append(row);
  }
}
function renderRoots() {
  const area=$("roots"); area.replaceChildren();
  for(const root of state.roots) {
    const el=button("root-btn",root.path,"folder");
    el.append(node("span","",root.label || shortPath(root.path)));
    el.addEventListener("click",()=>openDirectory(root.path)); area.append(el);
  }
}
function renderTarget() {
  window.inputSkillAgent?.locationChanged(target());
  $("file-organize").disabled = !state.selectedPath;
  $("prepare-finetune").hidden = state.skill !== "mace_Fine-tuning_omat";
  $("prepare-finetune").disabled = !target() || state.busy;
  $("new-folder").disabled = $("upload-files").disabled = !target();
  $("target-dir").textContent=target() || "请选择目录"; $("target-dir").title=target();
  $("review-folder").textContent=target() || "请选择目录";
  const ready=Boolean(target() && currentAction() && !state.busy);
  $("next-action").disabled = !ready;
  const unresolved = compareReview && (compareReview.loading || compareReview.needsChoice);
  for(const id of ["preview","connect","run"]) $(id).disabled = !ready || Boolean(unresolved);
  $("close-run").disabled = $("browse-run-source").disabled = state.busy;
  $("action").disabled = state.busy || !currentAction();
  for (const field of $("params").querySelectorAll("input, select, textarea, button")) field.disabled = state.busy;
  for (const field of $("compare-quick").querySelectorAll("input, select, button")) field.disabled = state.busy;
}
function invalidateConnection() {
  state.entryId=""; $("command-panel").hidden=true; feedback("actions-error"); renderNav(); renderTarget();
}
function renderFiles(truncated=false) {
  const body=$("files"); body.replaceChildren();
  let dirs=0,files=0;
  for(const item of state.files) {
    const isDir=item.kind==="dir"; if(isDir) dirs++; else files++;
    const row=node("tr"); row.tabIndex=0; row.classList.toggle("selected",state.selectedPath===item.path);
    const name=node("td"), wrap=node("div","file-name");
    wrap.append(icon(isDir?"folder":"file",isDir?"dir":"file"),node("span","",item.name));
    name.title=item.name; name.append(wrap); row.append(name,node("td","",isDir?"—":sizeFmt(item.size)),node("td","",timeFmt(item.mtime)));
    const cmd=node("td"), open=button("icon-btn table-open",isDir?"进入 "+item.name:"预览 "+item.name,"chevron");
    const enter=()=>isDir?openDirectory(item.path):showFile(item);
    open.addEventListener("click",event=>{event.stopPropagation();enter();}); cmd.append(open); row.append(cmd);
    const select=()=>{state.selectedPath=item.path;state.selectedKind=item.kind;
      body.querySelector(".selected")?.classList.remove("selected");row.classList.add("selected");
      $("selection-hint").textContent=isDir?"已选为目标目录":"双击预览文件";invalidateConnection();};
    row.addEventListener("click",select); row.addEventListener("dblclick",enter);
    row.addEventListener("keydown",event=>{if(event.target!==row)return;
      if(event.key==="Enter"){event.preventDefault();enter();} if(event.key===" "){event.preventDefault();select();}});
    body.append(row);
  }
  $("files-empty").hidden=state.files.length>0; $("files-empty").textContent="这个目录是空的";
  $("file-count").textContent=dirs+" 个文件夹 · "+files+" 个文件"+(truncated?" · 仅显示部分项目":"");
}
async function openDirectory(path, preserve=false) {
  if (!path) return false;
  const request=++state.dirRequest; feedback("file-error");
  try {
    const data=await api("/api/files?path="+encodeURIComponent(path)); if(request!==state.dirRequest) return false;
    const same=state.folder===data.path;
    state.folder=data.path;state.parent=data.parent;state.files=data.items||[];
    const keep=preserve && same && state.files.some(item=>item.path===state.selectedPath);
    if(!keep){state.selectedPath="";state.selectedKind="";}
    if(!preserve || !same) invalidateConnection();
    $("address").value=state.folder; $("files-title").title=state.folder;
    $("selection-hint").textContent=keep && state.selectedKind==="dir"?"已选为目标目录":"单击选目录，双击打开";
    $("go-up").disabled=!state.parent || state.parent===state.folder;
    renderFiles(data.truncated);renderTarget();
    if (preserve && same) window.inputSkillAgent?.refresh();
    return true;
  } catch(e) {if(request===state.dirRequest){feedback("file-error",e.message);
    if(!state.folder){$("file-count").textContent="目录未载入";$("files-empty").hidden=true;}}return false;}
}
async function showFile(item) {
  $("file-edit").hidden = true;
  const seq=++state.fileRequest;
  $("file-title").textContent=item.name; $("file-path").textContent=item.path; $("file-text").textContent="正在读取…";
  if(!$("file-dialog").open) $("file-dialog").showModal();
  try {const result=await api("/api/file?path="+encodeURIComponent(item.path));
    if(seq===state.fileRequest) $("file-edit").hidden = !result.editable || Boolean(item.is_link);
    if(seq===state.fileRequest) $("file-text").textContent=(result.text || (result.text===""?"（空文件）":""))+
      (result.truncated?"\n\n… 仅显示文件开头":"");}
  catch(e){if(seq===state.fileRequest) $("file-text").textContent=e.message;}
}

function renderSkills() {
  const query=$("skill-search").value.trim().toLowerCase(), area=$("skills");
  const referenceOpen = Boolean(area.querySelector(".reference-list:not(.other-skills)")?.open);
  const otherOpen = Boolean(area.querySelector(".other-skills")?.open);
  area.replaceChildren();
  $("skill-count").textContent=state.skills.length;
  const primary=["mace_Fine-tuning_omat","mace_nep_submit","mlip-compare","mlip-phonon","vasp-gpu-batch","pipeline"];
  const filtered=state.skills.filter(s=>[s.id,s.name,s.description].some(v=>String(v||"").toLowerCase().includes(query)))
    .sort((a,b)=>(primary.includes(a.id)?primary.indexOf(a.id):primary.length)-(primary.includes(b.id)?primary.indexOf(b.id):primary.length));
  if(!filtered.length){area.append(node("div","nav-empty",query?"没有匹配的 Skill":"可以从「添加 Skill」导入本地目录。"));return;}
  const references = node("details", "reference-list");
  references.append(node("summary", "", "资料目录"));
  const others = node("details", "reference-list other-skills");
  others.append(node("summary", "", "其他工具"));
  for(const skill of filtered) {
    const el=button("skill-btn"+(skill.id===state.skill?" on":""),skill.description||skill.name);
    el.setAttribute("aria-label", skill.name || skill.id);
    el.setAttribute("aria-pressed",String(skill.id===state.skill));
    const tile=node("span","skill-icon");
    tile.append(icon(skill.kind==="reference" ? "folder" : "tool"));
    const caption=node("span");
    caption.append(node("strong","",skill.name||skill.id));
    el.append(tile,caption);
    if(skill.id===state.skill)el.append(node("span","skill-check","✓"));
    el.addEventListener("click",()=>{
      const detected=window.inputSkillAgent?.current?.(target());
      window.inputSkillAgent?.manual(target());
      if(detected?.status==="match" && detected.skill===skill.id) chooseSkill(skill.id,detected.action,detected.params);
      else chooseSkill(skill.id);
    });
    (skill.kind==="reference" ? references : primary.includes(skill.id) ? area : others).append(el);
  }
  if(others.children.length>1){
    others.open = Boolean(query) || otherOpen || Boolean(currentSkill() && !primary.includes(currentSkill().id) && currentSkill().kind!=="reference");
    area.append(others);
  }
  if(references.children.length>1){
    references.open = Boolean(query) || referenceOpen || currentSkill()?.kind==="reference";
    area.append(references);
  }
}
function chooseSkill(id, actionId, saved={}) {
  const focusChoice=$("skills").contains(document.activeElement);
  state.skill=id;
  const skill=currentSkill(), actions=skill?.actions||[];
  const compare = id === "mlip-compare";
  closeCompareReview();
  compareFolder = "";
  state.action=actions.some(a=>a.id===actionId)?actionId:(compare && actions.some(a=>a.id==="execute") ? "execute" : actions[0]?.id||"");
  $("next-action").firstChild.textContent = compare ? "用这个模型预测" : "下一步";
  $("run-options").querySelector("summary").hidden = !compare;
  $("run-options").open = true;
  $("review-title").textContent = compare ? "确认预测任务" : "确认运行设置";
  $("run").textContent = compare && state.action === "execute" ? "确认预测" : "确认运行";
  $("chosen-name").textContent=skill?.name || skill?.id || "";
  $("skill-note").textContent=skill?.description || "选择一个 Skill 即可查看用途和运行设置。";
  const reference=skill?.kind==="reference";
  $("browse-source").hidden=!reference || !skill?.path;
  $("browse-source").title=skill?.path || "";
  $("browse-run-source").hidden=!skill?.path;
  for(const id of ["target-box","next-action"]) $(id).hidden=reference;
  const select=$("action");select.replaceChildren();
  for(const a of actions){ const option=node("option","",a.name||a.id);option.value=a.id;select.append(option);}
  if(!actions.length){const opt=node("option","","暂无可运行操作");opt.value="";select.append(opt);}
  select.value=state.action;select.disabled=!actions.length;
  const search=$("skill-search").value.trim().toLowerCase();
  if(skill && search && ![skill.id,skill.name,skill.description].some(v=>String(v||"").toLowerCase().includes(search))) $("skill-search").value="";
  renderSkills();
  const list=$("skills"), selected=list.querySelector(".skill-btn.on");
  if(selected) {
    if(focusChoice) selected.focus({preventScroll:true});
    const box=list.getBoundingClientRect(), item=selected.getBoundingClientRect();
    if(item.bottom>box.bottom) list.scrollTop+=item.bottom-box.bottom;
    else if(item.top<box.top) list.scrollTop-=box.top-item.top;
  }
  renderParams(saved); invalidateConnection();
}
function closeCompareReview() {
  if (compareReview) {
    clearTimeout(compareReview.timer);
    compareReview.request?.abort();
  }
  compareReview = null;
  $("compare-quick").replaceChildren();
  $("compare-quick").hidden = true;
}
function reviewCompareField(key, value) {
  const input = $("run-param-" + key);
  if (input) input.value = value;
}
function selectCompareOption(option) {
  const review = compareReview;
  review.selected = option || null;
  review.savedScope = null;
  review.needsChoice = !option && review.showChoices;
  // The report and pair belong to a specific config. Clear them together on a new selection.
  for (const key of ["approval_run", "overlap_pair"]) reviewCompareField(key, "");
  if (option) reviewCompareField("config", option.config);
  review.optedIn = false;
  invalidateConnection();
  drawCompareReview();
}
function drawCompareReview() {
  const review = compareReview;
  if (!review) return;
  const area = $("compare-quick");
  area.hidden = false;
  area.replaceChildren();
  if (review.loading) {
    area.append(node("p", "compare-notice", "正在查找此目录对应的模型和测试集…"));
    return;
  }
  const option = review.selected;
  if (review.showChoices) {
    const label = node("label", "form-field", "选择本次预测");
    const select = node("select");
    select.id = "compare-candidate";
    select.append(new Option("请选择模型和测试集", ""));
    for (const candidate of review.options) {
      const model = candidate.models.map(row => shortPath(row.path)).join("、");
      const test = candidate.tests.map(row => shortPath(row.path)).join("、");
      const item = new Option(model + " · " + test + " · " + candidate.config, candidate.config);
      select.append(item);
    }
    select.value = option?.config || "";
    select.addEventListener("change", () => selectCompareOption(review.options.find(row => row.config === select.value)));
    label.append(select);
    area.append(label);
  }
  if (!option) {
    area.append(node("p", "compare-notice", review.message || "请选择已有的比较配置。"));
    return;
  }
  const summary = node("dl", "compare-inputs");
  const paths = node("details", "compare-files");
  paths.append(node("summary", "", "查看完整路径"));
  for (const [label, rows] of [["模型", option.models], ["测试集", option.tests]]) {
    summary.append(node("dt", "", label));
    const list = node("dd");
    for (const row of rows) {
      const display = shortPath(row.path) + (Number.isInteger(row.count) ? "（" + row.count + " 个结构）" : "");
      const name = node("span", "", display);
      name.title = row.path;
      list.append(name);
      paths.append(node("code", "", row.path));
    }
    summary.append(list);
  }
  paths.append(node("code", "", option.config));
  area.append(summary, paths);
  if (option.previous?.folder) {
    const link = node("a", "compare-results-link", "查看已有预测");
    const folder = option.previous.table ? option.previous.table.slice(0, option.previous.table.lastIndexOf("/")) : option.previous.folder;
    link.href = "/?" + new URLSearchParams({folder, skill:"mlip-compare"});
    link.target = "_blank"; link.rel = "noopener";
    link.title = folder;
    area.append(link);
  }
  if (option.warning) area.append(node("p", "compare-notice", option.warning));
  if (state.action === "execute" && (option.overlap || review.savedScope)) {
    const overlap = review.savedScope || option.overlap;
    const note = node("div", "compare-known");
    const label = node("label");
    const allow = node("input");
    allow.type = "checkbox"; allow.checked = review.optedIn;
    allow.id = "compare-accept-overlap";
    const wording = review.savedScope ? "使用已保存的重合范围 " + overlap.pair + "（探索性复测）" :
      "包含已核对的 " + overlap.count + " 个重合结构（探索性复测）";
    label.append(allow, document.createTextNode(wording));
    allow.addEventListener("change", () => {
      review.optedIn = allow.checked;
      reviewCompareField("approval_run", allow.checked ? overlap.report : "");
      reviewCompareField("overlap_pair", allow.checked ? overlap.pair : "");
      invalidateConnection();
    });
    const notice = option.overlap ? "测试集与训练或验证集有重合。默认检查会停止预测；要按原测试集重算，请勾选下方选项。" :
      "这个连接保存了复测范围。要用于本次预测，请重新勾选。";
    note.append(node("p", "", notice), label);
    if (review.savedScope) note.append(node("small", "", overlap.report));
    area.append(note);
  }
}
async function loadCompareOptions(config = "", manual = false) {
  const review = compareReview;
  if (!review) return;
  clearTimeout(review.timer);
  review.request?.abort();
  const request = new AbortController();
  review.request = request;
  review.loading = true;
  review.needsChoice = false;
  drawCompareReview(); renderTarget();
  const query = new URLSearchParams({folder: review.source});
  if (config) query.set("config", config);
  try {
    const context = await api("/api/compare/context?" + query, undefined, request.signal);
    if (request.signal.aborted || review !== compareReview || compareSource() !== review.source) return;
    review.options = context.options || [];
    review.showChoices = context.status === "choose" && review.options.length > 0;
    review.message = context.message;
    review.loading = false;
    if (context.status === "ready" && review.options.length === 1) {
      const option = review.options[0];
      review.selected = option;
      reviewCompareField("config", option.config);
      // A saved connection can contain a prior approval. Require a fresh decision for the recognized pair.
      if ((option.overlap || review.savedScope) && state.action === "execute") {
        for (const key of ["approval_run", "overlap_pair"]) reviewCompareField(key, "");
      }
      review.optedIn = false;
      if (!manual) $("run-options").open = state.action === "check";
      invalidateConnection();
    } else {
      review.selected = null;
      review.needsChoice = review.showChoices;
      $("run-options").open = !review.needsChoice || manual;
    }
  } catch (err) {
    if (request.signal.aborted || review !== compareReview) return;
    review.options = []; review.selected = null; review.showChoices = false;
    review.message = err.message + "。也可以在运行设置中手动选择 YAML。";
    $("run-options").open = true;
  } finally {
    if (review === compareReview && !request.signal.aborted) {
      review.loading = false;
      drawCompareReview(); renderTarget();
    }
  }
}
function compareInputChanged(key) {
  invalidateConnection();
  const review = compareReview;
  if (!review) return;
  if (key === "config") {
    review.savedScope = null;
    if (review.optedIn || review.selected?.overlap) {
      for (const field of ["approval_run", "overlap_pair"]) reviewCompareField(field, "");
    }
    review.request?.abort();
    clearTimeout(review.timer);
    review.selected = null; review.optedIn = false; review.loading = true;
    drawCompareReview(); renderTarget();
    const config = $("run-param-config").value.trim();
    if (config) review.timer = setTimeout(() => loadCompareOptions(config, true), 260);
    else {
      review.loading = false; review.needsChoice = true; review.options = []; review.showChoices = false;
      review.message = "选择预测配置后即可核对模型和测试集。";
      drawCompareReview(); renderTarget();
    }
  } else if (["approval_run", "overlap_pair"].includes(key) && review.selected?.overlap) {
    const overlap = review.savedScope || review.selected.overlap;
    review.optedIn = $("run-param-approval_run").value.trim() === overlap.report &&
                     $("run-param-overlap_pair").value.trim() === overlap.pair;
    drawCompareReview();
  }
}
function renderParams(saved={}) {
  const area=$("params");area.replaceChildren();
  const compare = state.skill === "mlip-compare";
  let overlapDetails;
  for(const field of currentAction()?.fields||[]) {
    const label=node("div","form-field"), title=node("label","",field.label||field.key);
    let input;const type=(field.type||"text").toLowerCase(), value=saved[field.key]??field.default??"";
    if(Array.isArray(field.options)&&field.options.length) {
      input=node("select");
      for(const opt of field.options) {
        const ob=typeof opt==="object" && opt!==null;
        const actual=ob?(opt.value??opt.id??opt.label):opt;
        const option=node("option","",ob?(opt.label??opt.name??actual):actual);option.value=String(actual);
        input.append(option);
      }
      if(value!=="")input.value=String(value);
    } else if(type==="textarea") { input=node("textarea");input.rows=2;input.value=String(value); }
    else {
      input=node("input");
      if(["bool","boolean","checkbox"].includes(type)){
        input.type="checkbox";input.checked=value===true || value==="true" || value===1;label.classList.add("check");
      } else {
        input.type=["int","integer","float","number"].includes(type)?"number":"text";
        if(input.type==="number")input.step=["int","integer"].includes(type)?"1":"any";
        input.value=String(value);input.autocomplete="off";if(field.placeholder)input.placeholder=String(field.placeholder);
      }
    }
    input.dataset.key=field.key;input.dataset.type=type;if(field.required)input.required=true;
    if(field.min!==undefined)input.min=field.min;if(field.max!==undefined)input.max=field.max;
    input.id = "run-param-" + field.key;
    title.htmlFor = input.id;
    label.append(title);
    const overlapField = compare && state.action === "execute" && ["approval_run", "overlap_pair"].includes(field.key);
    if (overlapField && !overlapDetails) {
      overlapDetails = node("details", "compare-overlap");
      overlapDetails.open = Boolean(saved.approval_run || saved.overlap_pair);
      overlapDetails.append(node("summary", "", "保留已核对的重合结构（可选）"),
        node("p", "", "只有已看过验证报告，并决定保留其中的训练或验证重合结构时才填写两项。留空使用默认检查。"));
      area.append(overlapDetails);
    }
    if (compare && (field.key === "config" || field.key === "approval_run")) {
      const isConfig = field.key === "config";
      const row = node("div", "compare-path");
      const browse = node("button", "btn soft", isConfig ? "选择 YAML" : "选择目录");
      browse.type = "button";
      browse.addEventListener("click", async () => {
        let start = target();
        const config = $("run-param-config")?.value.trim();
        if (!isConfig && config?.startsWith("/")) start = config.slice(0, config.lastIndexOf("/")) || "/";
        const path = await chooseLocalPath({kind: isConfig ? "file" : "dir", start,
          title: isConfig ? "选择预测用的比较配置" : "选择上次验证的结果目录"});
        if (path && input.isConnected) {
          input.value = path;
          compareInputChanged(field.key);
        }
      });
      row.append(input, browse);
      label.append(row);
    } else label.append(input);
    (overlapField ? overlapDetails : area).append(label);
    input.addEventListener("input",()=>compareInputChanged(field.key));
  }
}
function params() {
  const result={};
  for(const el of $("params").querySelectorAll("[data-key]")) {
    if(!el.checkValidity()){el.reportValidity();throw Error("请检查参数「"+el.labels[0].textContent+"」。");}
    const type=el.dataset.type;
    if(el.type==="checkbox") result[el.dataset.key]=el.checked;
    else if(["int","integer","number","float"].includes(type) && el.value!=="")result[el.dataset.key]=Number(el.value);
    else result[el.dataset.key]=el.value;
  }
  return result;
}
async function useEntry(item) {
  if(item.skill==="structure-projection"){
    state.entryId=item.id;renderNav();
    window.structureProjection.open(item.params, state.jobs.find(job=>job.entry===item.id));
    return;
  }
  if(!state.skills.some(s=>s.id===item.skill)){toast("该连接使用的技能已移除");return;}
  const loaded=await openDirectory(item.folder);if(!loaded)return;
  window.inputSkillAgent?.manual(target());chooseSkill(item.skill,item.action,item.params || {});state.entryId=item.id;renderNav();renderTarget();
  openRunSettings();
}
async function openRunSettings() {
  const address = $("address").value.trim();
  if (address && address !== state.folder && !await openDirectory(address)) return;
  if (!target() || !currentAction() || state.busy) return;
  feedback("actions-error");
  $("command-panel").hidden = true;
  if (!$("run-dialog").open) $("run-dialog").showModal();
  if (state.skill !== "mlip-compare") {
    $("action").focus();
    return;
  }
  closeCompareReview();
  const source = compareSource();
  if (compareFolder && compareFolder !== source) renderParams();
  compareFolder = source;
  compareReview = {folder:target(), source, options:[], selected:null, optedIn:false, loading:true};
  const savedPair = $("run-param-overlap_pair")?.value.trim();
  const savedReport = $("run-param-approval_run")?.value.trim();
  if (state.entryId && savedPair && savedReport) compareReview.savedScope = {pair:savedPair, report:savedReport};
  $("run-options").open = false;
  const config = $("run-param-config")?.value.trim() || "";
  loadCompareOptions(config === "compare.yaml" ? "" : config);
}
function payload() {
  if(!target()||!currentAction())throw Error("请选择目标目录、技能和操作。");
  return {folder:target(),skill:state.skill,action:state.action,params:params()};
}
function remember(entry) {state.entries=[entry,...state.entries.filter(e=>e.id!==entry.id)];
  state.entryId=entry.id;renderNav();}
async function doAction(which) {
  if(state.busy)return;state.busy=true;feedback("actions-error");
  try {
    const details=payload();
    renderTarget();
    if(which==="preview"){
      const result=await api("/api/preview",details);
      $("command").textContent=Array.isArray(result.command)?result.command.join(" "):String(result.command);
      $("command-panel").hidden=false;return;
    }
    let entry=state.entries.find(e=>e.id===state.entryId);
    if(!entry){entry=(await api("/api/connect",details)).entry;remember(entry);}
    if(which==="connect"){setTab("entries");$("run-dialog").close();toast("已保存目录连接");return;}
    const job=(await api("/api/run",{entry:entry.id})).job;
    state.jobs=[job,...state.jobs.filter(j=>j.id!==job.id)];setTab("jobs");
    $("run-dialog").close();await showLog(job.id);
  }catch(e){
    let message = e.message;
    if (state.skill === "mlip-compare" && message.startsWith("找不到任务输入文件 ")) {
      message = message.replace("请核对任务目录和参数。", "") +
        "点「选择 YAML」打开预测目录里的比较配置，或填写该文件的完整路径。";
    }
    feedback("actions-error", message);
  }finally{state.busy=false;renderTarget();}
}
async function pollJobs() {
  if(state.jobsBusy || document.hidden)return;
  state.jobsBusy=true;
  try {
    const {jobs}=await api("/api/jobs");
    const ended=jobs.some(j=>j.folder===state.folder&&!activeStatuses.has(j.status)&&
       state.jobs.some(old=>old.id===j.id && activeStatuses.has(old.status)));
    state.jobs=jobs;renderNav();window.structureProjection?.refresh(jobs);if(ended)await openDirectory(state.folder,true);
    if($("log-dialog").open && state.logId)await loadLog();
  } catch(e){if($("log-dialog").open)$("log-state").textContent=e.message;}
  finally{state.jobsBusy=false;}
}
async function loadLog() {
  const id=state.logId;if(!id)return;const request=++state.logRequest;
  try {const {job,text}=await api("/api/log?id="+encodeURIComponent(id));
    if(id!==state.logId||request!==state.logRequest)return;
    const box=$("log-text");const bottom=box.scrollHeight-box.scrollTop-box.clientHeight<36;
    const skill=state.skills.find(s=>s.id===job.skill);
    $("log-info").textContent=(skill?.name || job.skill || "")+" · "+(job.folder||"");
    $("log-state").textContent=status(job)+(job.exit_code!==null && job.exit_code!==undefined?" · 退出码 "+job.exit_code:"");
    if (job.status === "failed" && job.skill === "mace_Fine-tuning_omat" && text?.includes("Shared GPU is busy")) {
      $("log-state").textContent += " · 共享 GPU 正忙，本次训练未启动。可在任务监控查看占用，空闲后重新运行。";
    }
    box.textContent=text || "暂无日志输出";
    if(bottom)box.scrollTop=box.scrollHeight;
    $("stop").disabled=!activeStatuses.has(job.status)||job.status==="stopping"||Boolean(job.stop_requested);
  }catch(e){if(request===state.logRequest)$("log-state").textContent=e.message;}
}
async function showLog(id) {
  state.logId=id;$("log-info").textContent="";$("log-state").textContent="正在读取…";
  $("log-text").textContent="";$("stop").disabled=true;
  if(!$("log-dialog").open)$("log-dialog").showModal();await loadLog();
}
async function stopJob() {
  const id=state.logId;if(!id||!window.confirm("停止这个正在运行的任务？"))return;
  $("stop").disabled=true;
  try {await api("/api/stop",{id});await loadLog();await pollJobs();}catch(e){$("log-state").textContent=e.message;}
}

function keyPayload() {const k=$("api-key").value.trim();return k?{key:k}:{};}
function chatLine(role,content) {
  const el=node("div","chat-msg"+(role==="user"?" user":""));el.append(node("strong","",role==="user"?"你":"DeepSeek"),document.createTextNode(content));
  $("chat-thread").append(el);$("chat-thread").scrollTop=$("chat-thread").scrollHeight;return el;
}
function openFolderDialog() {
  const folder = target();
  if (!folder) return;
  $("folder-destination").textContent = folder;
  $("folder-name").value = "";
  feedback("folder-error");
  $("folder-dialog").showModal();
  $("folder-name").focus();
}

async function createFolder(event) {
  event.preventDefault();
  const submit = $("create-folder");
  if (submit.disabled) return;
  submit.disabled = true;
  $("close-folder").disabled = true;
  $("folder-name").readOnly = true;
  feedback("folder-error");
  try {
    const created = await api("/api/mkdir", {
      folder: $("folder-destination").textContent,
      name: $("folder-name").value
    });
    $("folder-dialog").close();
    const opened = await openDirectory(created.path);
    toast(opened ? "已创建并打开 " + created.name : "已创建 " + created.path);
  } catch (error) {
    feedback("folder-error", error.message);
  } finally {
    submit.disabled = false;
    $("close-folder").disabled = false;
    $("folder-name").readOnly = false;
  }
}

const uploadBatch = {phase: "choose", folder: "", rows: [], request: null, cancel: false};

function openUploadDialog() {
  if (!target()) return;
  uploadBatch.folder = target();
  uploadBatch.phase = "choose";
  uploadBatch.cancel = false;
  uploadBatch.rows = [];
  $("upload-destination").textContent = uploadBatch.folder;
  $("upload-picker").hidden = false;
  $("local-files").value = "";
  $("upload-list").replaceChildren();
  $("upload-summary").textContent = "";
  $("start-upload").textContent = "开始上传";
  $("start-upload").disabled = true;
  $("cancel-upload").hidden = true;
  $("close-upload").disabled = false;
  $("upload-dialog").showModal();
}

function showChosenFiles() {
  const list = $("upload-list");
  list.replaceChildren();
  uploadBatch.rows = Array.from($("local-files").files, file => {
    const row = node("li", "upload-item");
    const status = node("span", "upload-state", "待上传");
    const progress = node("progress");
    progress.max = file.size || 1;
    progress.value = 0;
    progress.hidden = true;
    progress.setAttribute("aria-label", file.name + " 上传进度");
    row.append(node("span", "upload-name", file.name), node("span", "upload-size", sizeFmt(file.size)), status, progress);
    list.append(row);
    return {file, row, status, progress};
  });
  $("start-upload").disabled = !uploadBatch.rows.length;
  $("upload-summary").textContent = uploadBatch.rows.length ? "已选择 " + uploadBatch.rows.length + " 个文件" : "";
}

async function uploadFile(folder, item) {
  const {file, status, progress} = item;
  const check = new AbortController();
  uploadBatch.request = check;
  status.textContent = "正在检查目标文件名";
  try {
    await api("/api/upload/check", {folder, name: file.name}, check.signal);
  } catch (error) {
    if (check.signal.aborted) throw new DOMException("已取消文件名检查。", "AbortError");
    throw error;
  }
  if (uploadBatch.cancel) throw new DOMException("已取消上传。", "AbortError");
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    uploadBatch.request = request;
    const query = new URLSearchParams({folder, name: file.name});
    request.open("POST", "/api/upload?" + query);
    request.responseType = "json";
    request.setRequestHeader("Content-Type", "application/octet-stream");
    status.textContent = "上传中";
    progress.hidden = false;
    request.upload.onprogress = event => {
      progress.value = event.loaded;
      status.textContent = event.lengthComputable && event.total
        ? "已传输 " + Math.round(event.loaded * 100 / event.total) + "%" : "已传输 " + sizeFmt(event.loaded);
    };
    request.upload.onload = () => { status.textContent = "正在保存"; };
    request.onload = () => {
      const result = request.response;
      if (request.status >= 200 && request.status < 300 && result?.path) resolve();
      else reject(Error(result?.error || "上传失败（HTTP " + request.status + "）。"));
    };
    request.onerror = () => reject(Error("连接中断，请查看保存位置确认文件状态。"));
    request.onabort = () => reject(Error("传输已中断，请查看保存位置确认文件状态。"));
    request.send(file);
  });
}

async function sendFiles() {
  if (uploadBatch.phase === "done") {
    $("upload-dialog").close();
    return;
  }
  if (uploadBatch.phase !== "choose" || !uploadBatch.rows.length) return;
  const folder = uploadBatch.folder;
  uploadBatch.phase = "sending";
  $("start-upload").disabled = true;
  $("upload-picker").hidden = true;
  $("close-upload").disabled = true;
  $("cancel-upload").hidden = false;
  $("cancel-upload").disabled = false;
  let saved = 0, errors = 0, skipped = 0;
  for (const [index, item] of uploadBatch.rows.entries()) {
    if (uploadBatch.cancel) {
      item.status.textContent = "未上传";
      skipped++;
      continue;
    }
    $("upload-summary").textContent = "正在上传第 " + (index + 1) + " 个，共 " + uploadBatch.rows.length + " 个文件";
    try {
      await uploadFile(folder, item);
      item.row.classList.add("saved");
      item.status.textContent = "已保存";
      saved++;
    } catch (error) {
      if (uploadBatch.cancel && error.name === "AbortError") {
        item.status.textContent = "未上传";
        skipped++;
        continue;
      }
      item.row.classList.add("failed");
      item.status.textContent = error.message;
      errors++;
    } finally {
      item.progress.hidden = true;
      uploadBatch.request = null;
    }
  }
  const summary = ["已保存 " + saved + " 个"];
  if (errors) summary.push("未完成 " + errors + " 个");
  if (skipped) summary.push("未上传 " + skipped + " 个");
  $("upload-summary").textContent = summary.join("，");
  $("cancel-upload").disabled = true;
  await openDirectory(folder, true);
  uploadBatch.phase = "done";
  $("start-upload").textContent = "完成";
  $("start-upload").disabled = false;
  $("cancel-upload").hidden = true;
  $("close-upload").disabled = false;
  $("start-upload").focus();
}

$("new-folder").addEventListener("click", openFolderDialog);
$("folder-form").addEventListener("submit", createFolder);
$("close-folder").addEventListener("click", () => $("folder-dialog").close());
$("folder-dialog").addEventListener("cancel", event => {
  if ($("create-folder").disabled) event.preventDefault();
});
$("upload-files").addEventListener("click", openUploadDialog);
$("local-files").addEventListener("change", showChosenFiles);
$("start-upload").addEventListener("click", sendFiles);
$("close-upload").addEventListener("click", () => $("upload-dialog").close());
$("upload-dialog").addEventListener("cancel", event => {
  if (uploadBatch.phase === "sending") event.preventDefault();
});
$("cancel-upload").addEventListener("click", () => {
  uploadBatch.cancel = true;
  $("cancel-upload").disabled = true;
  uploadBatch.request?.abort();
});

$("address-form").addEventListener("submit",e=>{e.preventDefault();openDirectory($("address").value.trim());});
$("go-up").addEventListener("click",()=>openDirectory(state.parent));
$("refresh").addEventListener("click",()=>openDirectory(state.folder || $("address").value,true));
$("tab-entries").addEventListener("click",()=>setTab("entries"));$("tab-jobs").addEventListener("click",()=>{setTab("jobs");pollJobs();});
$("skill-search").addEventListener("input",renderSkills);
$("browse-source").addEventListener("click",()=>openDirectory(currentSkill()?.path));
$("browse-run-source").addEventListener("click", async () => {
  const path = currentSkill()?.path;
  if(path && await openDirectory(path)) $("run-dialog").close();
  else feedback("actions-error", $("file-error").textContent || "无法打开 Skill 原目录。");
});
$("next-action").addEventListener("click",openRunSettings);
$("close-run").addEventListener("click",()=>$("run-dialog").close());
$("run-dialog").addEventListener("cancel",event=>{if(state.busy)event.preventDefault();});
$("run-dialog").addEventListener("close",()=>{closeCompareReview();renderTarget();});
const narrowNav=window.matchMedia("(max-width: 960px)");
function adaptNav(){ $("nav-disclosure").open=!narrowNav.matches; }
adaptNav();narrowNav.addEventListener("change",adaptNav);
const menus=document.querySelectorAll(".popup-menu");
document.addEventListener("click",event=>{
  for (const menu of menus) {
    if(!menu.contains(event.target) || event.target.closest("button")) menu.open=false;
  }
});
document.addEventListener("keydown",event=>{
  if(event.key!=="Escape") return;
  for (const menu of menus) {
    if(menu.open){menu.open=false;menu.querySelector("summary").focus();}
  }
});
$("action").addEventListener("change",()=>{
  const compare = state.skill === "mlip-compare";
  const saved = compare ? {config: $("run-param-config")?.value} : {};
  state.action=$("action").value;
  renderParams(saved); invalidateConnection();
  $("run").textContent = compare && state.action === "execute" ? "确认预测" : "确认运行";
  if (compareReview) {
    compareReview.optedIn = false;
    drawCompareReview();
  }
});
for(const which of ["preview","connect","run"])$(which).addEventListener("click",()=>doAction(which));
$("close-preview").addEventListener("click",()=>{$("command-panel").hidden=true;});
for(const [id,dialog] of [["close-log","log-dialog"],["close-file","file-dialog"],["close-chat","chat-dialog"]]){
  $(id).addEventListener("click",()=>$(dialog).close());
}
$("log-dialog").addEventListener("close",()=>{state.logId="";state.logRequest++;});
$("file-dialog").addEventListener("close",()=>{state.fileRequest++;});
$("refresh-log").addEventListener("click",loadLog);$("stop").addEventListener("click",stopJob);
$("open-chat").addEventListener("click", () => window.deepSeekUI.openChat());
$("test-key").addEventListener("click", () => window.deepSeekUI.test());
$("chat-send").addEventListener("submit", event => window.deepSeekUI.send(event));
$("question").addEventListener("keydown",event=>{if(event.key==="Enter" && (event.metaKey||event.ctrlKey)){
  event.preventDefault();$("chat-send").requestSubmit();}});
document.addEventListener("visibilitychange",()=>{if(!document.hidden)pollJobs();});
(async function init(){
  renderTarget();
  try {const data=await api("/api/init");state.skills=data.skills||[];state.roots=data.roots||[];
    state.entries=data.entries||[];state.jobs=data.jobs||[];
    state.deepSeekConfigured=Boolean(data.deepseek?.configured);
    $("chat-model").value=data.deepseek?.model || "deepseek-flash";
    $("api-key").placeholder=data.deepseek?.configured?"可留空，使用服务端已配置的密钥":"仅在当前页面使用";
    $("chat-settings").open=!data.deepseek?.configured;service("本地服务","ready");
    const query = new URLSearchParams(window.location.search);
    const initialSkill = state.skills.find(s => s.id === query.get("skill"));
    renderRoots();chooseSkill(initialSkill?.id || "");setTab("entries");
    await openDirectory(query.get("folder") || data.home || state.roots[0]?.path);setInterval(pollJobs,3500);
    if(query.get("workflow")==="1"){
      if(window.workflowCanvas)window.workflowCanvas.open();
      else window.addEventListener("load",()=>window.workflowCanvas?.open(),{once:true});
    }
  }catch(e){service("连接失败","error");feedback("file-error",e.message+" 刷新页面可重试。");}
})();


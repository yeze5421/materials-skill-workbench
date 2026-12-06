"use strict";

(() => {
  const dialog = $("workflow-canvas-dialog"), stage = $("wc-stage"), scroller = $("wc-scroller");
  const uri = "/api/workflow/";
  const statusNames = {ready:"可开始", waiting:"等待上游", active:"执行中", approval:"等你确认", blocked:"需处理", done:"已完成"};
  const confirmations = {search:"确认查找输入", check:"确认检验输入", prepare:"确认准备命令", run:"确认提交运行", draft:"确认起草配置", write:"确认写入配置"};
  const primaryActions = {"mlip-compare":"execute", "mace-wsl-md":"run", "pipeline":"run",
    "mace_Fine-tuning_omat":"train", "mace_nep_submit":"train", "vasp-to-train":"convert"};
  const width = 178, portHeight = 35;
  let graph, selected = "", connecting = "", dirty = false, busy = false, serial = 0, timer = 0;
  let lastMessage = "", savedGraphs = [], moving = null, conflict = false, requestId = "";
  const skills = () => state.skills.filter(s => s.kind === "runnable" && s.actions?.length);
  const skillOf = n => state.skills.find(s => s.id === n.skill);
  const actionOf = n => skillOf(n)?.actions.find(a => a.id === n.action);
  const nodeById = id => graph.nodes.find(n => n.id === id);
  const titleOf = n => n.label || skillOf(n)?.name || n.skill;
  function nodeState(n) {
    if(n.plan?.state==="waiting")return "approval";
    if(n.plan || !dirty)return n.status;
    return graph.edges.some(e=>e.to===n.id) ? "waiting" : "ready";
  }
  const locked = () => Boolean(graph?.started || graph?.nodes.some(n => n.plan));
  const isEditable = () => !busy && !locked();
  function btn(label, cls, handler) {
    const b = node("button", cls, label); b.type = "button"; b.addEventListener("click", handler); return b;
  }
  function option(value, text) { const o = node("option","",text); o.value = value; return o; }
  function svg(tag, attrs) {
    const el = document.createElementNS(ns, tag);
    for (const [k,v] of Object.entries(attrs)) el.setAttribute(k, v);
    return el;
  }
  function fresh(folder) { return {title:"新工作流",folder,nodes:[],edges:[]}; }
  function payload(source = graph) {
    return {id:source.id, revision:source.revision, title:source.title, folder:source.folder,
      nodes:source.nodes.map(n => ({id:n.id,skill:n.skill,action:n.action,folder:n.folder,params:{...n.params},x:n.x,y:n.y,...(n.label?{label:n.label}:{})})),
      edges:source.edges.map(e => ({from:e.from,to:e.to,kind:e.kind}))};
  }
  function storeKey(folder) { return "skill-workbench-workflow:" + folder; }
  function remember() {
    try { sessionStorage.setItem(storeKey(graph.folder),JSON.stringify(dirty ? {draft:payload()} : {id:graph.id})); }
    catch { /* A saved canvas also remains in the workbench history. */ }
  }
  function recall(folder) {
    try { return JSON.parse(sessionStorage.getItem(storeKey(folder)) || "{}"); } catch { return {}; }
  }
  function changed(text) {
    dirty = true; lastMessage = text || ""; remember(); updateControls();
  }
  function setGraph(data, unsaved, focusId = selected) {
    graph=data; dirty=unsaved; connecting="";conflict=false;
    selected=graph.nodes.some(n=>n.id===focusId) ? focusId : graph.nodes[0]?.id || "";
    $("wc-name").value=graph.title || ""; $("wc-location").textContent=graph.folder || "请先选择工作目录";
    $("wc-saved").value=graph.id || "";
    remember(); render();
  }
  function list() {
    const items = $("wc-saved");
    items.replaceChildren(option("","已保存的工作流"), ...savedGraphs.map(g=>option(g.id,g.title+" · "+shortPath(g.folder))));
    items.value = graph?.id || "";
  }
  function palette() {
    const area=$("wc-palette"); area.replaceChildren();
    for(const s of skills()) {
      const b=btn(s.name,"wc-palette-item",()=>add(s.id)); b.prepend(icon("tool"));
      b.dataset.skill=s.id; b.draggable=isEditable(); b.disabled=!isEditable(); b.title=s.description;
      b.addEventListener("dragstart",e=>{e.dataTransfer.setData("application/x-workbench-skill",s.id);e.dataTransfer.effectAllowed="copy";});
      area.append(b);
    }
  }
  function point(event) { const r=stage.getBoundingClientRect();return {x:event.clientX-r.left,y:event.clientY-r.top}; }
  function add(id, position) {
    if(!isEditable()) return;
    const s=skills().find(v=>v.id===id);if(!s)return;
    const detection=window.inputSkillAgent?.current(graph.folder);
    const fromInput=detection?.skill===id;
    const action=s.actions.find(a=>a.id===(fromInput && detection.action || primaryActions[id])) || s.actions[0];
    let x=position?.x ?? (36+220*(graph.nodes.length%3)), y=position?.y ?? (40+112*Math.floor(graph.nodes.length/3));
    while(!position && graph.nodes.some(n=>Math.abs(n.x-x)<width && Math.abs(n.y-y)<72)) y+=105;
    const n={id:"n"+Array.from(crypto.getRandomValues(new Uint8Array(8)),b=>b.toString(16).padStart(2,"0")).join(""),skill:id,action:action.id,folder:graph.folder,
      params:Object.fromEntries(action.fields.map(f=>[f.key,String((fromInput ? detection.params?.[f.key]:undefined) ?? f.default ?? "")])),
      x:Math.max(12,Math.round(x)),y:Math.max(12,Math.round(y))};
    graph.nodes.push(n);selected=n.id;connecting="";changed();render();
    const card=[...$("wc-nodes").children].find(el=>el.dataset.node===n.id);
    card?.scrollIntoView({block:"nearest",inline:"nearest"});
  }
  function removeNode(id) {
    if(!isEditable())return;
    graph.nodes=graph.nodes.filter(n=>n.id!==id);graph.edges=graph.edges.filter(e=>e.from!==id&&e.to!==id);
    if(connecting===id)connecting="";
    selected=graph.nodes[0]?.id || "";changed();render();
  }
  function supportsTable(a,b) { return a?.skill==="mlip-compare" && a.action==="execute" && b?.skill==="pipeline" && ["run","check"].includes(b.action); }
  function wouldCycle(from,to) {
    const remaining=[to],seen=new Set();
    while(remaining.length) { const id=remaining.pop(); if(id===from)return true;
      if(!seen.has(id)){seen.add(id);remaining.push(...graph.edges.filter(e=>e.from===id).map(e=>e.to));}
    }
    return false;
  }
  function connect(from,to) {
    if(!isEditable() || !from || !to)return;
    if(graph.edges.some(e=>e.from===from&&e.to===to)){feedback("wc-error","这两个方块已经按此方向相连。");return;}
    if(wouldCycle(from,to)){feedback("wc-error","这条连线会形成循环。请选择另一个下游方块。");return;}
    const kind=supportsTable(nodeById(from),nodeById(to))?"prediction_table":"order";
    graph.edges.push({from,to,kind});connecting="";selected=to;
    feedback("wc-error");changed();render();
  }
  function select(id) {
    selected=id;
    for(const el of $("wc-nodes").children)el.classList.toggle("selected",el.dataset.node===id);
    inspector();updateControls();
  }
  function bounds() {
    stage.style.width=Math.max(scroller.clientWidth, ...graph.nodes.map(n=>n.x+width+48))+"px";
    stage.style.height=Math.max(scroller.clientHeight, ...graph.nodes.map(n=>n.y+118))+"px";
  }
  function curve(x,y,toX,toY) {
    const bend=Math.max(38,Math.min(170,Math.abs(toX-x)*.5));
    return "M"+x+","+y+" C"+(x+bend)+","+y+" "+(toX-bend)+","+toY+" "+toX+","+toY;
  }
  function arrows(pointer) {
    const parent=$("wc-edges"),defs=svg("defs",{});
    for(const [key,color] of [["order","#75938c"],["data","#007b73"]]) {
      const m=svg("marker",{id:"wc-arrow-"+key,viewBox:"0 0 10 10",refX:8,refY:5,markerWidth:6,markerHeight:6,orient:"auto"});
      m.append(svg("path",{d:"M 0 0 L 9 5 L 0 10 z",fill:color}));defs.append(m);
    }
    parent.replaceChildren(defs);
    for(const edge of graph.edges) {
      const a=nodeById(edge.from),b=nodeById(edge.to);if(!a||!b)continue;
      const data=edge.kind==="prediction_table";
      parent.append(svg("path",{d:curve(a.x+width+7,a.y+portHeight,b.x-10,b.y+portHeight),
        class:data?"wc-line data":"wc-line","marker-end":"url(#wc-arrow-"+(data?"data":"order")+")"}));
    }
    if(connecting && pointer) {
      const a=nodeById(connecting);
      if(a)parent.append(svg("path",{class:"wc-line data","stroke-dasharray":"4 3",d:curve(a.x+width+5,a.y+portHeight,pointer.x,pointer.y)}));
    }
  }
  function pending(id) {
    connecting=id;feedback("wc-error");
    $("wc-hint").textContent=id?"请选择下游方块左侧的连接点。按 Esc 取消。":graph.edges.length
      ?"右侧连到下一个方块左侧。实线传递预测表，虚线等待上游完成。":"从方块右侧连到下一个方块左侧。";
    for(const p of $("wc-nodes").querySelectorAll(".out"))p.classList.toggle("on",p.dataset.owner===id);
    arrows();
  }
  function port(n,input) {
    const p=button("wc-port "+(input?"in":"out"),titleOf(n)+(input?"的输入连接点":"的输出连接点"));
    p.dataset.owner=n.id;p.disabled=!isEditable();
    p.title=input?"输入连接点":"连接到下一步";
    p.addEventListener("click",event=>{
      event.stopPropagation();
      if(input){if(connecting)connect(connecting,n.id);else $("wc-hint").textContent="请先选择上游方块右侧的连接点。";}
      else if(event.detail===0)pending(connecting===n.id?"":n.id);
    });
    if(!input)p.addEventListener("pointerdown",event=>{
      if(!isEditable()||event.button!==0)return;
      event.stopPropagation();event.preventDefault();
      pending(connecting===n.id?"":n.id);
      if(!connecting)return;
      p.setPointerCapture(event.pointerId);
      p.onpointermove=e=>{if(connecting)arrows(point(e));};
      p.onpointerup=e=>{
        p.onpointermove=null;p.onpointerup=null;
        const dest=document.elementFromPoint(e.clientX,e.clientY)?.closest(".wc-port.in");
        if(dest && connecting)connect(connecting,dest.dataset.owner);else arrows();
      };
      p.onpointercancel=()=>{p.onpointermove=null;p.onpointerup=null;pending("");};
    });
    return p;
  }
  function card(n) {
    const el=node("article","wc-block"+(selected===n.id?" selected":"")+(locked()?" readonly":""));
    el.dataset.node=n.id;el.dataset.status=nodeState(n) || "draft";el.tabIndex=0;el.setAttribute("aria-label",titleOf(n)+" "+(actionOf(n)?.name||n.action));
    el.style.left=n.x+"px";el.style.top=n.y+"px";
    el.append(node("strong","",titleOf(n)),node("span","wc-operation",actionOf(n)?.name||n.action),
      node("span","wc-small-status",statusNames[nodeState(n)] || "草稿"),port(n,true),port(n,false));
    el.addEventListener("pointerdown",event=>{
      if(event.button!==0||event.target.closest("button"))return;
      select(n.id);if(!isEditable())return;
      const offset=point(event);moving={id:n.id,x:offset.x-n.x,y:offset.y-n.y,changed:false};
      el.setPointerCapture(event.pointerId);
    });
    el.addEventListener("pointermove",event=>{
      if(moving?.id!==n.id || !isEditable())return;
      const p=point(event),x=Math.max(12,Math.round(p.x-moving.x)),y=Math.max(12,Math.round(p.y-moving.y));
      if(x===n.x && y===n.y)return;
      moving.changed=true;n.x=x;n.y=y;el.style.left=x+"px";el.style.top=y+"px";bounds();arrows();
    });
    function drop(){if(moving?.id===n.id){if(moving.changed)changed();moving=null;}}
    el.addEventListener("pointerup",drop);el.addEventListener("pointercancel",drop);
    el.addEventListener("keydown",e=>{
      if(e.target!==el)return;
      if(e.key==="Enter"||e.key===" "){e.preventDefault();select(n.id);return;}
      const delta={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
      if(delta&&isEditable()){e.preventDefault();select(n.id);n.x=Math.max(12,n.x+12*delta[0]);n.y=Math.max(12,n.y+12*delta[1]);
        el.style.left=n.x+"px";el.style.top=n.y+"px";bounds();arrows();changed();}
    });
    return el;
  }
  function board() {
    $("wc-nodes").replaceChildren(...graph.nodes.map(card));$("wc-empty").hidden=graph.nodes.length>0;
    bounds();pending(connecting);
  }
  stage.addEventListener("dragover",e=>{if(isEditable()&&e.dataTransfer.types.includes("application/x-workbench-skill")){e.preventDefault();e.dataTransfer.dropEffect="copy";}});
  stage.addEventListener("drop",e=>{const id=e.dataTransfer.getData("application/x-workbench-skill");
    if(id&&isEditable()){e.preventDefault();const p=point(e);add(id,{x:p.x-width/2,y:p.y-portHeight});}});
  stage.addEventListener("pointermove",e=>{if(connecting&&!moving)arrows(point(e));});
  stage.addEventListener("click",e=>{if(connecting && !e.target.closest(".wc-block"))pending("");});
  new ResizeObserver(()=>{if(graph&&dialog.open){bounds();arrows();}}).observe(scroller);

  const stepNames = {pending:"待处理",ready:"等你确认",running:"执行中",done:"已完成",failed:"失败",blocked:"需处理",cancelled:"已取消"};
  function field(label, control) {
    const wrapper=node("label","form-field",label);wrapper.append(control);return wrapper;
  }
  function nativeField(n,f) {
    const value=n.params[f.key] ?? f.default ?? "", type=(f.type||"text").toLowerCase();
    let input;
    if(f.options?.length) {
      input=node("select");
      for(const opt of f.options) {
        const value=typeof opt==="object" ? opt.value??opt.id??opt.label : opt;
        input.append(option(value,typeof opt==="object"?opt.label??opt.name??value:value));
      }
      input.value=String(value);
    } else if(type==="textarea") { input=node("textarea");input.rows=2;input.value=String(value); }
    else {
      input=node("input");
      if(["checkbox","bool","boolean"].includes(type)) { input.type="checkbox";input.checked=[true,1,"true","1"].includes(value); }
      else {
        input.type=["int","integer","number","float"].includes(type)?"number":"text";
        if(input.type==="number")input.step=["int","integer"].includes(type)?"1":"any";
        input.value=String(value);input.placeholder=f.placeholder||"";input.autocomplete="off";
      }
    }
    input.disabled=!isEditable();
    input.addEventListener("input",()=>{n.params[f.key]=input.type==="checkbox"?(input.checked?"true":"false"):input.value;changed();});
    return field(f.label||f.key,input);
  }
  function edgeRow(n,e) {
    const other=nodeById(e.from===n.id?e.to:e.from), row=node("div","wc-edge-row");
    if(!other)return row;
    row.append(node("span","",e.from===n.id?"→ "+titleOf(other):"← "+titleOf(other)));
    const mode=node("select");
    mode.setAttribute("aria-label","连线用途");
    mode.append(option("order","顺序依赖"));
    if(supportsTable(nodeById(e.from),nodeById(e.to)) || e.kind==="prediction_table")mode.append(option("prediction_table","传递预测表"));
    mode.value=e.kind;mode.disabled=!isEditable()||mode.options.length===1;
    mode.addEventListener("change",()=>{e.kind=mode.value;changed();arrows();});
    row.append(mode);
    if(isEditable()) {
      const del=button("icon-btn","删除连线","close");
      del.onclick=()=>{graph.edges=graph.edges.filter(x=>x!==e);changed();render();};
      row.append(del);
    }
    return row;
  }
  function runDetails(n,area) {
    const p=n.plan;
    if(n.binding) {
      area.append(node("h4","","本次传入的数据"));
      for(const path of n.binding.tables||[])area.append(node("p","mono",path));
      if(n.binding.input)area.append(node("p","","绘图 INPUT · "+n.binding.input));
      if(n.binding.output_dir)area.append(node("p","","图表目录 · "+n.binding.output_dir));
    }
    if(!p)return;
    area.append(node("h4","","执行记录"));
    if(p.folder && p.folder!==n.folder)area.append(node("p","","实际工作目录 · "+p.folder));
    for(const step of p.steps) {
      const line=node("div","wc-record");
      line.append(node("p","",step.title+" · "+(stepNames[step.status]||step.status)));
      if(step.result) {
        const details=node("details");
        details.open=["failed","blocked"].includes(step.status);
        details.append(node("summary","","查看结果"),node("pre","",step.result));line.append(details);
      }
      if(step.job_id)line.append(btn("运行日志","source-btn",()=>showLog(step.job_id)));
      area.append(line);
    }
    const step=p.steps.find(s=>s.id===p.current),command=step?.command || (step?.id==="run" && p.command);
    if(command)area.append(node("h4","","本步命令"),node("pre","",command));
    area.append(btn("打开节点详情与输入选择","source-btn",()=>window.guidedTask.openChatPlan(p.id)));
  }
  function inspector() {
    const area=$("wc-inspector"), n=nodeById(selected);area.replaceChildren();
    if(!n){area.append(node("p","","选择一个方块，查看操作、输入和执行记录。"));return;}
    const name=node("input");name.value=titleOf(n);name.maxLength=160;name.disabled=!isEditable();
    name.oninput=()=>{n.label=name.value;changed();board();};
    area.append(field("方块名称",name));
    const actions=node("select");
    for(const a of skillOf(n)?.actions||[])actions.append(option(a.id,a.name));
    actions.value=n.action;actions.disabled=!isEditable();
    actions.onchange=()=>{
      n.action=actions.value;
      n.params=Object.fromEntries((actionOf(n)?.fields||[]).map(f=>[f.key,String(f.default??"")]));
      for(const e of graph.edges.filter(e=>e.kind==="prediction_table" && (e.from===n.id||e.to===n.id))) {
        if(!supportsTable(nodeById(e.from),nodeById(e.to)))e.kind="order";
      }
      changed();render();
    };
    area.append(field("操作",actions));
    const folder=node("input");folder.value=n.folder||graph.folder;folder.disabled=!isEditable();folder.setAttribute("aria-label","节点工作目录");
    folder.oninput=()=>{n.folder=folder.value.trim();changed();};
    const paths=node("div","wc-path-field");paths.append(folder);
    if(isEditable())paths.append(btn("选择","btn secondary",async()=>{
      const p=await chooseLocalPath({start:n.folder||graph.folder,kind:"dir",title:"选择节点工作目录"});
      if(p){n.folder=p;folder.value=p;changed();}
    }));
    const folderLabel=node("div","form-field","节点工作目录");folderLabel.append(paths);area.append(folderLabel);
    const files=actionOf(n)?.fields||[];
    for(const f of files)area.append(nativeField(n,f));
    const edges=graph.edges.filter(e=>e.from===n.id||e.to===n.id);
    if(edges.length)area.append(node("h4","","连线"),...edges.map(e=>edgeRow(n,e)));
    if(nodeState(n)==="waiting")area.append(node("p","","所有上游方块成功完成后，可以开始这个节点。"));
    runDetails(n,area);
    if(isEditable())area.append(btn("移除这个方块","source-btn",()=>removeNode(n.id)));
  }
  function updateControls() {
    const n=nodeById(selected),editable=isEditable(),controls=$("wc-run-controls");
    $("wc-name").disabled=!editable;$("wc-save").disabled=!editable||!graph.nodes.length||!dirty;
    $("wc-generate").disabled=!editable;$("wc-prompt").disabled=!editable;$("wc-new").disabled=busy;$("wc-saved").disabled=busy;
    let status=dirty?"草稿 · 待保存":graph.id?"已保存":"新画布";
    if(locked())status="已完成 "+graph.nodes.filter(n=>n.status==="done").length+" / "+graph.nodes.length+" 个节点";
    $("wc-status").textContent=busy?"处理中…":lastMessage?status+" · "+lastMessage:status;
    controls.replaceChildren();
    function control(label,handler,secondary=false) {
      const b=btn(label,"btn "+(secondary?"secondary":"primary"),handler);b.disabled=busy;controls.append(b);
    }
    if(conflict && graph.id)control("读取最新版本",()=>{
      if(!dirty || window.confirm("放弃本页未保存的修改，读取已保存的画布？"))operate(()=>readGraph(graph.id));
    },true);
    if(graph.id && (!dirty || conflict))control("另存副本",copyWorkflow,true);
    if(!n)return;
    if(!n.plan) {
      const waiting=graph.edges.some(e=>e.to===n.id && nodeById(e.from)?.status!=="done");
      if(!waiting && nodeState(n)!=="waiting")control(graph.id&&!dirty?"开始该节点":"保存并开始该节点",()=>activate(n.id));
      return;
    }
    const plan=n.plan, step=plan.steps.find(s=>s.id===plan.current);
    if(["waiting","blocked"].includes(plan.state) && step) {
      const needsChoices=["draft","write"].includes(step.id) || (step.id==="check" &&
        (plan.comparisons?.length || plan.can_draft || Object.values(plan.candidates || {}).some(paths=>paths.length>1))) ||
        (step.id==="run" && plan.params?.overlap_pair);
      if(needsChoices)control("核对并确认"+step.title,()=>window.guidedTask.openChatPlan(plan.id));
      else control((plan.state==="blocked"?"重试 · ":"")+(confirmations[step.id]||"确认"+step.title),()=>confirmStep(n,step));
    } else if(n.status==="done") {
      const next=graph.nodes.find(v=>v.status==="ready");
      if(next)control("选择下一节点",()=>select(next.id));
    }
  }
  function render(){palette();board();inspector();updateControls();}
  async function operate(task) {
    if(busy)return;
    busy=true;++serial;clearTimeout(timer);feedback("wc-error");render();
    let failure;
    try{await task();}
    catch(e){failure=e.message||String(e);if(e.status===409)conflict=true;if(e.requestId)requestId=e.requestId;}
    finally{
      busy=false;render();
      if(failure)feedback("wc-error",failure);
      schedulePoll();
    }
  }
  async function refreshList() {
    savedGraphs=(await api(uri+"list")).workflows;list();
  }
  async function readGraph(id) {
    const result=await api(uri+"get?id="+encodeURIComponent(id));
    setGraph(result.workflow,false);
  }
  async function saveGraph() {
    const value=payload();if(!value.title.trim())throw Error("请填写工作流名称。");
    const result=await api(uri+"save",value);
    setGraph(result.workflow,false);
    await refreshList();
  }
  function activate(id) {
    return operate(async()=>{
      if(dirty||!graph.id)await saveGraph();
      const result=await api(uri+"activate",{id:graph.id,node:id,revision:graph.revision});
      lastMessage="已建立节点计划，请逐步确认。";setGraph(result.workflow,false,id);
    });
  }
  function confirmStep(n,step) {
    return operate(async()=>{
      const result=await api(uri+"confirm",{id:graph.id,node:n.id,revision:graph.revision,
        step:step.id,plan_revision:n.plan.revision});
      lastMessage="";setGraph(result.workflow,false,n.id);
    });
  }
  function copyWorkflow() {
    const copy=payload();delete copy.id;delete copy.revision;copy.title+=" 副本";
    lastMessage="可以修改副本后保存。";setGraph(copy,true);
  }
  function schedulePoll(delay) {
    clearTimeout(timer);
    if(!dialog.open||busy||dirty||!graph?.id||!locked())return;
    const token=serial,id=graph.id;
    timer=setTimeout(async()=>{
      try {
        const {workflow}=await api(uri+"get?id="+encodeURIComponent(id));
        if(token!==serial||!dialog.open||busy||graph.id!==id)return;
        if(JSON.stringify(workflow)!==JSON.stringify(graph))setGraph(workflow,false);
      } catch(e){if(token===serial&&dialog.open)feedback("wc-error",e.message);}
      if(token===serial)schedulePoll();
    },delay??(graph.nodes.some(n=>n.plan?.state==="running")?1800:4600));
  }
  async function generate() {
    const instruction=$("wc-prompt").value.trim();
    if(!instruction){feedback("wc-error","请先写下要做的步骤。");$("wc-prompt").focus();return;}
    return operate(async()=>{
      if(locked())throw Error("请先另存副本，再调整已经启动的工作流。");
      const useAI=$("wc-ai").checked;
      requestId="";
      const body={folder:graph.folder,instruction,use_ai:useAI};
      if(graph.nodes.length)body.graph=payload();
      if(useAI){
        body.model=$("wc-model").value.trim()||$("chat-model").value;
        const key=$("wc-key").value.trim() || keyPayload().key;if(key)body.key=key;
      }
      const {workflow:draft,source,notes,id}=await api(uri+"propose",body);
      requestId=id||"";
      // Keep a saved, editable canvas's identity when revising the draft.
      if(graph.id){draft.id=graph.id;draft.revision=graph.revision;}
      const info=Array.isArray(notes)?notes.join(" "):notes||"";
      lastMessage=[source,info].filter(Boolean).join(" · ");
      setGraph(draft,true);
    });
  }
  async function open(folder) {
    folder=folder||target();
    if(!folder){toast("请先选择工作目录。");return;}
    if(busy){if(!dialog.open)dialog.showModal();return;}
    if(dialog.open && graph.folder===folder)return;
    const previous=recall(folder);lastMessage="";requestId="";feedback("wc-error");
    graph=fresh(folder);selected="";dirty=false;conflict=false;connecting="";if(!dialog.open)dialog.showModal();
    $("wc-location").textContent=folder;$("wc-name").value=graph.title;
    $("wc-key").value="";$("wc-model").value=$("chat-model").value;$("wc-prompt").value="";
    await operate(async()=>{
      await refreshList();
      if(previous.draft){setGraph(previous.draft,true);return;}
      if(previous.id) {
        try{await readGraph(previous.id);return;}catch(e){if(e.status!==404)throw e;}
      }
      setGraph(fresh(folder),false);
    });
  }
  $("open-workflow-canvas").onclick=()=>open();
  $("wc-close").onclick=()=>dialog.close();
  $("wc-api-log").onclick=()=>window.deepSeekUI.openLog(requestId);
  dialog.addEventListener("close",()=>{clearTimeout(timer);$("wc-key").value="";});
  dialog.addEventListener("cancel",e=>{if(connecting){e.preventDefault();pending("");}});
  $("wc-name").oninput=e=>{graph.title=e.target.value;changed();};
  $("wc-new").onclick=()=>{
    if(dirty && !window.confirm("放弃当前未保存的草稿并新建工作流？"))return;
    lastMessage="";$("wc-prompt").value="";setGraph(fresh(target()||graph.folder),false);++serial;clearTimeout(timer);
  };
  $("wc-saved").onchange=e=>{
    const id=e.target.value;
    if(!id || (dirty && !window.confirm("放弃当前未保存的草稿并打开所选工作流？"))){list();return;}
    operate(async()=>{lastMessage="";await readGraph(id);});
  };
  $("wc-save").onclick=()=>operate(async()=>{lastMessage="";await saveGraph();});
  $("wc-prompt-form").onsubmit=e=>{e.preventDefault();generate();};
  $("guided-dialog").addEventListener("close",()=>schedulePoll(0));
  window.workflowCanvas={open,async fromChat(text,folder){
    await open(folder);
    if(!dialog.open || busy)return;
    if(graph.id && !dirty && /(?:新建|创建|搭建).{0,20}(?:工作流|workflow)/i.test(text)){
      lastMessage="";setGraph(fresh(graph.folder),false);
    }
    $("wc-prompt").value=text;
    if(!locked())await generate();
    else feedback("wc-error","当前工作流已启动。请点击「另存副本」，再用这条指令调整草稿。");
  }};
})();


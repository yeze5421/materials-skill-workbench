/* Build the MACE configuration for the directory selected in the workbench. */
(() => {
  "use strict";
  const opener = document.getElementById("prepare-finetune");
  if (!opener) return;
  const dialog = document.createElement("dialog");
  dialog.className = "write-dialog prep-dialog";
  dialog.setAttribute("aria-labelledby", "prep-title");
  dialog.id = "prep-dialog";
  dialog.innerHTML = `
    <div class="dialog-head"><span class="icon-tile"><svg class="icon"><use href="#i-tool"/></svg></span>
      <div><h2 id="prep-title">准备 MACE 微调输入</h2></div>
      <button type="button" id="prep-close" class="icon-btn dismiss" aria-label="关闭"><svg class="icon"><use href="#i-close"/></svg></button></div>
    <form id="prep-form">
      <div class="write-fields prep-fields">
        <div class="write-destination"><span>任务目录</span><code id="prep-folder"></code></div>
        <label class="form-field">数据来源<select id="prep-mode"><option value="existing">使用已有训练和验证划分</option><option value="pool">从一个完整 XYZ 文件建立新划分</option></select></label>
        <div><label class="field-caption" id="prep-source-label" for="prep-source">划分目录</label>
          <div class="prep-path"><input id="prep-source" required autocomplete="off"><button class="btn soft" type="button" id="prep-browse-source">浏览</button></div>
          <small id="prep-source-hint"></small></div>
        <div id="prep-split-settings" hidden class="prep-columns">
          <label class="form-field">验证集比例<input type="number" min="0.000001" max="0.999999" step="any" id="prep-fraction" value="0.2"></label>
          <label class="form-field">划分种子<input type="number" step="1" id="prep-seed" value="123"></label>
          <label class="form-field">新划分文件夹<input id="prep-subfolder" value="data" autocomplete="off"></label>
        </div>
        <label class="form-field">基础模型<select id="prep-model-type"><option value="omat">本机 MACE-OMAT-0 medium</option><option value="custom">选择其他可信的 MACE 权重</option></select></label>
        <div id="prep-model-fields" hidden>
          <label class="field-caption" for="prep-model">模型文件</label>
          <div class="prep-path"><input id="prep-model" autocomplete="off"><button class="btn soft" type="button" id="prep-browse-model">浏览</button></div>
          <label class="form-field">模型 head（单 head 可留空）<input id="prep-head" autocomplete="off"></label>
        </div>
        <div class="prep-columns"><label class="form-field">任务名<input required id="prep-name" autocomplete="off"></label>
          <label class="form-field">保存的配置文件名<input required id="prep-config" value="config.yaml" autocomplete="off"></label></div>
        <details><summary>能量、力和应力字段</summary>
          <div class="prep-columns"><label class="form-field">能量（eV）<input required id="prep-energy" value="REF_energy"></label>
          <label class="form-field">力（eV/Å）<input required id="prep-forces" value="force"></label>
          <label class="form-field">应力（eV/Å³，拉为正）<input required id="prep-stress" value="REF_stress"></label></div>
        </details>
        <div id="prep-message" role="status" aria-live="polite"></div>
        <div id="prep-result" hidden><strong id="prep-counts"></strong><div id="prep-summary"></div>
          <details><summary>查看生成的 YAML</summary><pre id="prep-yaml"></pre></details></div>
      </div>
      <div class="dialog-actions"><button type="submit" id="prep-preview" class="btn soft">预览并检查</button>
        <button type="button" id="prep-create" class="btn primary" disabled>生成配置</button></div>
    </form>`;
  document.body.append(dialog);
  const form = $("prep-form");
  const get = id => $(id).value.trim();
  let folder = "", token = "", busy = false;
  function invalidate() {
    token = "";
    $("prep-create").disabled = true;
    $("prep-result").hidden = true;
    $("prep-message").textContent = "";
  }
  function toggleMode() {
    const pool = get("prep-mode") === "pool";
    $("prep-split-settings").hidden = !pool;
    for (const field of $("prep-split-settings").querySelectorAll("input")) field.disabled = !pool;
    $("prep-source-label").textContent = pool ? "完整数据池 XYZ" : "划分目录";
    $("prep-source-hint").textContent = pool ? "按帧随机分割。训练、验证和划分表写入下面的新文件夹。"
      : "选择同时包含完整池、训练集、验证集和 frame_map.csv 的目录。";
    $("prep-source").placeholder = pool ? "例如 /data/pool.xyz" : "例如任务的 data 或 datasets/N100 目录";
  }
  function toggleModel() {
    const custom = get("prep-model-type") === "custom";
    $("prep-model-fields").hidden = !custom;
    $("prep-model").required = custom;
  }
  function message(value, error = false) {
    $("prep-message").textContent = value;
    $("prep-message").classList.toggle("prep-error", error);
  }
  async function browse(id, kind, title) {
    const current = get(id);
    const start = current.startsWith("/") || current.startsWith("~") || /^[A-Za-z]:/.test(current) ? current : folder;
    const selected = await chooseLocalPath({kind, start, title});
    if (selected) { $(id).value = selected; invalidate(); }
  }
  function payload() {
    const custom = get("prep-model-type") === "custom";
    return {folder, mode:get("prep-mode"), source:get("prep-source"), name:get("prep-name"), config_name:get("prep-config"),
      valid_fraction:get("prep-fraction"), seed:get("prep-seed"), split_dir:get("prep-subfolder"),
      model:custom ? get("prep-model") : "", head:custom ? get("prep-head") : "",
      energy_key:get("prep-energy"), forces_key:get("prep-forces"), stress_key:get("prep-stress")};
  }
  function warningText(warnings) {
    const result = new Set();
    for (const w of warnings) {
      if (w.includes("electronic convergence metadata")) result.add("输入未记录电子自洽收敛标记。");
      else if (w.includes("composition matrix rank=")) result.add("当前组成不能唯一确定各元素的独立参考能。");
      else result.add(w);
    }
    return [...result].join("\n");
  }
  async function run(write) {
    if (busy || !form.reportValidity() || (write && !token)) return;
    const body = payload();
    if (write) body.token = token;
    invalidate();
    busy = true;
    const controls = Array.from(form.elements).filter(e => e.tagName !== "FIELDSET");
    for (const e of controls) e.disabled = true;
    $("prep-close").disabled = true;
    message(write ? "正在复核输入并保存配置…" : "正在核对参考标签、划分和模型哈希…");
    try {
      const r = await api("/api/prepare/" + (write ? "create" : "preview"), body);
      if (write) {
        dialog.close();
        await openDirectory(r.folder);
        chooseSkill("mace_Fine-tuning_omat", "check", {config:r.config_name});
        toast("已生成并检查 " + r.config_name);
      } else {
        token = r.token;
        const counts = r.counts;
        $("prep-counts").textContent = "共 " + counts.pool + " 帧 · 训练 " + counts.train + " 帧 · 验证 " + counts.valid + " 帧";
        $("prep-summary").textContent = [r.layout, "完整池：" + r.files.pool, "训练集：" + r.files.train,
          "验证集：" + r.files.valid, "基础模型：" + r.model, "将保存：" + r.config, warningText(r.warnings)].filter(Boolean).join("\n");
        $("prep-yaml").textContent = r.yaml;
        $("prep-result").hidden = false;
        message("输入检查通过。");
      }
    } catch (e) { message(e.message, true); }
    finally {
      busy = false;
      for (const e of controls) e.disabled = false;
      toggleMode(); toggleModel();
      $("prep-create").disabled = !token;
      $("prep-close").disabled = false;
    }
  }
  opener.addEventListener("click", () => {
    folder = target();
    if (!folder) { toast("请先在文件区选择任务目录。"); return; }
    form.reset(); invalidate(); toggleMode(); toggleModel();
    $("prep-folder").textContent = folder;
    $("prep-name").value = shortPath(folder).replace(/[^A-Za-z0-9_.-]+/g, "_").replace(/^[^A-Za-z0-9]+/, "") || "omat_finetune";
    $("prep-source").value = "";
    dialog.showModal();
  });
  form.addEventListener("input", invalidate);
  $("prep-mode").addEventListener("change", () => { $("prep-source").value = ""; toggleMode(); invalidate(); });
  $("prep-model-type").addEventListener("change", () => { toggleModel(); invalidate(); });
  $("prep-browse-source").addEventListener("click", () => browse("prep-source", get("prep-mode") === "pool" ? "file" : "dir", $("prep-source-label").textContent));
  $("prep-browse-model").addEventListener("click", () => browse("prep-model", "file", "选择基础模型文件"));
  $("prep-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("cancel", e => { if (busy) e.preventDefault(); });
  form.addEventListener("submit", e => { e.preventDefault(); run(false); });
  $("prep-create").addEventListener("click", () => run(true));
})();

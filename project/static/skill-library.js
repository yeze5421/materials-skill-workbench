"use strict";

(() => {
  const dialog = document.createElement("dialog");
  dialog.id = "skill-library-dialog";
  dialog.setAttribute("aria-labelledby", "skill-library-title");
  dialog.innerHTML = `
    <header class="dialog-head">
      <h2 id="skill-library-title">添加 Skill</h2>
      <button type="button" class="icon-btn dismiss" aria-label="关闭" data-close>×</button>
    </header>
    <form id="skill-library-form">
      <div class="library-fields">
        <label for="library-folder">Skill 所在文件夹</label>
        <div class="library-path-row">
          <input id="library-folder" name="folder" placeholder="粘贴 Windows 或 WSL 路径" required autocomplete="off">
          <button class="btn soft" data-browse="dir" type="button">浏览</button>
        </div>
        <label for="library-entry">运行脚本 <small>可选</small></label>
        <div class="library-path-row">
          <input id="library-entry" name="entry" placeholder="例如 run.sh 或 scripts/main.py" list="library-scripts" aria-describedby="library-entry-help" autocomplete="off">
          <datalist id="library-scripts"></datalist>
          <button class="btn soft" data-browse="file" type="button" aria-label="选择运行脚本">浏览</button>
        </div>
        <p id="library-entry-help">选择 Python（.py）或 Bash（.sh、.bash）脚本。只想查看 SKILL.md 或 README.md 时留空。</p>
        <p id="library-detected" role="status" hidden></p>
        <details class="library-name">
          <summary>自定义显示名称</summary>
          <label for="library-name" class="library-sr-only">显示名称</label>
          <input id="library-name" name="displayName" placeholder="留空使用默认名称" autocomplete="off">
        </details>
        <div class="inline-error" role="alert" id="library-error" hidden></div>
      </div>
      <div class="dialog-actions"><button type="button" class="btn soft" data-close>取消</button>
        <button type="submit" class="btn primary">添加</button></div>
    </form>
    <details class="library-registered" hidden>
      <summary></summary><ul></ul>
    </details>`;
  document.body.append(dialog);
  const form = $("skill-library-form");
  const folder = $("library-folder"), entry = $("library-entry");
  const managed = dialog.querySelector(".library-registered");
  let busy = false, folderRequest = 0, catalogRequest = 0, canonicalFolder = "";

  function refreshMain(skills, selectedId) {
    state.skills = skills;
    if (selectedId) window.inputSkillAgent?.manual(target());
    if (selectedId || !currentSkill()) {
      const fallback = skills.find(skill => skill.kind === "runnable") || skills[0];
      chooseSkill(selectedId || fallback?.id || "");
    } else {
      renderSkills();
    }
    renderNav();
    window.inputSkillAgent?.refresh();
  }

  function showRegistered(skills) {
    const records = skills.filter(skill => skill.custom);
    const rows = managed.querySelector("ul");
    rows.replaceChildren();
    managed.hidden = !records.length;
    managed.querySelector("summary").textContent = "已添加的 Skill（" + records.length + "）";
    for (const skill of records) {
      const row = node("li"), info = node("div");
      const title = node("strong", "", skill.name);
      const source = node("code", "", skill.entry ? skill.path.replace(/\/$/, "") + "/" + skill.entry : skill.path);
      info.append(title, source);
      const remove = node("button", "source-btn", "移除");
      remove.type = "button";
      remove.setAttribute("aria-label", "移除 " + skill.name);
      remove.addEventListener("click", async () => {
        if (busy || !window.confirm("从工作台移除「" + skill.name + "」？原文件会保留。")) return;
        await mutate("/api/skills/remove", {id: skill.id});
      });
      row.append(info, remove);
      rows.append(row);
    }
  }

  async function mutate(url, payload) {
    if (busy) return;
    busy = true;
    catalogRequest++;
    for (const control of dialog.querySelectorAll("button, input")) control.disabled = true;
    feedback("library-error");
    try {
      const result = await api(url, payload);
      refreshMain(result.skills, result.skill?.id);
      showRegistered(result.skills);
      if (result.skill) {
        dialog.close();
        toast("已添加并选中「" + result.skill.name + "」");
      } else {
        toast("已移除 Skill");
      }
    } catch (error) {
      feedback("library-error", error.message);
    } finally {
      busy = false;
      for (const control of dialog.querySelectorAll("button, input")) control.disabled = false;
    }
  }

  function clearDetected() {
    folderRequest++;
    canonicalFolder = "";
    $("library-scripts").replaceChildren();
    feedback("library-detected");
  }

  async function inspectFolder() {
    clearDetected();
    const request = folderRequest;
    if (!folder.value.trim()) return;
    try {
      const data = await api("/api/files?path=" + encodeURIComponent(folder.value.trim()));
      if (request !== folderRequest || !dialog.open) return;
      canonicalFolder = data.path;
      const files = data.items.filter(item => item.kind === "file");
      const guide = files.find(item => item.name === "SKILL.md") || files.find(item => item.name === "README.md");
      const scripts = files.filter(item => /\.(py|sh|bash)$/i.test(item.name));
      for (const script of scripts) {
        const option = node("option");
        option.value = script.name;
        $("library-scripts").append(option);
      }
      const found = [guide?.name, scripts.length ? scripts.length + " 个可选脚本" : ""].filter(Boolean);
      feedback("library-detected", found.length ? "文件夹内找到 " + found.join(" 和 ") : "");
    } catch (error) {
      if (request === folderRequest && dialog.open) feedback("library-detected", error.message);
    }
  }

  folder.addEventListener("input", () => { clearDetected(); feedback("library-error"); });
  folder.addEventListener("change", inspectFolder);
  entry.addEventListener("input", () => feedback("library-error"));
  for (const control of dialog.querySelectorAll("[data-browse]")) {
    control.addEventListener("click", async () => {
      const kind = control.dataset.browse;
      if (kind === "file" && !folder.value.trim()) { folder.reportValidity(); return; }
      const start = canonicalFolder || folder.value.trim() || state.roots.find(root => root.label === "Skill 库")?.path;
      const selected = await chooseLocalPath({kind, start, title: kind === "dir" ? "选择 Skill 所在文件夹" : "选择运行脚本"});
      if (!selected) return;
      feedback("library-error");
      if (kind === "dir") {
        if (folder.value !== selected) entry.value = "";
        folder.value = selected;
        await inspectFolder();
      } else {
        const prefix = canonicalFolder.replace(/\/$/, "") + "/";
        entry.value = canonicalFolder && selected.startsWith(prefix) ? selected.slice(prefix.length) : selected;
      }
    });
  }

  $("open-skill-library").addEventListener("click", async () => {
    form.reset();
    form.querySelector("details").open = managed.open = false;
    clearDetected();
    feedback("library-error");
    showRegistered(state.skills);
    dialog.showModal();
    folder.focus();
    const request = ++catalogRequest;
    try {
      const {skills} = await api("/api/skills");
      if (request !== catalogRequest || !dialog.open) return;
      refreshMain(skills);
      showRegistered(skills);
    } catch (error) {
      if (request === catalogRequest && dialog.open) feedback("library-error", error.message);
    }
  });
  for (const control of dialog.querySelectorAll("[data-close]")) {
    control.addEventListener("click", () => dialog.close());
  }
  dialog.addEventListener("cancel", event => { if (busy) event.preventDefault(); });
  form.addEventListener("submit", event => {
    event.preventDefault();
    mutate("/api/skills/add", {path: folder.value.trim(), entry: entry.value.trim(), name: $("library-name").value.trim()});
  });
})();

"use strict";

(() => {
  const makeDialog = (id, title) => {
    const dialog = node("dialog", "ops-dialog");
    dialog.id = id;
    const head = node("div", "dialog-head");
    const titleNode = node("h2", "", title);
    titleNode.id = id + "-title";
    dialog.setAttribute("aria-labelledby", titleNode.id);
    const close = button("icon-btn dismiss", "关闭", "close");
    head.append(titleNode, close);
    const body = node("div", "ops-body");
    const error = node("div", "inline-error");
    error.hidden = true;
    error.setAttribute("role", "alert");
    const actions = node("div", "dialog-actions");
    dialog.append(head, body, error, actions);
    document.body.append(dialog);
    close.addEventListener("click", () => dialog.requestClose ? dialog.requestClose() :
      (dialog.dispatchEvent(new Event("cancel", {cancelable:true})) && dialog.close()));
    return {dialog, body, actions, close, error};
  };
  const message = (view, msg = "") => {
    view.error.textContent = msg;
    view.error.hidden = !msg;
  };

  const edit = makeDialog("config-editor", "编辑配置");
  const editPath = node("code", "ops-path");
  const editor = node("textarea", "config-text");
  editor.id = "ops-text";
  editor.spellcheck = false;
  editor.setAttribute("aria-label", "配置文件内容");
  const restore = node("button", "btn soft", "重新载入");
  const save = node("button", "btn primary", "保存");
  save.id = "ops-save";
  edit.body.append(editPath, editor);
  edit.actions.append(restore, save);
  let version = "", initialText = "", filePath = "", editorBusy = false;
  const changed = () => editor.value !== initialText;
  const allowDiscard = () => !changed() || window.confirm("放弃编辑框中尚未保存的修改？");
  const editBusy = value => {
    editorBusy = value;
    editor.readOnly = value || !version;
    save.disabled = value || !version || !changed();
    restore.disabled = value;
    edit.close.disabled = value;
  };
  async function loadConfig() {
    editBusy(true);
    message(edit);
    try {
      const value = await api("/api/fileops/read", {path:filePath});
      version = value.version;
      initialText = value.text;
      editor.value = initialText;
    } catch (err) { message(edit, err.message); }
    finally { editBusy(false); }
  }
  editor.addEventListener("input", () => editBusy(false));
  edit.dialog.addEventListener("cancel", ev => { if (editorBusy || !allowDiscard()) ev.preventDefault(); });
  restore.addEventListener("click", () => { if (allowDiscard()) loadConfig(); });
  $("file-edit").addEventListener("click", () => {
    filePath = $("file-path").textContent;
    version = ""; initialText = ""; editor.value = "";
    editPath.textContent = filePath;
    edit.dialog.showModal();
    loadConfig();
  });
  save.addEventListener("click", async () => {
    if (!version || !changed() || editorBusy) return;
    editBusy(true); message(edit);
    try {
      await api("/api/fileops/save", {path:filePath, version, text:editor.value});
      initialText = editor.value;
      edit.dialog.close();
      const item = {path:filePath, name:shortPath(filePath)};
      await showFile(item);
      await openDirectory(state.folder, true);
      toast("已保存 " + item.name);
    } catch (err) { message(edit, err.message); }
    finally { editBusy(false); }
  });

  const transfer = makeDialog("file-transfer", "复制或移动");
  const sourceLabel = node("div", "write-destination");
  const sourcePath = node("code");
  sourceLabel.append(node("span", "", "已选项目"), sourcePath);
  const mode = node("select");
  mode.id = "ops-mode";
  for (const [key,title] of [["copy","复制到"], ["move","移动到"]]) {
    const option = node("option", "", title); option.value = key; mode.append(option);
  }
  const modeLabel = node("label", "form-field", "操作"); modeLabel.append(mode);
  const label = node("label", "form-field", "目标文件夹");
  const input = node("input"); input.id = "ops-destination"; input.autocomplete = "off";
  input.placeholder = "输入目标目录的绝对路径，或点浏览";
  const browse = node("button", "btn soft", "浏览");
  browse.type = "button";
  const targetLine = node("div", "ops-directory");
  targetLine.append(input, browse); label.append(targetLine);
  const submit = node("button", "btn primary", "复制"); submit.id = "ops-transfer";
  transfer.body.append(sourceLabel, modeLabel, label);
  transfer.actions.append(submit);
  let source = "", transferring = false;
  function updateTransfer() {
    mode.disabled = input.disabled = browse.disabled = transfer.close.disabled = transferring;
    submit.disabled = transferring || !input.value.trim();
    submit.textContent = transferring ? "处理中…" : (mode.value === "copy" ? "复制" : "移动");
  }
  $("file-organize").addEventListener("click", () => {
    if (!state.selectedPath) { toast("请先在列表中单击要复制或移动的项目"); return; }
    source = state.selectedPath;
    sourcePath.textContent = source;
    mode.value = "copy"; input.value = ""; message(transfer);
    updateTransfer();
    transfer.dialog.showModal();
  });
  input.addEventListener("input", updateTransfer);
  mode.addEventListener("change", updateTransfer);
  transfer.dialog.addEventListener("cancel", ev => { if (transferring) ev.preventDefault(); });
  browse.addEventListener("click", async () => {
    try {
      const selected = await chooseLocalPath({kind:"dir", start:input.value.trim() || state.folder, title:"选择目标文件夹"});
      if (selected) { input.value = selected; updateTransfer(); }
    } catch (err) { message(transfer, err.message); }
  });
  submit.addEventListener("click", async () => {
    if (transferring || !input.value.trim()) return;
    transferring = true;
    updateTransfer(); message(transfer);
    try {
      const result = await api("/api/fileops/" + mode.value, {path:source,folder:input.value.trim()});
      transfer.dialog.close();
      await openDirectory(result.folder);
      toast((mode.value === "move" ? "已移动到 " : "已复制到 ") + result.path);
    } catch (err) { message(transfer, err.message); }
    finally { transferring = false; updateTransfer(); }
  });
})();

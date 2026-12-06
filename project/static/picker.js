"use strict";

// Browse files visible to the WSL service, including mounted Windows drives.
function chooseLocalPath({kind = "dir", start = "", title = "选择路径"} = {}) {
  const dialog = node("dialog", "path-dialog");
  dialog.setAttribute("aria-label", title);
  const header = node("div", "dialog-head");
  const close = button("icon-btn dismiss", "关闭", "close");
  header.append(node("h2", "", title), close);
  const location = node("form", "address");
  const address = node("input");
  address.setAttribute("aria-label", "浏览路径");
  address.placeholder = "输入 WSL 或 Windows 路径";
  const go = button("icon-btn", "转到路径", "go");
  go.type = "submit";
  location.append(icon("folder"), address, go);
  const shortcuts = node("div", "path-roots");
  const up = node("button", "btn soft", "上级");
  const rows = node("div", "path-list");
  const error = node("p", "inline-error");
  error.hidden = true;
  error.setAttribute("role", "alert");
  const actions = node("div", "dialog-actions");
  const cancel = node("button", "btn soft", "取消");
  const select = node("button", "btn primary", kind === "file" ? "选择文件" : "选择当前目录");
  actions.append(cancel, select);
  const contents = node("div", "path-body");
  contents.append(location, shortcuts, error, rows);
  dialog.append(header, contents, actions);
  document.body.append(dialog);
  let current = "", parent = "", selected = "", serial = 0, result = null;

  function finish(value) {
    result = value;
    dialog.close();
  }
  for (const el of [close, cancel]) el.addEventListener("click", () => finish(null));
  select.addEventListener("click", () => finish(selected || current));
  up.addEventListener("click", () => loadPath(parent));
  shortcuts.append(up);
  for (const entry of [...state.roots, {label: "Windows 磁盘", path: "/mnt"}]) {
    const shortcut = node("button", "source-btn", entry.label);
    shortcut.type = "button";
    shortcut.addEventListener("click", () => loadPath(entry.path));
    shortcuts.append(shortcut);
  }
  async function loadPath(path) {
    const id = ++serial;
    select.disabled = true;
    up.disabled = true;
    error.hidden = true;
    rows.replaceChildren();
    try {
      const info = await api("/api/location?path=" + encodeURIComponent(path));
      const folder = info.kind === "dir" ? info.path : info.parent;
      const data = await api("/api/files?path=" + encodeURIComponent(folder));
      if (serial !== id || !dialog.open) return;
      current = data.path;
      parent = data.parent;
      selected = kind !== "dir" && info.kind === "file" ? info.path : "";
      address.value = selected || current;
      up.disabled = current === parent;
      select.disabled = kind === "file" && !selected;
      if (kind === "file-or-dir") select.textContent = selected ? "选择文件" : "选择当前目录";
      for (const item of data.items) {
        const isDir = item.kind === "dir";
        if (!isDir && kind === "dir") continue;
        const row = node("button", "path-item");
        row.type = "button";
        row.title = item.path;
        row.append(icon(isDir ? "folder" : "file"), node("span", "", item.name));
        if (isDir) row.append(icon("chevron"));
        else row.classList.toggle("on", item.path === selected);
        row.addEventListener("click", () => {
          if (isDir) { loadPath(item.path); return; }
          selected = item.path;
          address.value = selected;
          select.disabled = false;
          if (kind === "file-or-dir") select.textContent = "选择文件";
          rows.querySelector(".on")?.classList.remove("on");
          row.classList.add("on");
        });
        rows.append(row);
      }
      if (!rows.childElementCount) rows.append(node("p", "nav-empty", kind === "dir" ? "这里没有子目录，可选择当前目录。" : "这个目录是空的。"));
      if (data.truncated) rows.append(node("p", "nav-empty", "仅显示前 1500 项。可在地址栏输入完整路径。"));
    } catch (exc) {
      if (serial !== id || !dialog.open) return;
      error.textContent = exc.message;
      error.hidden = false;
      up.disabled = !parent;
    }
  }
  location.addEventListener("submit", event => { event.preventDefault(); loadPath(address.value.trim()); });
  address.addEventListener("input", () => { select.disabled = true; });
  const done = new Promise(resolve => dialog.addEventListener("close", () => {
    serial++;
    dialog.remove();
    resolve(result);
  }, {once: true}));
  dialog.showModal();
  loadPath(start || target() || state.roots[0]?.path || "/");
  return done;
}

"use strict";

(() => {
  const trigger = document.getElementById("open-monitor");
  if (!trigger) return;
  const dialog = document.createElement("dialog");
  dialog.id = "monitor-dialog";
  dialog.className = "monitor-dialog";
  dialog.setAttribute("aria-labelledby", "monitor-heading");
  dialog.innerHTML = `
    <div class="dialog-head"><div><h2 id="monitor-heading">任务监控</h2><p id="monitor-time"></p></div>
      <button type="button" class="icon-btn dismiss" id="monitor-close" aria-label="关闭任务监控">✕</button></div>
    <div class="monitor-content">
      <h3>GPU</h3><div id="monitor-devices"></div>
      <h3 id="monitor-count">当前任务</h3><div id="monitor-tasks"></div>
    </div><div class="dialog-actions"><span id="monitor-feedback" role="status"></span>
      <button type="button" class="btn soft" id="monitor-refresh">刷新</button></div>`;
  document.body.append(dialog);
  const get = id => dialog.querySelector("#" + id);
  function element(tag, cls, text) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text !== undefined) el.textContent = text;
    return el;
  }
  function duration(seconds) {
    if (seconds < 60) return Math.max(1, Math.round(seconds)) + " 秒";
    const minutes = Math.round(seconds / 60);
    return minutes < 60 ? minutes + " 分钟" : Math.floor(minutes/60) + " 小时 " + (minutes%60) + " 分钟";
  }
  function meter(done, total, label) {
    const bar = element("progress");
    bar.max = total;
    bar.value = done;
    bar.setAttribute("aria-label", label);
    return bar;
  }
  function action(text, fn) {
    const button = element("button", "monitor-link", text);
    button.type = "button";
    button.addEventListener("click", fn);
    return button;
  }
  function render(data) {
    get("monitor-time").textContent = "更新时间 " + new Date(data.timestamp * 1000).toLocaleTimeString("zh-CN");
    const devices = get("monitor-devices");
    devices.replaceChildren();
    for (const gpu of data.devices) {
      const card = element("div", "monitor-device");
      card.append(element("strong", "", "GPU " + gpu.index + " · " + gpu.name));
      const parts = [];
      if (gpu.utilization !== null) parts.push("利用率 " + gpu.utilization + "%");
      if (gpu.used_mib !== null && gpu.total_mib !== null) {
        parts.push("显存 " + (gpu.used_mib/1024).toFixed(1) + " / " + (gpu.total_mib/1024).toFixed(1) + " GiB");
      }
      card.append(element("span", "", parts.join("　") || "暂未取得利用率或显存数据"));
      if (gpu.utilization !== null) card.append(meter(gpu.utilization, 100, "GPU 利用率"));
      devices.append(card);
    }
    if (data.gpu_note) devices.append(element("p", "monitor-muted", data.gpu_note));
    const tasks = get("monitor-tasks");
    tasks.replaceChildren();
    const groups = {运行: 0, 等待: 0, 排队: 0, 收尾: 0, 启动或收尾: 0};
    for (const task of data.tasks) {
      const group = {"等待文件锁": "等待", "排队中": "排队", "训练收尾中": "收尾", "启动或收尾中": "启动或收尾"}[task.status];
      groups[group || "运行"]++;
    }
    const counts = Object.entries(groups).filter(([, count]) => count)
      .map(([label, count]) => count + " 项" + label);
    get("monitor-count").textContent = counts.length ? counts.join(" · ") : "当前任务（0）";
    if (!data.tasks.length) tasks.append(element("p", "monitor-muted", "当前未发现正在运行的工作台任务或可识别的计算进程。"));
    for (const task of data.tasks) {
      const card = element("article", "monitor-task");
      const top = element("div", "monitor-task-title");
      top.append(element("strong", "", task.label), element("span", "", task.status));
      const meta = [task.source, task.kind];
      if (task.pid) meta.push("PID " + task.pid);
      if (task.gpu) meta.push(task.gpu);
      card.append(top, element("p", "monitor-muted", meta.join(" · ")),
                  element("div", "monitor-path", task.folder));
      const p = task.progress;
      if (p) {
        const count = "已完成 " + p.done + (p.total ? " / " + p.total : "") + " " + p.unit;
        card.append(element("p", "monitor-progress-label", count));
        if (p.total) card.append(meter(p.done, p.total, count));
      }
      if (p?.eta_seconds != null) {
        card.append(element("p", "monitor-eta", "预计剩余约 " + duration(p.eta_seconds) +
          "（按最近 " + p.sample_count + " 个记录间隔估至设定上限）"));
      } else if (!p?.closing) {
        card.append(element("p", "monitor-muted", p?.note || "进度或计时样本不足，暂不能估算剩余时间。"));
      }
      const controls = element("div", "monitor-buttons");
      controls.append(action("打开目录", () => {dialog.close(); openDirectory(task.folder);}));
      if (task.job_id) controls.append(action("工作台日志", () => {dialog.close(); showLog(task.job_id);}));
      if (task.log) {
        const path = element("span", "monitor-path", "日志 " + task.log);
        controls.append(path);
      }
      card.append(controls);
      tasks.append(card);
    }
  }
  let generation = 0, timer, loading = false;
  async function refresh() {
    if (loading || !dialog.open) return;
    const id = generation;
    loading = true;
    get("monitor-refresh").disabled = true;
    try {
      const data = await api("/api/monitor");
      if (id === generation) {
        render(data);
        get("monitor-feedback").textContent = "每 10 秒刷新";
      }
    } catch (err) {
      if (id === generation) get("monitor-feedback").textContent = "获取监控信息失败：" + err.message;
    } finally {
      if (id === generation) {
        loading = false;
        get("monitor-refresh").disabled = false;
      }
    }
  }
  trigger.addEventListener("click", () => {
    if (dialog.open) return;
    dialog.showModal();
    get("monitor-feedback").textContent = "正在读取…";
    refresh();
    timer = setInterval(() => { if (!document.hidden) refresh(); }, 10000);
  });
  dialog.addEventListener("close", () => {
    clearInterval(timer);
    generation++;
    loading = false;
  });
  get("monitor-refresh").addEventListener("click", refresh);
  get("monitor-close").addEventListener("click", () => dialog.close());
})();

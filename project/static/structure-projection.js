"use strict";

(() => {
  const dialog = $("structure-projection-dialog");
  const groups = $("projection-groups");
  let rowSerial = 0;
  let submitting = false;
  let lastJob = null;
  let resultDir = "";

  function updateRemoveButtons() {
    for (const row of groups.children) {
      row.querySelector(".projection-remove").disabled = groups.childElementCount === 1;
    }
  }

  function addGroup(name = "", path = "") {
    const template = $("projection-row-template").content.cloneNode(true);
    const row = template.firstElementChild;
    const nameInput = row.querySelector(".projection-name");
    const pathInput = row.querySelector(".projection-source");
    const serial = ++rowSerial;
    nameInput.id = "projection-name-" + serial;
    pathInput.id = "projection-source-" + serial;
    row.querySelector(".projection-source-label").htmlFor = pathInput.id;
    nameInput.value = name;
    pathInput.value = path;
    row.querySelector(".projection-browse").addEventListener("click", async () => {
      const picked = await chooseLocalPath({kind: "file-or-dir", start: pathInput.value.trim(), title: "选择结构文件或训练目录"});
      if (picked) pathInput.value = picked;
    });
    row.querySelector(".projection-remove").addEventListener("click", () => {
      const next = row.nextElementSibling || row.previousElementSibling;
      row.remove();
      updateRemoveButtons();
      next?.querySelector("input").focus();
    });
    groups.append(row);
    updateRemoveButtons();
    return nameInput;
  }

  function renderJob(job, output = job?.params?.result_dir || "") {
    lastJob = job || null;
    resultDir = output;
    $("projection-job").hidden = !lastJob;
    if (!lastJob) return;
    $("projection-job-state").textContent = (job.params?.material || "结构二维图") + " · " + status(job);
    const windowsPath = output.match(/^\/mnt\/([a-z])(?:\/(.*))?$/i);
    $("projection-result").value = windowsPath ? windowsPath[1].toUpperCase() + ":\\" +
      (windowsPath[2] || "").split("/").join("\\") : output;
    const ready = job.status === "succeeded";
    $("projection-open-result").hidden = !ready || !output;
    $("projection-artifacts").hidden = !ready;
    if (ready) {
      for (const [id, name] of [["projection-html", "projection.html"], ["projection-png", "projection.png"], ["projection-csv", "coordinates.csv"]]) {
        $(id).href = "/api/structure-projection/artifact?" + new URLSearchParams({id: job.id, name});
      }
    }
  }

  function open(params, job) {
    if (params) {
      $("projection-material").value = params.material || "";
      $("projection-output").value = params.output_dir || "";
      groups.replaceChildren();
      for (const group of params.groups || []) addGroup(group.name, group.path);
      renderJob(job);
    }
    if (!groups.childElementCount) {
      addGroup("MIVS");
      addGroup("ASE");
    }
    feedback("projection-error");
    if (!dialog.open) dialog.showModal();
  }

  function payload() {
    const material = $("projection-material").value.trim();
    const outputDir = $("projection-output").value.trim();
    if (!material || !outputDir) throw Error("请填写材料名称和输出目录。");
    const rows = Array.from(groups.children, row => ({
      name: row.querySelector(".projection-name").value.trim(),
      path: row.querySelector(".projection-source").value.trim()
    }));
    if (rows.some(row => !row.name || !row.path)) throw Error("请为每种方法填写名称和结构路径。");
    if (new Set(rows.map(row => row.name)).size !== rows.length) throw Error("请给不同方法填写不同的名称。");
    return {material, groups: rows, output_dir: outputDir};
  }

  function refresh(jobs) {
    if (!lastJob) return;
    const latest = jobs.find(job => job.id === lastJob.id);
    if (latest) renderJob(latest, resultDir);
  }

  $("open-structure-projection").addEventListener("click", () => open());
  $("projection-close").addEventListener("click", () => dialog.close());
  $("projection-add").addEventListener("click", () => addGroup().focus());
  $("projection-output-browse").addEventListener("click", async () => {
    const input = $("projection-output");
    const picked = await chooseLocalPath({kind: "dir", start: input.value.trim(), title: "选择输出目录"});
    if (picked) input.value = picked;
  });
  $("projection-log").addEventListener("click", () => lastJob && showLog(lastJob.id));
  $("projection-open-result").addEventListener("click", async () => {
    if (await openDirectory(resultDir)) dialog.close();
    else feedback("projection-error", $("file-error").textContent);
  });
  $("projection-form").addEventListener("submit", async event => {
    event.preventDefault();
    if (submitting) return;
    const run = $("projection-run");
    submitting = true;
    run.disabled = true;
    feedback("projection-error");
    try {
      const {job, result_dir, entry} = await api("/api/structure-projection/run", payload());
      if (entry) remember(entry);
      state.jobs = [job, ...state.jobs.filter(old => old.id !== job.id)];
      setTab("jobs");
      renderJob(job, result_dir);
      $("projection-job").scrollIntoView({block: "nearest"});
    } catch (error) {
      feedback("projection-error", error.message);
    } finally {
      run.disabled = false;
      submitting = false;
    }
  });
  window.structureProjection = {open, refresh};
})();

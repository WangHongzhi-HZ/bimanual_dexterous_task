"use strict";

(() => {
  const get = (id) => document.getElementById(id);
  const model = get("agent-model");
  const remaining = get("order-remaining");
  const hold = get("order-hold");
  const submit = get("order-submit");
  const error = get("order-error");
  const phases = {
    starting: "观测中",
    planning: "等待确认",
    running: "执行中",
    recovering: "检查点恢复中",
    paused: "等待人工确认",
    finished: "已完成",
    stopped: "已停止",
  };
  let revision = "";
  let draft = {source: [], output: []};
  let pairs = [];
  let version = 0;
  let inventory;
  let snapshot;
  let finished = false;

  get("operator").hidden = false;
  document.querySelector(".subtitle").textContent = "当前任务 · 本机交互调度";
  elements.runSelect.closest("label").hidden = true;
  elements.followLatest.hidden = true;

  async function send(action, fields = {}) {
    const response = await fetch("/api/operator", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action, revision, model: model.value, ...fields}),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "请求未完成");
    return result;
  }

  function bind(id, callback) {
    const button = get(id);
    button.addEventListener("click", async () => {
      error.textContent = "";
      button.disabled = true;
      try {
        await callback();
      } catch (failure) {
        error.textContent = failure.message;
      } finally {
        if (button !== submit) button.disabled = false;
      }
    });
  }

  function assignments(items, done = []) {
    get("assignments").replaceChildren(...items.map(([usb, hole], index) => {
      const label = document.createElement("span");
      const verified = done.includes(`usb_${usb}`);
      label.classList.toggle("done", verified);
      label.textContent = `${verified ? "✓" : index + 1 + "."} USB ${usb} → 孔 ${hole}`;
      return label;
    }));
  }

  function invalidate() {
    version++;
    submit.disabled = true;
    pairs = [];
    assignments([]);
    error.textContent = "";
  }

  function drawOrder() {
    for (const side of ["source", "output"]) {
      const values = draft[side];
      get(`${side}-order`).textContent = values.join(" → ") || "默认";
      for (const button of get(`${side}-map`).querySelectorAll("button")) {
        const index = values.indexOf(Number(button.value));
        button.setAttribute("aria-pressed", String(index >= 0));
        button.textContent = index < 0 ? button.value : String(index + 1);
      }
    }
  }

  function drawTray(side, image) {
    const container = get(`${side}-map`);
    const points = snapshot.points.filter(([tray]) => tray === side);
    if (!points.length) {
      container.textContent = "未能投影孔位，请重新观测";
      return;
    }
    const columns = points.map((point) => point[2]);
    const rows = points.map((point) => point[3]);
    const left = Math.max(0, Math.min(...columns) - 0.053);
    const top = Math.max(0, Math.min(...rows) - 0.094);
    const width = Math.min(1, Math.max(...columns) + 0.053) - left;
    const height = Math.min(1, Math.max(...rows) + 0.094) - top;
    const photo = image.cloneNode();
    container.style.aspectRatio =
        `${width * image.naturalWidth} / ${height * image.naturalHeight}`;
    photo.style.width = `${100 / width}%`;
    photo.style.left = `${-100 * left / width}%`;
    photo.style.top = `${-100 * top / height}%`;
    container.replaceChildren(photo);
    for (const [, number, column, row] of points) {
      const button = document.createElement("button");
      button.value = number;
      button.title = `${side === "source" ? "USB" : "下料孔"} ${number}`;
      button.setAttribute("aria-label", button.title);
      button.style.left = `${100 * (column - left) / width}%`;
      button.style.top = `${100 * (row - top) / height}%`;
      button.disabled = side === "source" ?
          !inventory.source.includes(number) : inventory.occupied.includes(number);
      button.addEventListener("click", () => {
        invalidate();
        const values = draft[side];
        const index = values.indexOf(number);
        if (index >= 0) values.splice(index, 1);
        else values.push(number);
        drawOrder();
      });
      container.append(button);
    }
  }

  function reset() {
    invalidate();
    remaining.checked = true;
    hold.checked = false;
    draft = {source: [], output: []};
    get("order-text").value = "";
    drawOrder();
  }

  function showSnapshot(view) {
    inventory = view.inventory;
    snapshot = view;
    reset();
    if (view.pending.length) {
      draft.source = view.pending.map(([usb]) => usb)
          .filter((usb) => usb !== inventory.detector);
      draft.output = view.pending.map(([, hole]) => hole);
      remaining.checked = draft.source.length === inventory.source.length;
    }
    get("detector-occupant").textContent = inventory.detector === null ?
        "检测台空闲" : `检测台 USB ${inventory.detector} 优先使用首个下料孔`;
    const image = new Image();
    image.onload = () => {
      if (view.revision !== revision) return;
      drawTray("source", image);
      drawTray("output", image);
      drawOrder();
    };
    image.src = `data:image/jpeg;base64,${view.image}`;
  }

  function fields() {
    return {...draft, remaining: remaining.checked, hold: hold.checked};
  }

  async function preview(action) {
    invalidate();
    const current = version;
    const result = await send(action, {...fields(), text: get("order-text").value});
    if (current !== version) return;
    draft = {source: result.source, output: result.output};
    remaining.checked = result.remaining;
    pairs = result.pairs;
    drawOrder();
    assignments(pairs);
    submit.disabled = false;
  }

  bind("order-preview", () => preview("preview"));
  bind("order-parse", () => preview("parse"));
  bind("order-reset", reset);
  bind("clear-holes", () => {
    invalidate();
    draft.output = [];
    drawOrder();
  });
  bind("order-submit", () => send("confirm", {...fields(), pairs}));
  bind("order-refresh", () => {
    invalidate();
    return send("refresh");
  });
  bind("order-pause", () => send("pause"));
  bind("order-retry", () => send("retry"));
  bind("order-abort", () => send("abort"));
  for (const input of [model, remaining, hold, get("order-text")]) {
    input.addEventListener("input", invalidate);
  }
  get("order-text").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.isComposing) get("order-parse").click();
  });
  bind("refresh-models", async () => {
    const {models} = await send("models");
    const previous = model.value;
    model.replaceChildren(...models.map((name) => new Option(name, name)));
    if (models.includes(previous)) model.value = previous;
    else invalidate();
    get("refresh-models").textContent = `刷新模型 · ${models.length - 1}`;
  });

  async function poll() {
    try {
      const view = await fetchJson(`/api/operator?revision=${revision}`);
      const changed = revision !== view.revision;
      revision = view.revision;
      const planning = view.phase === "planning";
      get("order-form").hidden = !planning;
      get("order-pause").hidden = view.phase !== "running";
      get("recovery").hidden = view.phase !== "paused";
      get("operator-phase").textContent = phases[view.phase];
      get("operator-note").textContent = planning ? view.note :
          `${view.model} · ${view.note}`;
      if (changed && planning) showSnapshot(view);
      if (!planning) assignments(view.pairs, view.done);
      if (view.phase === "finished" || view.phase === "stopped") {
        finished = true;
        state.finished = true;
        window.clearTimeout(state.pollTimer);
        renderState(view.terminal);
        setConnection("online", "本轮已结束");
      }
      if (view.phase === "paused") {
        const patch = view.patch ?
            ` · 候选 ${view.patch} · 等待 ${view.timing[0]} 秒，丢弃 ${view.timing[1]} 帧` : "";
        get("recovery-details").textContent =
            `${view.fault.join(" · ")} · 同类失败 ${view.count} 次${patch}`;
      }
    } catch (failure) {
      submit.disabled = true;
      get("operator-phase").textContent = "连接已断开";
    } finally {
      if (!finished) window.setTimeout(poll, 600);
    }
  }

  get("refresh-models").click();
  poll();
})();

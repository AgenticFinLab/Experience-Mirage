const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const header = document.querySelector("header");
const nav = header.querySelector("nav");
const links = [...nav.querySelectorAll("a")];
const sections = links.map(link => document.querySelector(link.hash));

let activeLink;
function updateNavigation() {
  header.classList.toggle("compact", scrollY > 40);
  let current = sections.findLastIndex(section => section.getBoundingClientRect().top <= 130);
  if (scrollY + innerHeight >= document.documentElement.scrollHeight - 2) {
    // The last two sections may fit together in one viewport.
    current = location.hash === "#reproducibility" ? links.length - 2 : links.length - 1;
  }
  const link = links[current];
  if (link === activeLink) return;
  activeLink?.removeAttribute("aria-current");
  activeLink = link;
  if (link) {
    link.setAttribute("aria-current", "location");
    positionUnderline();
  }
}

function positionUnderline() {
  if (!activeLink) return;
  nav.style.setProperty("--offset", activeLink.offsetLeft + "px");
  nav.style.setProperty("--length", activeLink.offsetWidth + "px");
}

addEventListener("scroll", updateNavigation, { passive: true });
new ResizeObserver(positionUnderline).observe(nav);
addEventListener("resize", updateNavigation);
addEventListener("hashchange", updateNavigation);
updateNavigation();

// Wait until the destination is in sight before drawing attention to it.
const arrival = new IntersectionObserver(entries => {
  for (const entry of entries) {
    if (!entry.isIntersecting) continue;
    const title = entry.target;
    title.classList.add("located");
    title.addEventListener("animationend", () => title.classList.remove("located"), { once: true });
    arrival.unobserve(title);
  }
}, { threshold: 0.9, rootMargin: "-52px 0px 0px" });

document.querySelectorAll(".finding-list a, .case-link").forEach(link => {
  link.addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || reducedMotion.matches) return;
    arrival.disconnect();
    arrival.observe(document.querySelector(link.hash).querySelector("h3, h4"));
  });
});

for (const button of document.querySelectorAll(".copy")) {
  const code = button.closest("section").querySelector("code");
  const label = button.textContent;
  let reset;
  button.hidden = false;
  button.setAttribute("aria-live", "polite");
  button.addEventListener("click", async () => {
    clearTimeout(reset);
    button.classList.remove("copied");
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.classList.add("copied");
      button.textContent = "Copied";
    } catch {
      window.getSelection().selectAllChildren(code);
      button.textContent = "Text selected";
    }
    reset = setTimeout(() => {
      button.classList.remove("copied");
      button.textContent = label;
    }, 1800);
  });
}

const viewer = document.querySelector("#viewer");
const sheet = viewer.querySelector(".sheet");
const zoom = viewer.querySelector("#zoom");
const image = zoom.querySelector("img");
const detail = zoom.querySelector(".detail");
const frame = zoom.querySelector(".panel-focus");
const caption = viewer.querySelector("#overview-caption");
const panels = viewer.querySelector("#panels");
const notes = viewer.querySelector("#panel-notes");
let source;

// Column boundaries by row, then the horizontal divider, in percent of the SVG.
// The charts have different margins and some rows share a legend.
const panelGrids = {
  "fig-2": { rows: [[0, 32.4, 66, 100]] },
  "fig-3": {
    rows: [[0, 38.6, 69.6, 100], [0, 38, 69, 100]], split: 53,
    axes: { 1: 8, 2: 8, 4: 7.9, 5: 7.9 },
    legends: [{ x: 1, y: 0, width: 81, height: 5.4 }, { x: 29, y: 53.5, width: 48, height: 5 }]
  },
  "fig-5": {
    rows: [[0, 33.5, 66, 100], [0, 35, 66, 100]], split: 49,
    axes: { 1: 2.6, 4: 8.1 },
    modelKey: { x: 54, y: 0, width: 30, height: 5.4 },
    legends: [{ x: 17.5, y: 0, width: 65.5, height: 5.4 }]
  },
  "fig-6": {
    rows: [[0, 30.95, 64.5, 100], [0, 33.5, 65, 100]], split: 50,
    axes: { 4: 7.64 }
  }
};

function markPanel(bounds) {
  frame.hidden = !bounds;
  if (!bounds) return;
  frame.style.left = bounds.x + "%";
  frame.style.top = bounds.y + "%";
  frame.style.width = bounds.width + "%";
  frame.style.height = bounds.height + "%";
}

function fitImage() {
  zoom.classList.remove("zoomed");
  detail.replaceChildren();
  zoom.setAttribute("aria-label", "Zoom in");
  notes.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
  markPanel(null);
  sheet.scrollTo(0, 0);
}

function magnify(x, y, width) {
  zoom.style.setProperty("--zoom-width", width + "px");
  zoom.classList.add("zoomed");
  zoom.setAttribute("aria-label", "Zoom out");
  const pic = image.getBoundingClientRect();
  const box = sheet.getBoundingClientRect();
  sheet.scrollBy(pic.left + pic.width * x - box.left - sheet.clientWidth / 2,
                 pic.top + pic.height * y - box.top - sheet.clientHeight / 2);
}

zoom.addEventListener("click", event => {
  if (zoom.classList.contains("zoomed") || detail.childElementCount) return fitImage();
  const rect = image.getBoundingClientRect();
  const x = event.detail ? (event.clientX - rect.left) / rect.width : .5;
  const y = event.detail ? (event.clientY - rect.top) / rect.height : .5;
  magnify(x, y, rect.width * 1.7);
});

// Clip the same SVG to a panel, retaining the full shared legend above it.
function crop(bounds, width) {
  const region = document.createElement("span");
  const img = image.cloneNode();
  img.alt = "";
  region.style.width = width + "px";
  region.style.aspectRatio = (bounds.width / bounds.height) * (source.width / source.height);
  img.style.width = 10000 / bounds.width + "%";
  img.style.transform = "translate(-" + bounds.x + "%, -" + bounds.y + "%)";
  region.append(img);
  return region;
}

function isolate(bounds, grid, index) {
  const legend = grid.legends?.[Math.floor(index / 3)];
  const axisWidth = grid.axes?.[index] ?? 0;
  const width = sheet.clientWidth - 64;
  let height = sheet.clientHeight - 64;
  const panel = { ...bounds };
  const key = legend ?? (index === 3 || index === 4 ? grid.modelKey : null);
  if (key) {
    const strip = crop(key, Math.min(width, key.width * 14));
    detail.append(strip);
    height -= strip.offsetHeight + 16;
  }
  if (legend) {
    panel.y = legend.y + legend.height;
    panel.height -= panel.y - bounds.y;
  }
  const plot = document.createElement("span");
  const scale = Math.min(width / (axisWidth + panel.width), height / panel.height * (source.width / source.height));
  // Some panels rely on the labels at the far left of their row.
  if (axisWidth) {
    const axis = crop({ ...panel, x: 0, width: axisWidth }, scale * axisWidth);
    if (!legend) axis.style.clipPath = "inset(12% 0 15%)";
    plot.append(axis);
  }
  plot.append(crop(panel, scale * panel.width));
  detail.append(plot);
  zoom.setAttribute("aria-label", "Zoom out");
}

function panelButton(label, grid, index) {
  const row = Math.floor(index / 3);
  const col = index % 3;
  const columns = grid.rows[row];
  const bounds = {
    x: columns[col],
    y: row ? grid.split : 0,
    width: columns[col + 1] - columns[col],
    height: row ? 100 - grid.split : (grid.split ?? 100)
  };
  const button = document.createElement("button");
  button.type = "button";
  button.setAttribute("aria-pressed", "false");
  button.append(label.cloneNode(true));

  function preview(active) {
    if (!zoom.classList.contains("zoomed") && !detail.childElementCount) markPanel(active ? bounds : null);
  }
  button.addEventListener("pointerenter", () => preview(true));
  button.addEventListener("pointerleave", () => preview(false));
  button.addEventListener("focus", () => preview(true));
  button.addEventListener("blur", () => preview(false));
  button.addEventListener("click", () => {
    const selected = button.getAttribute("aria-pressed") === "true";
    fitImage();
    if (selected) return;
    button.setAttribute("aria-pressed", "true");
    isolate(bounds, grid, index);
  });
  return button;
}

// Retain shared explanations for grouped panels without duplicating manuscript text.
function buildNotes(figure) {
  notes.replaceChildren();
  const guide = figure.querySelector(".guide-body");
  panels.hidden = !guide;
  if (!guide) return;
  let index = 0;
  for (const item of guide.children) {
    if (item.tagName === "P") {
      notes.append(item.cloneNode(true));
      continue;
    }
    for (const row of item.rows) {
      const group = document.createElement("div");
      for (const label of row.cells[0].children) {
        group.append(panelButton(label, panelGrids[figure.id], index++));
      }
      const description = document.createElement("p");
      description.textContent = row.cells[1].textContent;
      group.append(description);
      notes.append(group);
    }
  }
}

function showNotes(open) {
  notes.hidden = !open;
  panels.setAttribute("aria-expanded", String(open));
  fitImage();
  if (open) {
    notes.scrollTop = 0;
    if (!reducedMotion.matches) {
      notes.animate([{ opacity: 0, transform: "translateX(8px)" }, { opacity: 1, transform: "none" }],
        { duration: 180, easing: "ease-out" });
    }
  }
}

panels.addEventListener("click", () => showNotes(notes.hidden));
addEventListener("resize", () => {
  if (viewer.open) fitImage();
});

function animateViewer(closing) {
  const from = source.getBoundingClientRect();
  const to = viewer.getBoundingClientRect();
  const dx = from.left + from.width / 2 - to.left - to.width / 2;
  const dy = from.top + from.height / 2 - to.top - to.height / 2;
  const scale = Math.min(1, from.width / to.width);
  return viewer.animate([
    { transform: "translate(" + dx + "px," + dy + "px) scale(" + scale + ")", opacity: 0 },
    { transform: "none", opacity: 1 }
  ], {
    duration: closing ? 180 : 240,
    direction: closing ? "reverse" : "normal",
    easing: closing ? "ease-in" : "cubic-bezier(.22,.68,.25,1)"
  });
}

for (const link of document.querySelectorAll(".enlarge")) {
  link.addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    source = link.querySelector("img");
    const figure = link.closest("figure");
    image.src = link.href;
    image.alt = source.alt;
    viewer.style.setProperty("--ratio", source.width / source.height);
    caption.hidden = figure.id !== "fig-1";
    viewer.querySelector("#figure-title").textContent = caption.hidden
      ? figure.querySelector("figcaption strong").textContent + " " + image.alt
      : figure.querySelector("figcaption").textContent.trim();
    buildNotes(figure);
    showNotes(false);
    viewer.showModal();
    if (!reducedMotion.matches) animateViewer(false);
  });
}

async function closeViewer() {
  if (viewer.classList.contains("closing")) return;
  if (!reducedMotion.matches) {
    viewer.classList.add("closing");
    await animateViewer(true).finished;
    viewer.classList.remove("closing");
  }
  viewer.close();
}

viewer.querySelector("#close").addEventListener("click", closeViewer);
viewer.addEventListener("cancel", event => {
  event.preventDefault();
  closeViewer();
});
viewer.addEventListener("click", event => {
  if (event.target === viewer) closeViewer();
});

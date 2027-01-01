// What both pages share: the colours, the letters and the panel with the decisions. Everything is drawn on a canvas of 1920 x 1080.
export const C = { ink: "#0c0b09", cream: "#efe7d6", gold: "#f1c32d", red: "#c2152f", dim: "#a49e91", off: "#6f6a60", line: "#2b2924", panel: "#151411" }, W = 1920, H = 1080, GAME = 1280
const canvas = document.querySelector("canvas"); export const g = canvas.getContext("2d"); canvas.width = W; canvas.height = H
export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), sleep = ms => new Promise(r => setTimeout(r, ms))
export const image = src => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = src })
for (const [name, file, weight] of [["Title", "AlfaSlabOne-Regular.ttf", "400"], ["Mono", "JetBrainsMono.ttf", "100 800"]]) document.fonts.add(await new FontFace(name, `url(fonts/${file})`, { weight }).load())
export const about = await (await fetch("/about")).json()

export function text(s, x, y, size, color = C.cream, { font = "Mono", weight = 500, align = "left", max } = {}) { g.font = `${weight} ${size}px ${font}`; g.fillStyle = color; g.textAlign = align; g.textBaseline = "alphabetic"; g.fillText(s, x, y, max) }
/** Big letters in gold with a hard red shadow. */
export function sign(s, x, y, size, align = "left", d = 8) { const o = { font: "Title", weight: 400, align }; text(s, x + d, y + d, size, C.red, o); text(s, x, y, size, C.gold, o) }
function wrap(s, width, size) { g.font = `500 ${size}px Mono`; const out = [""]; for (const w of s.split(" ")) { const t = out.at(-1) ? out.at(-1) + " " + w : w; if (out.at(-1) && g.measureText(t).width > width) out.push(w); else out[out.length - 1] = t } return out }
/** The end of a game, over the picture. */
export function ending(title, line) { g.fillStyle = "#0c0b09cc"; g.fillRect(0, 0, GAME, H); sign(title, GAME / 2, H / 2, 120, "center"); text(line, GAME / 2, H / 2 + 80, 34, C.cream, { align: "center" }) }
/** The column on the right. `list` holds the decisions, the newest last: { question, short, answer, p, ms }. */
export function panel(list, count, { options, top, foot }) {
  const X = GAME + 48, w = W - 96 - X, f = 28, high = 72, up = foot.length * 38, d = list.at(-1); g.fillStyle = C.panel; g.fillRect(GAME, 0, W - GAME, H); g.fillStyle = C.line; g.fillRect(GAME, 0, 3, H)
  if (d) { text(">", X, 122, f, C.red, { weight: 800 }); wrap(d.question, w - f * 1.2, f).forEach((l, k) => text(l, X + f * 1.2, 122 + k * 38, f)) }
  options.forEach((o, k) => {
    const y = top + k * (high + 14), on = d?.answer === o; g.beginPath(); g.roundRect(X, y, 318, high, 12); if (on) { g.fillStyle = C.gold; g.fill() } g.strokeStyle = on ? C.gold : C.line; g.lineWidth = 3; g.stroke(); text(o, X + 26, y + 47, 32, on ? C.ink : C.off, { weight: 800 })
    if (on) { text(`${Math.round(d.p * 100)}%`, X + 340, y + 31, f, C.dim); text(`${Math.round(d.ms)} ms`, X + 340, y + 65, f, C.dim) }
  })
  const y = top + options.length * (high + 14) + 44, n = Math.floor((900 - up - y) / 40); list.slice(0, -1).reverse().slice(0, n).forEach((e, k) => { text(e.short, X, y + k * 40, f, C.off, { max: w - 190 }); text(e.answer, X + w, y + k * 40, f, C.off, { weight: 700, align: "right", max: 180 }) })
  g.fillStyle = C.line; g.fillRect(X, 902 - up, w, 3);[`${count} decisions, real time`, about.where[0].toUpperCase() + about.where.slice(1), ...foot].forEach((l, k) => text(l, X, 944 - up + k * 38, f, k ? C.dim : C.cream))
}

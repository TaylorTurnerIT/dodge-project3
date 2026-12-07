// Poster layout audit. Load index.html?audit; results are written to <pre id="audit-out">.
// Units are poster artboard px (1600x1200). Print scale: 1 px = 2.16 pt at 48x36 in.
(function () {
  const W = 1600, H = 1200, PT = 2.16;
  const textRects = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let node;
  while ((node = walker.nextNode())) {
    if (!node.textContent.trim()) continue;
    const el = node.parentElement;
    if (!el || el.closest('script,style,#audit-out,.deco')) continue;
    const cs = getComputedStyle(el);
    if (cs.visibility === 'hidden' || cs.display === 'none') continue;
    const r = document.createRange(); r.selectNodeContents(node);
    for (const b of r.getClientRects()) {
      if (b.width < 1 || b.height < 1) continue;
      const fs = parseFloat(cs.fontSize);
      // ink box: line boxes include leading, so trim ~22% above and ~14% below
      const ink = { left: b.left, right: b.right, top: b.top + Math.max(0, (b.height - fs) / 2) + 0.22 * fs, bottom: b.bottom - Math.max(0, (b.height - fs) / 2) - 0.14 * fs };
      textRects.push({ el, text: node.textContent.trim().slice(0, 40), b: ink, size: fs });
    }
  }
  const inter = (a, b) => Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left)) * Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
  const shrink = (b, k) => ({ left: b.left + k, right: b.right - k, top: b.top + k, bottom: b.bottom - k });
  const issues = { textOverlap: [], textOnGraphic: [], clipped: [], offCanvas: [] };
  // 1. text-text overlaps (ink boxes shrunk by 1px to ignore touching line boxes)
  for (let i = 0; i < textRects.length; i++) for (let j = i + 1; j < textRects.length; j++) {
    const a = textRects[i], c = textRects[j];
    if (a.el === c.el && a.text === c.text) continue;
    const area = inter(shrink(a.b, 0.5), shrink(c.b, 0.5));
    if (area > 2) issues.textOverlap.push(`${a.text} ⟷ ${c.text} (${area.toFixed(0)}px²)`);
  }
  // 2. text over graphics that are not its own background (images, chart marks, decoration)
  const graphics = [...document.querySelectorAll('img, .deco .sq, .deco .dot, svg rect, svg circle, svg path, svg line')]
    .filter(g => !g.closest('defs') && !g.closest('.pieces,.mods,.echo,.letters'));
  for (const t of textRects) {
    if (t.el.closest('.tag,.ptitle,figcaption')) continue; // intentional labels with own background
    for (const g of graphics) {
      if (g.tagName === 'line' && g.getAttribute('stroke') === '#3d4d7a') continue; // gridlines
      if (g.tagName === 'rect' && g.parentNode.id === 'scatter' && g === g.parentNode.firstElementChild) continue;
      let gb = g.getBoundingClientRect();
      const clip = g.closest('.heroimg,.hero');
      if (clip) { const cb = clip.getBoundingClientRect(); gb = { left: Math.max(gb.left, cb.left), right: Math.min(gb.right, cb.right), top: Math.max(gb.top, cb.top), bottom: Math.min(gb.bottom, cb.bottom), width: 1, height: 1 }; }
      if (gb.width * gb.height > 0.9 * W * H) continue;
      const area = inter(shrink(t.b, 0.5), gb);
      if (area > 3) { issues.textOnGraphic.push(`${t.text} on <${g.tagName}${g.className && g.className.baseVal === undefined ? '.' + g.className : ''}> (${area.toFixed(0)}px²)`); }
    }
  }
  // 3. text clipped by / escaping its container
  const containers = '.panel,.chartbox,svg,.box,.heroimg,figure,.side,.mod,footer,header,.credits,.take';
  for (const t of textRects) {
    const box = t.el.closest(containers) || (t.el.ownerSVGElement);
    if (!box) continue;
    const cb = box.getBoundingClientRect();
    const pad = box.classList && box.classList.contains('panel') ? 4 : 0; // 4px panel border
    if (t.el.closest('.ptitle')) continue;
    if (t.b.left < cb.left + pad - 0.5 || t.b.right > cb.right - pad + 0.5 || t.b.top < cb.top + pad - 0.5 || t.b.bottom > cb.bottom - pad + 0.5)
      issues.clipped.push(`${t.text} escapes ${box.id || box.className.baseVal || box.className || box.tagName}`);
    if (t.b.right > W || t.b.bottom > H || t.b.left < 0 || t.b.top < 0) issues.offCanvas.push(t.text);
  }
  // 4. sizes and ink
  const sizes = textRects.map(t => t.size);
  const words = document.body.innerText.split(/\s+/).filter(w => /[A-Za-z0-9]/.test(w)).length;
  const svgWords = [...document.querySelectorAll('svg text')].map(t => t.textContent).join(' ').split(/\s+/).filter(Boolean).length;
  // graphic area share inside panels: images + top-level svgs
  let gArea = 0, pArea = 0;
  document.querySelectorAll('.panel').forEach(p => { const b = p.getBoundingClientRect(); pArea += b.width * b.height; });
  document.querySelectorAll('.panel img, .panel svg').forEach(g => {
    if (g.parentElement.closest('svg')) return;
    const b = g.getBoundingClientRect(); gArea += b.width * b.height;
  });
  const small = textRects.filter(t => t.size * PT < 24).map(t => `${t.text} (${(t.size * PT).toFixed(0)}pt)`);
  issues.textOnGraphic = [...new Set(issues.textOnGraphic.map(x => x.replace(/ \(\d+px²\)$/, '')))];
  const wc = t => t.split(/\s+/).filter(w => /[A-Za-z0-9]/.test(w)).length;
  const perPanel = {};
  document.querySelectorAll('header,.panel,footer').forEach(p => { perPanel[p.id || p.tagName.toLowerCase()] = wc(p.innerText); });
  const freeBottom = {};
  document.querySelectorAll('.panel').forEach(p => { const pb = p.getBoundingClientRect(); let m = pb.top;
    p.querySelectorAll('*').forEach(c => { if (c.closest('.ptitle')) return; const b = c.getBoundingClientRect(); if (b.height > 0) m = Math.max(m, b.bottom); });
    freeBottom[p.id] = Math.round(pb.bottom - 4 - m); });
  const out = {
    textOverlap: issues.textOverlap.length, textOnGraphic: issues.textOnGraphic.length,
    clipped: issues.clipped.length, offCanvas: issues.offCanvas.length,
    minFontPt: +(Math.min(...sizes) * PT).toFixed(1), textUnder24pt: small.length,
    words: Object.values(perPanel).reduce((a, b) => a + b, 0), perPanel, freeBottom, graphicAreaShare: +(gArea / pArea).toFixed(3),
    details: { ...issues, small: small.slice(0, 40) }
  };
  const pre = document.createElement('pre'); pre.id = 'audit-out'; pre.style.display = 'none';
  pre.textContent = JSON.stringify(out, null, 1); document.body.appendChild(pre);
})();

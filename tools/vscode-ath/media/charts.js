// Small multiples of history columns: one series per chart, one y axis, a crosshair shared
// across every chart on the page, values in a tooltip.
(function () {
	'use strict';
	const NS = 'http://www.w3.org/2000/svg';
	const H = 150;
	const M = { l: 58, r: 12, t: 8, b: 24 };
	const charts = [];
	const tip = () => document.getElementById('tip');

	function fmt(v) {
		if (v === undefined || v === null || !isFinite(v) || Math.abs(v) >= 1e300) {
			return '-';
		}
		const a = Math.abs(v);
		if (a !== 0 && (a < 1e-3 || a >= 1e5)) {
			return v.toExponential(2).replace('e+', 'e');
		}
		return String(Number(v.toPrecision(4)));
	}

	function niceStep(span, n) {
		const raw = span / n;
		const p = Math.pow(10, Math.floor(Math.log10(raw)));
		const f = raw / p;
		return p * (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10);
	}

	function linTicks(lo, hi, n) {
		const s = niceStep(hi - lo, n);
		const out = [];
		for (let v = Math.ceil(lo / s) * s; v <= hi + s * 1e-9; v += s) {
			out.push(Math.abs(v) < s * 1e-9 ? 0 : v);
		}
		return out;
	}

	function logTicks(lo, hi) {
		const a = Math.floor(Math.log10(lo));
		const b = Math.ceil(Math.log10(hi));
		const out = [];
		const mult = b - a <= 1 ? [1, 2, 5] : b - a <= 3 ? [1, 3] : [1];
		for (let e = a; e <= b; e++) {
			for (const m of mult) {
				const v = m * Math.pow(10, e);
				if (v >= lo * 0.999 && v <= hi * 1.001) {
					out.push(v);
				}
			}
		}
		return out.length >= 3 ? out : linTicks(lo, hi, 3).filter(v => v > 0);
	}

	function el(tag, attrs, parent) {
		const e = document.createElementNS(NS, tag);
		for (const k in attrs) {
			e.setAttribute(k, attrs[k]);
		}
		if (parent) {
			parent.appendChild(e);
		}
		return e;
	}

	function bisect(xs, x) {
		let lo = 0;
		let hi = xs.length - 1;
		while (hi - lo > 1) {
			const mid = (lo + hi) >> 1;
			if (xs[mid] < x) {
				lo = mid;
			} else {
				hi = mid;
			}
		}
		return Math.abs(xs[lo] - x) <= Math.abs(xs[hi] - x) ? lo : hi;
	}

	function draw(c) {
		const { svg, spec } = c;
		const W = Math.max(240, svg.parentElement.clientWidth);
		svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
		svg.setAttribute('height', H);
		svg.textContent = '';
		const xs = spec.x;
		const ys = spec.y;
		// 1.8e308 is how Athena++ writes "no limit" (dt_visc without viscosity)
		const ok = ys.map(v => isFinite(v) && Math.abs(v) < 1e300 && (!spec.log || v > 0));
		const vals = ys.filter((v, i) => ok[i]);
		if (vals.length < 2) {
			c.scale = null;
			const t = el('text', { x: M.l, y: H / 2, class: 'tick' }, svg);
			t.textContent = 'not enough points yet';
			return;
		}
		let lo = Math.min(...vals);
		let hi = Math.max(...vals);
		const log = spec.log && lo > 0;
		if (log) {
			lo = lo / 1.15;
			hi = hi * 1.15;
		} else {
			if (hi === lo) {
				const d = Math.abs(hi) * 0.01 || 1;
				lo -= d;
				hi += d;
			}
			const pad = (hi - lo) * 0.06;
			lo -= pad;
			hi += pad;
		}
		const x0 = xs[0];
		const x1 = xs[xs.length - 1] > x0 ? xs[xs.length - 1] : x0 + 1;
		const X = v => M.l + (v - x0) / (x1 - x0) * (W - M.l - M.r);
		const Y = log
			? v => M.t + (Math.log10(hi) - Math.log10(v)) / (Math.log10(hi) - Math.log10(lo)) * (H - M.t - M.b)
			: v => M.t + (hi - v) / (hi - lo) * (H - M.t - M.b);
		c.scale = { X, Y, x0, x1, W };
		for (const v of log ? logTicks(lo, hi) : linTicks(lo, hi, 4)) {
			const y = Y(v);
			el('line', { x1: M.l, x2: W - M.r, y1: y, y2: y, class: 'grid-line' }, svg);
			const t = el('text', { x: M.l - 8, y: y + 3.5, 'text-anchor': 'end', class: 'tick' }, svg);
			t.textContent = fmt(v);
		}
		if (!log && lo < 0 && hi > 0) {
			el('line', { x1: M.l, x2: W - M.r, y1: Y(0), y2: Y(0), class: 'zero' }, svg);
		}
		el('line', { x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b, class: 'axis-line' }, svg);
		for (const v of linTicks(x0, x1, Math.max(3, Math.floor(W / 110)))) {
			const t = el('text', { x: X(v), y: H - 6, 'text-anchor': 'middle', class: 'tick' }, svg);
			t.textContent = fmt(v);
		}
		let d = '';
		let pen = false;
		for (let i = 0; i < xs.length; i++) {
			if (!ok[i]) {
				pen = false;
				continue;
			}
			d += `${pen ? 'L' : 'M'}${X(xs[i]).toFixed(1)},${Y(ys[i]).toFixed(1)}`;
			pen = true;
		}
		el('path', { d, class: 'series' }, svg);
		c.cross = el('line', { y1: M.t, y2: H - M.b, class: 'cross', visibility: 'hidden' }, svg);
		c.marker = el('circle', { r: 4, class: 'marker', visibility: 'hidden' }, svg);
		const hit = el('rect', { x: M.l, y: 0, width: W - M.l - M.r, height: H, fill: 'transparent' }, svg);
		hit.addEventListener('mousemove', ev => {
			const r = svg.getBoundingClientRect();
			const px = (ev.clientX - r.left) * (W / r.width);
			const x = x0 + (px - M.l) / (W - M.l - M.r) * (x1 - x0);
			hover(x, c, ev);
		});
		hit.addEventListener('mouseleave', () => hover(null));
	}

	function hover(x, source, ev) {
		const t = tip();
		if (x === null) {
			charts.forEach(c => {
				c.cross?.setAttribute('visibility', 'hidden');
				c.marker?.setAttribute('visibility', 'hidden');
			});
			t.hidden = true;
			return;
		}
		for (const c of charts) {
			if (!c.scale || !c.cross) {
				continue;
			}
			const i = bisect(c.spec.x, x);
			const xv = c.spec.x[i];
			const yv = c.spec.y[i];
			const px = c.scale.X(xv);
			c.cross.setAttribute('x1', px);
			c.cross.setAttribute('x2', px);
			c.cross.setAttribute('visibility', 'visible');
			if (isFinite(yv) && (!c.spec.log || yv > 0)) {
				c.marker.setAttribute('cx', px);
				c.marker.setAttribute('cy', c.scale.Y(yv));
				c.marker.setAttribute('visibility', 'visible');
			}
			if (c === source) {
				t.innerHTML = `<span class="t">${fmt(xv)} ${c.spec.unit}</span>&nbsp;&nbsp;${c.spec.name} <b>${fmt(yv)}</b>`;
				t.hidden = false;
				const w = t.offsetWidth;
				t.style.left = `${Math.min(ev.clientX + 14, window.innerWidth - w - 8)}px`;
				t.style.top = `${ev.clientY - 36}px`;
			}
		}
	}

	// specs: [{name, note, x, y, log, unit}]
	function render(container, specs) {
		charts.length = 0;
		container.textContent = '';
		for (const spec of specs) {
			const box = document.createElement('div');
			box.className = 'chart';
			const last = spec.y.length ? spec.y[spec.y.length - 1] : undefined;
			box.innerHTML = `<div class="ctitle"><span class="name"></span><span class="note"></span>`
				+ `<span class="last">${fmt(last)}</span></div>`;
			box.querySelector('.name').textContent = spec.name;
			box.querySelector('.note').textContent = spec.note || '';
			const svg = el('svg', { role: 'img', 'aria-label': `${spec.name} against time` }, box);
			container.appendChild(box);
			charts.push({ svg, spec });
		}
		charts.forEach(draw);
	}

	let raf = 0;
	new ResizeObserver(() => {
		cancelAnimationFrame(raf);
		raf = requestAnimationFrame(() => charts.forEach(draw));
	}).observe(document.body);

	window.Charts = { render, fmt };
})();

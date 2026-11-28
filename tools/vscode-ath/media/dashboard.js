// Renders a run, campaign or verification from the state the extension posts.
(function () {
	'use strict';
	const vscode = acquireVsCodeApi();
	const app = document.getElementById('app');
	const dir = decodeURIComponent(document.body.dataset.dir);
	const saved = vscode.getState() || {};
	vscode.setState({ ...saved, dir });
	let state = null;
	let hst = null;
	let drawnFigures = '';
	let drawnCharts = '';

	const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
	const cls = s => 's-' + String(s || 'unknown').replace(/\s+/g, '-');
	const icon = n => `<i class="codicon codicon-${n}"></i>`;
	const pill = (s, small) => `<span class="pill ${small ? 'small ' : ''}${cls(s)}"><span class="dot"></span>${esc(s)}</span>`;
	const btn = (action, label, ic, kind) =>
		`<button class="btn ${kind || ''}" data-action="${action}">${icon(ic)}${esc(label)}</button>`;
	const openBtn = (file, label, ic) =>
		`<button class="btn" data-open="${esc(file)}">${icon(ic)}${esc(label)}</button>`;
	const join = (...p) => p.join('/');

	function header(s, kindLabel) {
		const parent = s.parent
			? `<span class="sep">/</span><span class="link" data-dashboard="${esc(s.parent.dir)}">${esc(s.parent.kind === 'sweep' ? 'campaign' : 'verification')} ${esc(s.parent.name)}</span>`
			: '';
		const verdict = s.verdict && s.verdict !== s.status ? pill(s.verdict) : '';
		return `<div class="crumbs"><span class="kind">${kindLabel}</span>${parent}<span class="sep">·</span><span>${esc(s.problem)}</span></div>
			<div class="titlerow"><h1>${esc(s.name)}</h1>${pill(s.status)}${verdict}</div>
			<div class="sub"><span class="mono">${esc(s.rel)}</span>${s.reason ? ` · <span class="reason">${esc(s.reason)}</span>` : ''}</div>`;
	}

	// -- a run ------------------------------------------------------------------------------

	function runView(s) {
		const p = s.progress;
		const pct = Math.max(0, Math.min(1, p.fraction || 0));
		const tools = [
			s.active ? btn('stop', 'Stop', 'debug-stop', 'danger') : '',
			s.resumable ? btn('resume', 'Resume', 'debug-continue', 'primary') : '',
			btn('check', 'Check', 'checklist', s.active || s.resumable ? '' : 'primary'),
			btn('redraw', 'Redraw', 'graph'),
			btn('draw', 'Draw…', 'symbol-color'),
			btn('movie', 'Movie…', 'device-camera-video'),
			btn('rerun', 'Run again…', 'debug-restart'),
			btn('compare', 'Compare…', 'diff'),
			btn('note', s.note ? 'Edit note' : 'Note…', 'note'),
			'<span class="spacer"></span>',
			openBtn(join(s.dir, 'README.md'), 'README', 'markdown'),
			openBtn(join(s.dir, 'athinput'), 'Input', 'file-code'),
			btn('followLog', 'Log', 'output'),
			btn('reveal', 'Folder', 'folder-opened'),
			s.active ? '' : btn('delete', 'Delete', 'trash', 'quiet-danger'),
		].join('');
		const b = s.build;
		const provenance = `<details${b.uncommitted || b.dirty ? ' open' : ''}><summary>build and source</summary><table class="kv">
			<tr><td>binary</td><td class="mono">${esc(b.binary)}</td></tr>
			<tr><td>commit</td><td class="mono">${esc(b.commit)} ${esc(b.branch)}${b.dirty ? ' <span class="warn-text">+ uncommitted changes</span>' : ''}</td></tr>
			<tr><td>generator</td><td class="mono">${esc(b.pgen)} ${esc(b.pgenSha)}</td></tr>
			${b.pluginSha ? `<tr><td>problem plugin</td><td class="mono">${esc(b.pluginSha)}</td></tr>` : ''}
			<tr><td>configure</td><td class="mono">${esc(b.configure)}</td></tr>
			${b.rerunOf ? `<tr><td>rerun of</td><td class="mono">${esc(b.rerunOf)}${b.exact ? ' (exact)' : ''}</td></tr>` : ''}
			${s.figureSet ? `<tr><td>figures</td><td>preset ${esc(s.figureSet.preset)}${s.figureSet.style ? `, style ${esc(s.figureSet.style)}` : ''}</td></tr>` : ''}
			</table>${b.source ? `<div class="hint"><span class="link" data-reveal="${esc(b.source)}">source/</span> keeps the generator and the problem plugin${b.uncommitted ? ', and the uncommitted diff of src/' : ''}: the run can be read and rebuilt as it was.
			<span class="link" data-action="rerunExact">Run it again exactly</span></div>` : ''}</details>`;
		const drop = p.drop ? `${p.drop.toFixed(p.drop < 10 ? 1 : 0)}×` : '-';
		const stats = [
			['ETA', p.eta], ['elapsed', p.elapsed], ['estimate', p.estimate], ['cycle', p.cycle],
			['dt', p.dt + (p.limit ? ` <span class="muted">${p.limit}</span>` : ''), false, true],
			['dt drop', drop, p.drop && p.drop > 10], [`cycles / ${p.unit.replace(/s$/, '')}`, p.perUnit],
		].map(([k, v, alert, html]) => `<div class="stat"><div class="k">${esc(k)}</div><div class="v${alert ? ' alert' : ''}">${html ? v : esc(v)}</div></div>`).join('');
		const checks = s.checks.length
			? `<table>${s.checks.map(c => `<tr><td>${pill(c.status, true)}</td><td>${esc(c.name)}</td><td class="detail">${esc(c.detail)}</td></tr>`).join('')}</table>`
			: `<div class="empty">${s.active ? 'checked when the run ends' : 'not checked yet — Check runs it'}</div>`;
		const changedKeys = new Set(s.changed.map(c => c[0]));
		const changed = s.changed.length
			? `<table class="kv">${s.changed.map(([k, v]) => `<tr class="changed"><td>${esc(k)}</td><td class="num">${esc(v)}</td></tr>`).join('')}</table>`
			: '<div class="empty">all defaults</div>';
		const all = `<details><summary>all ${s.params.length} parameters</summary><table class="kv">${s.params.map(([k, v]) =>
			`<tr class="${changedKeys.has(k) ? 'changed' : ''}"><td>${esc(k)}</td><td class="num">${esc(v)}</td></tr>`).join('')}</table></details>`;
		const derived = s.derived.length ? `<details><summary>${s.derived.length} derived quantities</summary><table class="kv">${s.derived.map(([k, v]) =>
			`<tr><td>${esc(k)}</td><td class="num">${esc(v)}</td></tr>`).join('')}</table></details>` : '';
		const log = s.log.map(l => {
			const c = /^### ath|ath:/.test(l) ? 'ath' : /error|fatal|abort|nan/i.test(l) ? 'bad' : '';
			return c ? `<span class="${c}">${esc(l)}</span>` : esc(l);
		}).join('\n');
		skeleton('run', `<div id="head"></div><nav class="toolbar" id="toolbar"></nav>
			<section class="grid">
				<div class="card" id="progress"></div>
				<div class="card"><h2>${icon('pulse')} History <span class="right" id="hst-note"></span></h2>
					<div class="chips" id="chips"></div><div class="charts" id="charts"></div></div>
				<div class="card" id="health"></div>
				<div class="card" id="params"></div>
				<div class="card"><h2>${icon('graph')} Figures <span class="count" id="fig-count"></span>
					<span class="right"><span class="link" data-action="redraw">redraw</span></span></h2><div id="rendering"></div><div class="gallery" id="gallery"></div></div>
				<div class="card" id="log"></div>
			</section>`);
		put('head', header(s, 'Run') + (s.note ? `<div class="note">${icon('note')}<span>${esc(s.note).replace(/\n/g, '<br>')}</span>`
			+ `<span class="link" data-action="note">edit</span></div>` : ''));
		put('toolbar', tools);
		put('progress', `<div class="prog-top"><span class="big">${esc(p.now)}</span><span class="of">/ ${esc(p.total)} ${esc(p.unit)}</span>
			<span class="pct">${(100 * pct).toFixed(1)}%</span></div>
			<div class="bar ${cls(s.outcome)}"><span style="width:${(100 * pct).toFixed(2)}%"></span></div>
			<div class="stats">${stats}</div>`);
		put('health', `<h2>${icon('checklist')} Health <span class="count">${esc(s.verdict)}</span></h2>${checks}`);
		put('params', `<h2>${icon('settings')} Parameters <span class="count">changed from the defaults</span></h2>${changed}${all}${derived}${provenance}`);
		put('rendering', s.jobs.length ? s.jobs.map(j => `<div class="job">${icon('loading codicon-modifier-spin')}<span class="t">${esc(j.title)}</span>`
			+ `<span class="jb"><span style="width:${(100 * j.fraction).toFixed(1)}%"></span></span><span class="muted">${esc(j.progress)}</span>`
			+ `<span class="link" data-stopjob="${esc(j.id)}">stop</span></div>`).join('') : '');
		put('log', `<h2>${icon('output')} Log <span class="right"><span class="link" data-open="${esc(join(s.dir, 'log.txt'))}">open log.txt</span></span></h2>
			<pre class="log">${log || '<span class="muted">nothing yet</span>'}</pre>`);
		figuresView(s.figures);
		historyView();
	}

	function skeleton(kind, html) {
		if (app.dataset.kind !== kind) {
			app.dataset.kind = kind;
			app.innerHTML = html;
			drawnFigures = '';
			drawnCharts = '';
		}
	}

	function put(id, html) {
		const e = document.getElementById(id);
		if (e && e._html !== html) {
			e.innerHTML = html;
			e._html = html;
		}
	}

	function figuresView(figs) {
		const g = document.getElementById('gallery');
		if (!g) {
			return;
		}
		const sig = figs.map(f => f.uri || f.name).join('|');
		if (sig === drawnFigures) {
			return;
		}
		drawnFigures = sig;
		document.getElementById('fig-count').textContent = figs.length ? `${figs.length}` : '';
		if (!figs.length) {
			g.innerHTML = `<div class="empty">none yet — drawn when the run ends, or <span class="link" data-action="redraw">now</span></div>`;
			return;
		}
		g.innerHTML = figs.map(f => {
			const name = esc(f.name);
			if (f.kind === 'image') {
				const vec = f.vector ? `<span class="alt link" data-open="${esc(f.vector)}">${esc(f.vector.split('.').pop().toUpperCase())}</span>` : '';
				return `<figure class="tile" data-open="${esc(f.path)}" title="open ${name}"><img src="${esc(f.uri)}" loading="lazy" alt="${name}">`
					+ `<figcaption>${icon('file-media')}${name}${vec}</figcaption></figure>`;
			}
			if (f.kind === 'video') {
				const still = f.uri ? `<img src="${esc(f.uri)}" loading="lazy" alt="${name}">` : '';
				return `<figure class="tile video" data-external="${esc(f.path)}" title="play in the system player">`
					+ `<div class="poster${still ? ' still' : ''}">${still}${icon('play-circle')}</div><figcaption>${icon('device-camera-video')}${name}`
					+ `<span class="alt link" data-open="${esc(f.path)}">in VS Code</span></figcaption></figure>`;
			}
			return `<figure class="tile video" data-open="${esc(f.path)}"><div class="poster">${icon('file-pdf')}</div><figcaption>${name}</figcaption></figure>`;
		}).join('');
	}

	// -- history ----------------------------------------------------------------------------

	function selectedColumns() {
		const st = vscode.getState() || {};
		if (st.cols) {
			return st.cols;
		}
		const cols = (hst && hst.columns) || [];
		const preferred = ['dt', 'disk_mass', 'mdot_in', 'm_in', 'n_pfloor', 'rho_min'].filter(c => cols.includes(c));
		return preferred.length > 2 ? preferred : ['dt', ...(state.userColumns || []).slice(0, 4)];
	}

	function historyView() {
		const chips = document.getElementById('chips');
		const box = document.getElementById('charts');
		if (!chips || !box) {
			return;
		}
		if (!hst || !hst.columns.length || !hst.data[0].length) {
			chips.innerHTML = '';
			box.innerHTML = `<div class="empty">no history yet</div>`;
			return;
		}
		const cols = selectedColumns().filter(c => hst.columns.includes(c));
		const sig = `${cols.join(',')}|${hst.data[0].length}|${hst.data[0][hst.data[0].length - 1]}`;
		if (sig === drawnCharts) {
			return;
		}
		drawnCharts = sig;
		chips.innerHTML = hst.columns.filter(c => c !== 'time').map(c =>
			`<span class="chip${cols.includes(c) ? ' on' : ''}" data-col="${esc(c)}">${esc(c)}</span>`).join('');
		const u = state.timeUnit || 1;
		const x = hst.data[0].map(t => t / u);
		const specs = cols.map(c => {
			const y = hst.data[hst.columns.indexOf(c)];
			if (/mass/.test(c) && y.length && y[0]) {
				const m0 = y[0];
				return { name: c, note: 'relative to t = 0', x, y: y.map(v => (v - m0) / m0), unit: state.unit };
			}
			const pos = y.filter(v => v > 0);
			const log = c === 'dt' || (pos.length === y.length && Math.max(...pos) / Math.min(...pos) > 50);
			return { name: c, note: log ? 'log' : '', x, y, log, unit: state.unit };
		});
		document.getElementById('hst-note').textContent = `${hst.data[0].length} rows · against ${state.unit}`;
		window.Charts.render(box, specs);
	}

	// -- a campaign or a verification --------------------------------------------------------

	const ORDER = ['running', 'queued', 'ok', 'completed', 'done', 'warn', 'no data', 'stopped', 'FAIL', 'failed', 'collapsed', 'killed', 'lost'];

	function groupView(s) {
		const isSweep = s.kind === 'sweep';
		const tools = [
			s.active ? btn('stop', isSweep ? 'Stop campaign' : 'Stop', 'debug-stop', 'danger') : '',
			s.resumable ? btn('resume', 'Resume', 'debug-continue', 'primary') : '',
			isSweep ? btn('check', 'Check all', 'checklist', s.active ? '' : 'primary') : '',
			isSweep ? btn('redraw', 'Redraw', 'graph') : '',
			'<span class="spacer"></span>',
			s.hasReport ? openBtn(join(s.dir, 'REPORT.md'), 'Report', 'markdown') : '',
			s.hasGallery ? openBtn(join(s.dir, 'GALLERY.md'), 'Gallery', 'files') : '',
			isSweep ? openBtn(join(s.dir, 'plan.toml'), 'Plan', 'settings') : '',
			btn('reveal', 'Folder', 'folder-opened'),
		].join('');
		const total = s.runs.length || 1;
		const counts = Object.entries(s.counts).sort((a, b) => ORDER.indexOf(a[0]) - ORDER.indexOf(b[0]));
		const stack = counts.map(([k, v]) => `<span class="${cls(k)}" style="flex:${v}" title="${esc(k)}: ${v}"></span>`).join('');
		const legend = counts.map(([k, v]) => `<span class="${cls(k)}"><span class="sw"></span>${esc(k)} <b>${v}</b></span>`).join('');
		const rows = s.rows.length ? `<h2>${icon('beaker')} Results <span class="count">${esc(s.verdict)}</span></h2><table>${
			groupRows(s.rows)}</table>` : '';
		const vary = s.varying || [];
		const head = `<tr><th>run</th><th>state</th><th>progress</th>${vary.map(v => `<th>${esc(v)}</th>`).join('')}${vary.length ? '' : '<th>changed</th>'}<th>time</th></tr>`;
		const body = s.runs.map(r => `<tr class="click" data-dashboard="${esc(r.dir)}"><td>${esc(r.name)}</td><td>${pill(r.outcome, true)}</td>`
			+ `<td><span class="mini ${cls(r.outcome)}"><span style="width:${(100 * Math.min(1, r.fraction || 0)).toFixed(1)}%;background:var(--c)"></span></span></td>`
			+ (vary.length ? r.values.map(v => `<td class="num">${esc(v)}</td>`).join('') : `<td class="num">${esc(r.changed)}</td>`)
			+ `<td class="num">${esc(r.eta ? 'ETA ' + r.eta : r.took)}</td></tr>`).join('');
		const thumbs = s.runs.filter(r => r.thumb);
		const gallery = thumbs.length ? `<h2>${icon('graph')} Summaries <span class="count">${thumbs.length}</span></h2><div class="gallery">${
			thumbs.map(r => `<figure class="tile" data-dashboard="${esc(r.dir)}"><img src="${esc(r.thumb)}" loading="lazy" alt=""><figcaption>${pill(r.outcome, true)} ${esc(r.name)}</figcaption></figure>`).join('')
		}</div>` : '';
		skeleton('group', `<div id="head"></div><nav class="toolbar" id="toolbar"></nav>
			<section class="grid">
				<div class="card" id="summary"></div>
				<div class="card" id="results"></div>
				<div class="card" id="table"></div>
				<div class="card" id="thumbs"></div>
			</section>`);
		put('head', header(s, isSweep ? 'Campaign' : 'Verification'));
		put('toolbar', tools);
		put('summary', `<h2>${icon('layers')} ${s.runs.length} ${isSweep ? 'runs' : 'cases'}</h2>
			${s.note ? `<p class="note">${esc(s.note)}</p>` : ''}
			<div class="stack">${stack}</div><div class="legend">${legend}</div>`);
		put('results', rows);
		document.getElementById('results').hidden = !rows;
		put('table', `<table>${head}${body}</table>`);
		put('thumbs', gallery);
		document.getElementById('thumbs').hidden = !gallery;
	}

	function groupRows(rows) {
		let last = null;
		return rows.map(c => {
			const g = c.group !== last ? `<tr class="group"><td colspan="3">${esc(c.group || '')}</td></tr>` : '';
			last = c.group;
			return `${g}<tr><td>${pill(c.status, true)}</td><td>${esc(c.name)}</td><td class="detail">${esc(c.detail)}</td></tr>`;
		}).join('');
	}

	// -- events -----------------------------------------------------------------------------

	function render() {
		if (!state) {
			return;
		}
		if (state.kind === 'run') {
			runView(state);
		} else {
			groupView(state);
		}
	}

	window.addEventListener('message', ev => {
		const m = ev.data;
		if (m.type !== 'state') {
			return;
		}
		if (m.state.hst !== undefined) {
			hst = m.state.hst;
		}
		state = m.state;
		render();
	});

	document.addEventListener('click', ev => {
		const t = ev.target.closest('[data-action],[data-open],[data-external],[data-dashboard],[data-col],[data-stopjob],[data-reveal]');
		if (!t) {
			return;
		}
		ev.stopPropagation();
		if (t.dataset.col) {
			const cols = selectedColumns().slice();
			const i = cols.indexOf(t.dataset.col);
			i >= 0 ? cols.splice(i, 1) : cols.push(t.dataset.col);
			vscode.setState({ ...(vscode.getState() || {}), dir, cols });
			historyView();
		} else if (t.dataset.action) {
			vscode.postMessage({ cmd: 'action', action: t.dataset.action });
		} else if (t.dataset.open) {
			vscode.postMessage({ cmd: 'open', path: t.dataset.open });
		} else if (t.dataset.external) {
			vscode.postMessage({ cmd: 'external', path: t.dataset.external });
		} else if (t.dataset.dashboard) {
			vscode.postMessage({ cmd: 'dashboard', dir: t.dataset.dashboard });
		} else if (t.dataset.stopjob) {
			vscode.postMessage({ cmd: 'stopJob', id: t.dataset.stopjob });
		} else if (t.dataset.reveal) {
			vscode.postMessage({ cmd: 'reveal', path: t.dataset.reveal });
		}
	});

	vscode.postMessage({ cmd: 'ready' });
})();

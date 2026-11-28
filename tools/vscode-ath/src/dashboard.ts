// One editor tab per run, campaign or verification: progress, health, history charts,
// figures and the log, live while it runs, with the actions a click away.

import * as crypto from 'crypto';
import * as fs from 'fs';
import * as path from 'path';
import * as vscode from 'vscode';
import { Ath } from './ath';
import { readHst, thin } from './hst';
import {
	ACTIVE, GroupInfo, RunInfo, changed, dtDrop, figures, fmtDuration, fmtNum, hstFile, jobProgress, outcome, poster, tail,
} from './model';
import { Monitor } from './monitor';

const BUILTIN = new Set(['time', 'dt', 'mass', '1-mom', '2-mom', '3-mom', '1-KE', '2-KE', '3-KE',
	'tot-E', '1-ME', '2-ME', '3-ME']);

export class Dashboards implements vscode.WebviewPanelSerializer {
	private panels = new Map<string, Dashboard>();

	constructor(private ctx: vscode.ExtensionContext, private ath: Ath, private monitor: Monitor) {
		ctx.subscriptions.push(vscode.window.registerWebviewPanelSerializer('ath.dashboard', this));
	}

	open(dir: string): void {
		const existing = this.panels.get(dir);
		if (existing) {
			existing.panel.reveal();
			return;
		}
		const panel = vscode.window.createWebviewPanel('ath.dashboard', path.basename(dir),
			vscode.ViewColumn.Active, this.options(dir));
		this.adopt(panel, dir);
	}

	close(dir: string): void {
		this.panels.get(dir)?.panel.dispose();
	}

	async deserializeWebviewPanel(panel: vscode.WebviewPanel, state: any): Promise<void> {
		const dir = state?.dir;
		if (!dir || !fs.existsSync(dir)) {
			panel.dispose();
			return;
		}
		panel.webview.options = this.options(dir);
		this.adopt(panel, dir);
	}

	private options(dir: string): vscode.WebviewPanelOptions & vscode.WebviewOptions {
		const roots = [vscode.Uri.joinPath(this.ctx.extensionUri, 'media'), vscode.Uri.file(this.ath.results),
			vscode.Uri.file(dir)];
		try {
			roots.push(vscode.Uri.file(fs.realpathSync(this.ath.results)), vscode.Uri.file(fs.realpathSync(dir)));
		} catch { /* a missing results/ is shown as empty */ }
		return { enableScripts: true, retainContextWhenHidden: true, localResourceRoots: roots,
			enableFindWidget: true };
	}

	private adopt(panel: vscode.WebviewPanel, dir: string): void {
		const d = new Dashboard(this.ctx, this.ath, this.monitor, panel, dir);
		this.panels.set(dir, d);
		panel.onDidDispose(() => {
			this.panels.delete(dir);
			d.dispose();
		});
	}
}

class Dashboard implements vscode.Disposable {
	private disposables: vscode.Disposable[] = [];
	private signature = '';
	private hstSig = '';
	private timer: NodeJS.Timeout | undefined;

	constructor(private ctx: vscode.ExtensionContext, private ath: Ath, private monitor: Monitor,
		readonly panel: vscode.WebviewPanel, private dir: string) {
		panel.iconPath = vscode.Uri.joinPath(ctx.extensionUri, 'media', 'torus.svg');
		panel.webview.html = this.html();
		this.disposables.push(
			panel.webview.onDidReceiveMessage(m => this.onMessage(m)),
			monitor.onDidChange(() => this.push()),
			panel.onDidChangeViewState(() => panel.visible && this.push(true)),
		);
		this.tick();
	}

	dispose(): void {
		clearTimeout(this.timer);
		this.disposables.forEach(d => d.dispose());
	}

	// the monitor sees status files; figures, history and log change between its polls
	private tick(): void {
		this.push();
		const run = this.monitor.findRun(this.dir);
		const group = this.monitor.findGroup(this.dir);
		const busy = (run && ACTIVE.includes(run.status)) || (group && ACTIVE.includes(group.status));
		this.timer = setTimeout(() => this.tick(), busy ? 2000 : 8000);
	}

	private uri(file: string): string {
		let v = '';
		try {
			v = `?v=${Math.round(fs.statSync(file).mtimeMs)}`;
		} catch { /* gone */ }
		return this.panel.webview.asWebviewUri(vscode.Uri.file(file)).toString() + v;
	}

	private push(force = false): void {
		const state = this.state();
		if (!state) {
			return;
		}
		const { hst, ...rest } = state as any;
		const sig = JSON.stringify(rest);
		const hsig = hst ? `${hst.data[0]?.length}:${hst.data[0]?.[hst.data[0].length - 1]}` : '';
		if (!force && sig === this.signature && hsig === this.hstSig) {
			return;
		}
		const withHst = force || hsig !== this.hstSig;
		this.signature = sig;
		this.hstSig = hsig;
		this.panel.title = `${state.status === 'running' ? '▶ ' : ''}${state.name}`;
		this.panel.webview.postMessage({ type: 'state', state: withHst ? state : rest });
	}

	private state(): { name: string; status: string } | undefined {
		const run = this.monitor.findRun(this.dir);
		if (run) {
			return this.runState(run);
		}
		const group = this.monitor.findGroup(this.dir);
		return group ? this.groupState(group) : undefined;
	}

	// a PDF or SVG drawn for a paper has a PNG beside it: one tile, the vector file linked from it
	private figureList(dir: string) {
		const all = figures(dir);
		const png = new Set(all.filter(f => /\.png$/i.test(f)).map(f => f.slice(0, -4)));
		const vector = new Map(all.filter(f => /\.(pdf|svg)$/i.test(f) && png.has(f.slice(0, -4))).map(f => [f.slice(0, -4), f]));
		return all.filter(f => !(/\.(pdf|svg)$/i.test(f) && png.has(f.slice(0, -4)))).map(f => ({
			name: path.basename(f), path: f,
			kind: /\.(png|svg|gif)$/i.test(f) ? 'image' : /\.mp4$/i.test(f) ? 'video' : 'file',
			uri: /\.(png|svg|gif)$/i.test(f) ? this.uri(f) : /\.mp4$/i.test(f) && fs.existsSync(poster(f)) ? this.uri(poster(f)) : '',
			vector: vector.get(f.slice(0, -4)) ?? '',
		}));
	}

	private runState(r: RunInfo) {
		const p = r.progress;
		const u = r.timeUnit || 1;
		const unit = r.timeUnitName === 'orbit' ? 'orbits' : r.timeUnitName;
		const started = r.started ? Date.parse(r.started) : undefined;
		const ended = r.ended ? Date.parse(r.ended) : undefined;
		const elapsed = started ? ((ACTIVE.includes(r.status) ? Date.now() : ended ?? Date.now()) - started) / 1000 : undefined;
		const f = hstFile(r.dir);
		const h = f ? readHst(f) : undefined;
		const hst = h && h.columns.length ? thin(h, 700) : null;
		return {
			kind: 'run', dir: r.dir, name: r.name, id: r.id, rel: this.ath.rel(r.dir),
			problem: r.variant ? `${r.problem}:${r.variant}` : r.problem,
			parent: r.parent ? { kind: r.parent.kind, name: path.basename(r.parent.dir), dir: r.parent.dir } : null,
			status: r.status, reason: r.reason ?? '', verdict: r.health?.verdict ?? '', outcome: outcome(r),
			progress: {
				fraction: p.fraction ?? (r.status === 'completed' ? 1 : 0),
				now: p.time !== undefined ? fmtNum(Number((p.time / u).toFixed(3))) : '-',
				total: fmtNum(r.tlim / u), unit,
				eta: r.status === 'running' ? fmtDuration(p.eta_s) : '-',
				cycle: p.cycle ?? '-', dt: p.dt !== undefined ? fmtNum(p.dt) : '-',
				drop: dtDrop(p) ?? null,
				perUnit: p.cycles_per_time ? fmtNum(Number((p.cycles_per_time * u).toPrecision(3))) : '-',
				limit: p.dt_parabolic !== undefined && p.dt_hyperbolic !== undefined
					? (p.dt_parabolic < p.dt_hyperbolic ? 'viscous' : 'hyperbolic') : '',
				elapsed: fmtDuration(elapsed),
				estimate: r.estimate.seconds ? fmtDuration(r.estimate.seconds) : '-',
			},
			checks: r.health?.checks ?? [],
			changed: changed(r).map(([k, v]) => [k, fmtNum(v)]),
			params: Object.entries(r.params).map(([k, v]) => [k, fmtNum(v)]),
			derived: Object.entries(r.derived).filter(([, v]) => typeof v === 'number' || typeof v === 'string')
				.map(([k, v]) => [k, fmtNum(v)]),
			figures: this.figureList(r.dir),
			log: tail(path.join(r.dir, 'log.txt'), 16),
			hst, timeUnit: u, unit,
			userColumns: hst ? hst.columns.filter(c => !BUILTIN.has(c)) : [],
			active: ACTIVE.includes(r.status),
			resumable: ['stopped', 'failed', 'lost', 'collapsed'].includes(r.status),
			note: r.note ?? '',
			build: {
				binary: r.build?.binary ? path.basename(path.dirname(r.build.binary)) : '',
				commit: (r.build?.git?.commit ?? '').slice(0, 10), branch: r.build?.git?.branch ?? '',
				dirty: !!r.build?.git?.dirty, configure: (r.build?.configure ?? []).join(' '),
				pgen: r.source?.pgen ?? '', pgenSha: (r.source?.pgen_sha1 ?? r.build?.pgen_sha1 ?? '').slice(0, 10),
				pluginSha: (r.source?.problem_sha1 ?? '').slice(0, 10), uncommitted: !!r.source?.uncommitted,
				source: r.source && fs.existsSync(path.join(r.dir, 'source')) ? path.join(r.dir, 'source') : '',
				rerunOf: r.rerunOf ?? '', exact: !!r.exact,
			},
			figureSet: r.figureSet ? { preset: r.figureSet.preset ?? '', style: r.figureSet.style ?? '' } : null,
			jobs: this.monitor.snapshot.jobs.filter(j => j.run_dir === r.dir && j.status === 'running')
				.map(j => ({ id: j.id, title: j.title, progress: jobProgress(j),
					fraction: j.total ? j.done / j.total : 0 })),
		};
	}

	private groupState(g: GroupInfo) {
		const counts: Record<string, number> = {};
		g.runs.forEach(r => counts[outcome(r)] = (counts[outcome(r)] ?? 0) + 1);
		const gallery = path.join(g.dir, 'GALLERY.md');
		return {
			kind: g.kind, dir: g.dir, name: g.name, id: g.id, rel: this.ath.rel(g.dir), problem: g.problem,
			status: g.status, verdict: g.verdict ?? '', note: g.note ?? '', varying: g.varying,
			rows: g.rows ?? [], counts,
			hasGallery: fs.existsSync(gallery), hasReport: fs.existsSync(path.join(g.dir, 'REPORT.md')),
			runs: g.runs.map(r => ({
				name: r.name, dir: r.dir, status: r.status, outcome: outcome(r),
				fraction: r.status === 'completed' ? 1 : r.progress.fraction ?? 0,
				values: g.varying.map(k => fmtNum(r.params[k])),
				changed: changed(r).map(([k, v]) => `${k}=${fmtNum(v)}`).join(' '),
				eta: r.status === 'running' ? fmtDuration(r.progress.eta_s) : '',
				took: r.started && r.ended ? fmtDuration((Date.parse(r.ended) - Date.parse(r.started)) / 1000) : '',
				thumb: fs.existsSync(path.join(r.dir, 'figs', 'summary.png')) ? this.uri(path.join(r.dir, 'figs', 'summary.png')) : '',
			})),
			active: ACTIVE.includes(g.status),
			resumable: g.kind === 'sweep' && ['stopped', 'lost', 'killed'].includes(g.status),
		};
	}

	private onMessage(m: any): void {
		switch (m.cmd) {
			case 'open':
				vscode.commands.executeCommand('ath.openFile', m.path);
				break;
			case 'external':
				vscode.commands.executeCommand('ath.openExternal', m.path);
				break;
			case 'dashboard':
				vscode.commands.executeCommand('ath.openDashboard', m.dir);
				break;
			case 'action':
				vscode.commands.executeCommand(`ath.${m.action}`, this.dir);
				break;
			case 'ready':
				this.push(true);
				break;
			case 'reveal':
				vscode.commands.executeCommand('revealInExplorer', vscode.Uri.file(m.path));
				break;
			case 'stopJob': {
				const job = this.monitor.snapshot.jobs.find(j => j.id === m.id);
				if (job) {
					vscode.commands.executeCommand('ath.stopJob', { t: 'job', job });
				}
				break;
			}
		}
	}

	private html(): string {
		const nonce = crypto.randomBytes(16).toString('base64');
		const w = this.panel.webview;
		const media = (f: string) => w.asWebviewUri(vscode.Uri.joinPath(this.ctx.extensionUri, 'media', f));
		return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src ${w.cspSource} data:; media-src ${w.cspSource}; style-src ${w.cspSource} 'unsafe-inline'; font-src ${w.cspSource}; script-src 'nonce-${nonce}';">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link href="${media('codicon.css')}" rel="stylesheet">
<link href="${media('dashboard.css')}" rel="stylesheet">
<title>${path.basename(this.dir)}</title>
</head>
<body data-dir="${encodeURIComponent(this.dir)}">
<main id="app"><div class="loading">reading ${path.basename(this.dir)}…</div></main>
<div id="tip" class="tip" hidden></div>
<script nonce="${nonce}" src="${media('charts.js')}"></script>
<script nonce="${nonce}" src="${media('dashboard.js')}"></script>
</body>
</html>`;
	}
}

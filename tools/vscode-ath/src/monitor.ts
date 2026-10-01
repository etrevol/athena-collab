// Keeps a snapshot of results/ current, says when something ends, and owns the status bar.
// A file watcher gives the prompt update; polling is the floor, because results/ may sit on
// a mount or behind a symlink the watcher does not follow.

import * as fs from 'fs';
import * as path from 'path';
import * as vscode from 'vscode';
import { Ath } from './ath';
import { ACTIVE, BAD, GroupInfo, JobInfo, RunInfo, Snapshot, allRuns, dtDrop, fmtDuration, jobProgress, outcome, readJobs, scan } from './model';

const FAST_MS = 2000;
const IDLE_MS = 15000;
const VERDICT_WAIT_MS = 120000;

export class Monitor implements vscode.Disposable {
	snapshot: Snapshot = { runs: [], sweeps: [], verify: [], jobs: [] };
	private emitter = new vscode.EventEmitter<Snapshot>();
	readonly onDidChange = this.emitter.event;
	private timer: NodeJS.Timeout | undefined;
	private debounce: NodeJS.Timeout | undefined;
	private signature = '';
	private seen = new Map<string, string>();         // id -> status, groups included
	private pending = new Map<string, number>();      // run dir -> deadline for its verdict
	private first = true;
	private bar = vscode.window.createStatusBarItem('ath.status', vscode.StatusBarAlignment.Left, 20);
	private disposables: vscode.Disposable[] = [];

	constructor(private ath: Ath) {
		this.bar.name = 'Athena++ runs';
		this.bar.command = 'ath.showActive';
		const watcher = vscode.workspace.createFileSystemWatcher(
			new vscode.RelativePattern(vscode.Uri.file(ath.results),
				'**/{status,progress,health,run,sweep,verify,results}.json'));
		const jobs = vscode.workspace.createFileSystemWatcher(
			new vscode.RelativePattern(vscode.Uri.file(path.join(ath.root, '.ath', 'jobs')), '*.json'));
		const poke = () => this.soon();
		this.disposables.push(watcher, watcher.onDidChange(poke), watcher.onDidCreate(poke),
			watcher.onDidDelete(poke), jobs, jobs.onDidChange(poke), jobs.onDidCreate(poke), this.bar, this.emitter);
		this.refresh();
	}

	dispose(): void {
		clearTimeout(this.timer);
		clearTimeout(this.debounce);
		this.disposables.forEach(d => d.dispose());
	}

	soon(): void {
		clearTimeout(this.debounce);
		this.debounce = setTimeout(() => this.refresh(), 300);
	}

	refresh(): void {
		clearTimeout(this.timer);
		try {
			this.snapshot = fs.existsSync(this.ath.results) ? scan(this.ath.results)
				: { runs: [], sweeps: [], verify: [], jobs: readJobs(this.ath.root) };
		} catch (e) {
			this.ath.output.appendLine(`scan failed: ${e}`);
		}
		const sig = this.sign();
		if (sig !== this.signature) {
			this.signature = sig;
			this.transitions();
			this.emitter.fire(this.snapshot);
		}
		this.updateBar();
		this.first = false;
		const busy = this.active().length > 0 || this.pending.size > 0 || this.rendering().length > 0
			|| [...this.snapshot.sweeps, ...this.snapshot.verify].some(g => ACTIVE.includes(g.status));
		this.timer = setTimeout(() => this.refresh(), busy ? FAST_MS : IDLE_MS);
	}

	active(): RunInfo[] {
		return allRuns(this.snapshot).filter(r => ACTIVE.includes(r.status))
			.sort((a, b) => (a.status === b.status ? 0 : a.status === 'running' ? -1 : 1));
	}

	rendering(): JobInfo[] {
		return this.snapshot.jobs.filter(j => j.status === 'running');
	}

	findRun(dir: string): RunInfo | undefined {
		return allRuns(this.snapshot).find(r => r.dir === dir);
	}

	findGroup(dir: string): GroupInfo | undefined {
		return [...this.snapshot.sweeps, ...this.snapshot.verify].find(g => g.dir === dir);
	}

	private sign(): string {
		const s = this.snapshot;
		const runs = allRuns(s).map(r => `${r.dir}|${r.status}|${r.progress.updated}|${r.health?.verdict}`);
		const groups = [...s.sweeps, ...s.verify].map(g => `${g.dir}|${g.status}|${g.verdict}`);
		const jobs = s.jobs.map(j => `${j.id}|${j.status}|${j.done}|${j.detail}`);
		return runs.join(';') + '#' + groups.join(';') + '#' + jobs.join(';');
	}

	private mode(): string {
		return vscode.workspace.getConfiguration('ath').get<string>('notifications', 'all');
	}

	private transitions(): void {
		const now = Date.now();
		for (const r of allRuns(this.snapshot)) {
			const before = this.seen.get(r.dir);
			this.seen.set(r.dir, r.status);
			if (this.first || !before || before === r.status) {
				continue;
			}
			if (ACTIVE.includes(before as any) && !ACTIVE.includes(r.status)) {
				this.pending.set(r.dir, now + VERDICT_WAIT_MS);
			}
		}
		for (const [dir, deadline] of [...this.pending]) {
			const r = this.findRun(dir);
			if (!r) {
				this.pending.delete(dir);
				continue;
			}
			const fresh = r.health && r.ended && healthAfter(r.dir, r.ended);
			if (fresh || now > deadline || r.status !== 'completed') {
				this.pending.delete(dir);
				this.notifyRun(r);
			}
		}
		for (const g of [...this.snapshot.sweeps, ...this.snapshot.verify]) {
			const before = this.seen.get(g.dir);
			this.seen.set(g.dir, g.status);
			if (!this.first && before && ACTIVE.includes(before as any) && !ACTIVE.includes(g.status)) {
				this.notifyGroup(g);
			}
		}
	}

	private notifyRun(r: RunInfo): void {
		if (r.parent) {
			return;                                  // its campaign says it once, at the end
		}
		const o = outcome(r);
		const bad = BAD.includes(r.status) || o === 'FAIL' || o === 'warn' || r.status === 'stopped';
		if (this.mode() === 'off' || (this.mode() === 'problems' && !bad)) {
			return;
		}
		const took = r.started && r.ended ? ` in ${fmtDuration((Date.parse(r.ended) - Date.parse(r.started)) / 1000)}` : '';
		const text = `${r.name}: ${r.status}${r.reason && r.status !== 'completed' ? ` (${r.reason})` : ''}`
			+ `${r.health ? `, verdict ${r.health.verdict}` : ''}${took}`;
		const show = o === 'FAIL' || BAD.includes(r.status) ? vscode.window.showErrorMessage
			: o === 'warn' ? vscode.window.showWarningMessage : vscode.window.showInformationMessage;
		show(text, 'Dashboard', 'Figures').then(pick => {
			if (pick === 'Dashboard') {
				vscode.commands.executeCommand('ath.openDashboard', r.dir);
			} else if (pick === 'Figures') {
				vscode.commands.executeCommand('ath.openFile', path.join(r.dir, 'figs', 'summary.png'));
			}
		});
	}

	private notifyGroup(g: GroupInfo): void {
		const counts = new Map<string, number>();
		g.runs.forEach(r => counts.set(outcome(r), (counts.get(outcome(r)) ?? 0) + 1));
		const bad = g.verdict === 'FAIL' || g.verdict === 'warn'
			|| g.runs.some(r => BAD.includes(r.status) || ['FAIL', 'warn'].includes(outcome(r)));
		if (this.mode() === 'off' || (this.mode() === 'problems' && !bad)) {
			return;
		}
		const what = g.kind === 'sweep' ? 'campaign' : 'verification';
		const text = `${what} ${g.name}: ${g.status}${g.verdict ? `, verdict ${g.verdict}` : ''} — `
			+ [...counts].map(([k, v]) => `${v} ${k}`).join(', ');
		const show = bad ? vscode.window.showWarningMessage : vscode.window.showInformationMessage;
		show(text, 'Dashboard', 'Report').then(pick => {
			if (pick === 'Dashboard') {
				vscode.commands.executeCommand('ath.openDashboard', g.dir);
			} else if (pick === 'Report') {
				vscode.commands.executeCommand('ath.openFile', path.join(g.dir, 'REPORT.md'));
			}
		});
	}

	private updateBar(): void {
		const act = this.active();
		const drawing = this.rendering();
		const running = act.filter(r => r.status === 'running');
		const queued = act.length - running.length;
		const trouble = running.filter(r => (dtDrop(r.progress) ?? 1) > 10);
		if (!act.length && !drawing.length) {
			this.bar.text = '$(pulse) ath';
			this.bar.tooltip = 'Nothing running. Click for recent runs.';
			this.bar.backgroundColor = undefined;
		} else {
			this.bar.text = [act.length ? `$(sync~spin) ${running.length} running` + (queued ? ` · ${queued} queued` : '') : '',
				drawing.length ? `$(paintcan) ${drawing.length} rendering` : ''].filter(Boolean).join('  ');
			const md = new vscode.MarkdownString();
			md.appendMarkdown([...act.map(r => {
				const pct = r.progress.fraction !== undefined ? `${(100 * r.progress.fraction).toFixed(1)}%` : '';
				const eta = r.progress.eta_s ? `ETA ${fmtDuration(r.progress.eta_s)}` : '';
				const drop = dtDrop(r.progress);
				return `**${r.name}** ${r.status} ${pct} ${eta}` + (drop && drop > 10 ? ` · dt down ${drop.toFixed(0)}x` : '');
			}), ...drawing.map(j => `$(paintcan) **${j.title}** ${jobProgress(j)}`)].join('  \n'));
			md.supportThemeIcons = true;
			this.bar.tooltip = md;
			this.bar.backgroundColor = trouble.length ? new vscode.ThemeColor('statusBarItem.warningBackground') : undefined;
		}
		this.bar.show();
	}
}

function healthAfter(dir: string, ended: string): boolean {
	try {
		return fs.statSync(path.join(dir, 'health.json')).mtimeMs >= Date.parse(ended) - 1000;
	} catch {
		return false;
	}
}

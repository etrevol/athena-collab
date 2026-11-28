// The Runs view: what is running, standalone runs, campaigns and verification sessions.

import * as path from 'path';
import * as vscode from 'vscode';
import { Monitor } from './monitor';
import {
	ACTIVE, Check, GroupInfo, JobInfo, RunInfo, changed, figures, fmtDuration, fmtNum, jobProgress, outcome, progressText,
} from './model';

export type Node =
	| { t: 'section'; key: 'rendering' | 'active' | 'runs' | 'older' | 'sweeps' | 'verify'; label: string }
	| { t: 'job'; job: JobInfo }
	| { t: 'run'; run: RunInfo; flat?: boolean }
	| { t: 'group'; group: GroupInfo }
	| { t: 'figs'; dir: string; files: string[] }
	| { t: 'file'; file: string; label?: string }
	| { t: 'checks'; owner: string; verdict: string; checks: Check[] }
	| { t: 'check'; owner: string; check: Check };

export function statusIcon(state: string): vscode.ThemeIcon {
	const c = (id: string) => new vscode.ThemeColor(id);
	switch (state) {
		case 'running': return new vscode.ThemeIcon('sync~spin', c('charts.blue'));
		case 'queued': return new vscode.ThemeIcon('clock', c('descriptionForeground'));
		case 'ok': case 'completed': case 'done': return new vscode.ThemeIcon('pass-filled', c('charts.green'));
		case 'warn': return new vscode.ThemeIcon('warning', c('charts.yellow'));
		case 'FAIL': case 'failed': return new vscode.ThemeIcon('error', c('charts.red'));
		case 'collapsed': return new vscode.ThemeIcon('arrow-circle-down', c('charts.red'));
		case 'lost': return new vscode.ThemeIcon('question', c('charts.orange'));
		case 'killed': return new vscode.ThemeIcon('circle-slash', c('charts.red'));
		case 'stopped': return new vscode.ThemeIcon('debug-stop', c('descriptionForeground'));
		case 'died': return new vscode.ThemeIcon('question', c('charts.orange'));
		case 'info': return new vscode.ThemeIcon('info', c('descriptionForeground'));
		case 'no data': return new vscode.ThemeIcon('circle-outline', c('descriptionForeground'));
		default: return new vscode.ThemeIcon('circle-large-outline');
	}
}

function runDescription(r: RunInfo, flat: boolean): string {
	const parts: string[] = [];
	if (flat && r.parent) {
		parts.push(path.basename(r.parent.dir));
	}
	if (!r.parent) {
		parts.push(r.variant ? `${r.problem}:${r.variant}` : r.problem);
	}
	const ch = changed(r).map(([k, v]) => `${k}=${fmtNum(v)}`).join(' ');
	if (ch) {
		parts.push(ch);
	}
	if (r.note) {
		parts.push(`“${r.note.split('\n')[0].slice(0, 40)}”`);
	}
	if (ACTIVE.includes(r.status)) {
		parts.push(progressText(r));
		if (r.status === 'running' && r.progress.eta_s) {
			parts.push(`ETA ${fmtDuration(r.progress.eta_s)}`);
		}
	} else {
		parts.push(outcome(r));
	}
	return parts.join(' · ');
}

export function runTooltip(r: RunInfo): vscode.MarkdownString {
	const md = new vscode.MarkdownString(undefined, true);
	md.appendMarkdown(`**${r.name}**  \n\`${r.id}\`\n\n`);
	md.appendMarkdown(`${r.variant ? `${r.problem}:${r.variant}` : r.problem} · **${r.status}**`
		+ (r.reason ? ` (${r.reason})` : '') + (r.health ? ` · verdict **${r.health.verdict}**` : '') + '\n\n');
	if (r.note) {
		md.appendMarkdown(`> ${r.note.replace(/\n/g, '  \n> ')}\n\n`);
	}
	const ch = changed(r);
	if (ch.length) {
		md.appendMarkdown('| changed | value |\n|---|---|\n'
			+ ch.map(([k, v]) => `| ${k} | ${fmtNum(v)} |`).join('\n') + '\n\n');
	}
	const p = r.progress;
	if (p.time !== undefined) {
		md.appendMarkdown(`${progressText(r)} · cycle ${p.cycle ?? '-'} · dt ${fmtNum(p.dt)}`
			+ (p.eta_s && r.status === 'running' ? ` · ETA ${fmtDuration(p.eta_s)}` : '') + '\n');
	}
	return md;
}

export class RunsTree implements vscode.TreeDataProvider<Node> {
	private emitter = new vscode.EventEmitter<Node | undefined>();
	readonly onDidChangeTreeData = this.emitter.event;

	constructor(private monitor: Monitor) {
		monitor.onDidChange(() => this.emitter.fire(undefined));
	}

	private get recent(): number {
		return vscode.workspace.getConfiguration('ath').get<number>('runs.recent', 40);
	}

	getChildren(node?: Node): Node[] {
		const s = this.monitor.snapshot;
		if (!node) {
			const out: Node[] = [];
			if (s.jobs.length) {
				out.push({ t: 'section', key: 'rendering', label: 'Rendering' });
			}
			if (this.monitor.active().length) {
				out.push({ t: 'section', key: 'active', label: 'Active' });
			}
			out.push({ t: 'section', key: 'runs', label: 'Single runs' });
			if (s.sweeps.length) {
				out.push({ t: 'section', key: 'sweeps', label: 'Campaigns' });
			}
			if (s.verify.length) {
				out.push({ t: 'section', key: 'verify', label: 'Verification' });
			}
			return s.runs.length || s.sweeps.length || s.verify.length || s.jobs.length ? out : [];
		}
		switch (node.t) {
			case 'section':
				switch (node.key) {
					case 'rendering': {
						// what is drawing, and the last three that ended
						const live = s.jobs.filter(j => j.status === 'running');
						const ended = s.jobs.filter(j => j.status !== 'running').slice(0, 3);
						return [...live, ...ended].map(job => ({ t: 'job', job }));
					}
					case 'active': return this.monitor.active().map(run => ({ t: 'run', run, flat: true }));
					case 'runs': {
						const head: Node[] = s.runs.slice(0, this.recent).map(run => ({ t: 'run', run }));
						if (s.runs.length > this.recent) {
							head.push({ t: 'section', key: 'older', label: `Older (${s.runs.length - this.recent})` });
						}
						return head;
					}
					case 'older': return s.runs.slice(this.recent).map(run => ({ t: 'run', run }));
					case 'sweeps': return s.sweeps.map(group => ({ t: 'group', group }));
					case 'verify': return s.verify.map(group => ({ t: 'group', group }));
				}
				return [];
			case 'group': {
				const g = node.group;
				const out: Node[] = [];
				if (g.rows?.length) {
					out.push({ t: 'checks', owner: g.dir, verdict: g.verdict ?? '', checks: g.rows });
				}
				out.push(...g.runs.map(run => ({ t: 'run' as const, run })));
				const report = path.join(g.dir, 'REPORT.md');
				out.push({ t: 'file', file: report, label: 'REPORT.md' });
				if (g.kind === 'sweep') {
					out.push({ t: 'file', file: path.join(g.dir, 'plan.toml'), label: 'plan.toml' });
				}
				return out;
			}
			case 'run': {
				const r = node.run;
				const out: Node[] = [];
				const figs = figures(r.dir);
				if (figs.length) {
					out.push({ t: 'figs', dir: r.dir, files: figs });
				}
				if (r.health) {
					out.push({ t: 'checks', owner: r.dir, verdict: r.health.verdict, checks: r.health.checks });
				}
				for (const f of ['README.md', 'log.txt', 'athinput']) {
					out.push({ t: 'file', file: path.join(r.dir, f), label: f });
				}
				return out;
			}
			case 'figs': return node.files.map(file => ({ t: 'file', file }));
			case 'job': return node.job.outputs.filter((f, i, a) => a.indexOf(f) === i).map(file => ({ t: 'file', file }));
			case 'checks': return node.checks.map(check => ({ t: 'check', owner: node.owner, check }));
			default: return [];
		}
	}

	getTreeItem(node: Node): vscode.TreeItem {
		const Collapsed = vscode.TreeItemCollapsibleState.Collapsed;
		const Expanded = vscode.TreeItemCollapsibleState.Expanded;
		const None = vscode.TreeItemCollapsibleState.None;
		switch (node.t) {
			case 'section': {
				const it = new vscode.TreeItem(node.label, node.key === 'older' ? Collapsed : Expanded);
				it.id = `section:${node.key}`;
				it.iconPath = new vscode.ThemeIcon({ rendering: 'paintcan', active: 'pulse', runs: 'history', older: 'archive',
					sweeps: 'layers', verify: 'beaker' }[node.key]);
				if (node.key === 'active') {
					it.description = `${this.monitor.active().length}`;
				}
				if (node.key === 'rendering') {
					const n = this.monitor.rendering().length;
					it.description = n ? `${n} drawing` : 'recent';
				}
				return it;
			}
			case 'job': {
				const j = node.job;
				const it = new vscode.TreeItem(j.title, j.outputs.length && j.status !== 'running' ? Collapsed : None);
				it.id = `job:${j.id}`;
				const run = j.run_dir ? this.monitor.findRun(j.run_dir) : undefined;
				it.description = [jobProgress(j), run?.name ?? j.run ?? ''].filter(Boolean).join(' · ');
				const pct = j.total ? ` (${Math.round(100 * j.done / j.total)}%)` : '';
				it.tooltip = new vscode.MarkdownString(`**${j.title}**${run ? ` of ${run.name}` : ''}  \n${j.status}${pct}: `
					+ `${jobProgress(j)}  \nstarted ${j.started.replace('T', ' ')}` + (j.ended ? `, ended ${j.ended.replace('T', ' ')}` : '')
					+ (j.status === 'running' ? '  \n\nStop ends it; what is finished stays.' : ''));
				it.iconPath = j.status === 'running' ? new vscode.ThemeIcon('loading~spin', new vscode.ThemeColor('charts.purple'))
					: statusIcon(j.status);
				it.contextValue = `job.${j.status}`;
				if (j.status !== 'running' && j.outputs.length) {
					it.command = { command: 'ath.openFile', title: 'Open', arguments: [j.outputs[j.outputs.length - 1]] };
				} else if (j.run_dir) {
					it.command = { command: 'ath.openDashboard', title: 'Open Dashboard', arguments: [j.run_dir] };
				}
				return it;
			}
			case 'run': {
				const r = node.run;
				const it = new vscode.TreeItem(r.name, Collapsed);
				it.id = `run:${node.flat ? 'active:' : ''}${r.dir}`;
				it.description = runDescription(r, !!node.flat);
				it.tooltip = runTooltip(r);
				it.iconPath = statusIcon(outcome(r));
				it.contextValue = `run.${r.status}`;
				it.resourceUri = vscode.Uri.file(r.dir);
				it.command = { command: 'ath.openDashboard', title: 'Open Dashboard', arguments: [node] };
				return it;
			}
			case 'group': {
				const g = node.group;
				const it = new vscode.TreeItem(g.name, Collapsed);
				it.id = `group:${g.dir}`;
				const counts = new Map<string, number>();
				for (const r of g.runs) {
					const o = outcome(r);
					counts.set(o, (counts.get(o) ?? 0) + 1);
				}
				const summary = [...counts].map(([k, v]) => `${v} ${k}`).join(', ');
				it.description = [g.created?.slice(0, 16).replace('T', ' '), g.verdict ?? g.status, summary]
					.filter(Boolean).join(' · ');
				it.tooltip = new vscode.MarkdownString(`**${g.name}**  \n\`${g.id}\`\n\n${g.note ?? ''}\n\n`
					+ `${g.runs.length} runs: ${summary || 'none yet'}`
					+ (g.varying.length ? `  \nvarying: ${g.varying.join(', ')}` : ''));
				it.iconPath = statusIcon(g.status === 'done' ? (g.verdict ?? worst(g.runs)) : g.status);
				it.contextValue = `${g.kind}.${g.status}`;
				it.resourceUri = vscode.Uri.file(g.dir);
				it.command = { command: 'ath.openDashboard', title: 'Open Dashboard', arguments: [node] };
				return it;
			}
			case 'figs': {
				const it = new vscode.TreeItem('Figures', Collapsed);
				it.id = `figs:${node.dir}`;
				it.description = `${node.files.length}`;
				it.iconPath = new vscode.ThemeIcon('graph');
				return it;
			}
			case 'file': {
				const it = new vscode.TreeItem(node.label ?? path.basename(node.file), None);
				it.resourceUri = vscode.Uri.file(node.file);
				it.command = { command: 'ath.openFile', title: 'Open', arguments: [node.file] };
				it.contextValue = 'file';
				return it;
			}
			case 'checks': {
				const it = new vscode.TreeItem('Health', Collapsed);
				it.id = `checks:${node.owner}`;
				it.description = node.verdict;
				it.iconPath = statusIcon(node.verdict);
				return it;
			}
			case 'check': {
				const c = node.check;
				const it = new vscode.TreeItem(c.name, None);
				it.id = `check:${node.owner}:${c.group ?? ''}:${c.name}`;
				it.description = c.detail;
				it.tooltip = `${c.status}: ${c.name}\n${c.detail}`;
				it.iconPath = statusIcon(c.status);
				return it;
			}
		}
	}

	getParent(): undefined {
		return undefined;
	}
}

function worst(runs: RunInfo[]): string {
	const order = ['FAIL', 'failed', 'collapsed', 'killed', 'lost', 'warn', 'stopped', 'no data', 'ok', 'completed'];
	const seen = runs.map(outcome);
	return order.find(o => seen.includes(o)) ?? 'done';
}

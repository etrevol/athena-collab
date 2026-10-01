// Every command the views, the dashboard and the palette call. A command takes whatever
// it was invoked with (a tree node, a run directory, a Uri) or asks.

import { execFile } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as vscode from 'vscode';
import { Ath } from './ath';
import { AthinputSupport } from './athinput';
import { Dashboards } from './dashboard';
import { JobInfo, RunInfo, allRuns, fmtDuration, fmtNum, jobProgress, outcome, parseJson } from './model';
import { Monitor } from './monitor';
import { Problems, ProblemsTree, StudiesTree } from './problemsTree';
import { statusIcon } from './runsTree';

interface Target {
	kind: 'run' | 'sweep' | 'verify';
	dir: string;
	name: string;
	id: string;
	run?: RunInfo;
}

const FIELDS = ['rho', 'press', 'vel1', 'vel2', 'vel3', 'cs', 'mach', 'speed', 'T', 'entropy', 'l', 'omega',
	'mom1', 'mom2', 'mom3', 'W', 'vmag', 'B', 'pmag', 'beta'];

export class Commands {
	constructor(private ctx: vscode.ExtensionContext, private ath: Ath, private monitor: Monitor,
		private dashboards: Dashboards, private problems: Problems, private athinput: AthinputSupport,
		private views: { problems: ProblemsTree; studies: StudiesTree }) {}

	register(): void {
		const c = (id: string, fn: (...a: any[]) => unknown) =>
			this.ctx.subscriptions.push(vscode.commands.registerCommand(id, async (...a: any[]) => {
				try {
					await fn.apply(this, a);
				} catch (e: any) {
					vscode.window.showErrorMessage(`ath: ${e.message ?? e}`);
				}
			}));
		c('ath.refresh', this.refresh);
		c('ath.runProblem', this.runProblem);
		c('ath.openDashboard', this.openDashboard);
		c('ath.check', this.check);
		c('ath.redraw', this.redraw);
		c('ath.draw', this.draw);
		c('ath.movie', this.movie);
		c('ath.stop', this.stop);
		c('ath.resume', this.resume);
		c('ath.rerun', this.rerun);
		c('ath.compare', this.compare);
		c('ath.reveal', this.reveal);
		c('ath.copyId', this.copyId);
		c('ath.followLog', this.followLog);
		c('ath.attach', this.attach);
		c('ath.showActive', this.showActive);
		c('ath.verifyQuick', this.verifyQuick);
		c('ath.verifyFull', this.verifyFull);
		c('ath.theory', this.theory);
		c('ath.theoryAudit', this.theoryAudit);
		c('ath.previewInput', this.previewInput);
		c('ath.launchPlan', this.launchPlan);
		c('ath.newStudy', this.newStudy);
		c('ath.newProblem', this.newProblem);
		c('ath.variantStatus', this.variantStatus);
		c('ath.doctor', this.doctor);
		c('ath.lint', this.lint);
		c('ath.openFile', this.openFile);
		c('ath.openExternal', this.openExternal);
		c('ath.stopJob', this.stopJob);
		c('ath.delete', this.delete);
		c('ath.note', this.note);
		c('ath.rerunExact', this.rerunExact);
		c('ath.editPresets', this.editPresets);
		c('ath.visDefaults', this.visDefaults);
	}

	// -- targets -----------------------------------------------------------------------------

	private target(arg: any): Target | undefined {
		let dir: string | undefined;
		if (typeof arg === 'string') {
			dir = arg;
		} else if (arg instanceof vscode.Uri) {
			dir = arg.fsPath;
		} else if (arg?.t === 'run') {
			dir = arg.run.dir;
		} else if (arg?.t === 'group') {
			dir = arg.group.dir;
		}
		if (!dir) {
			return undefined;
		}
		const run = this.monitor.findRun(dir);
		if (run) {
			return { kind: 'run', dir, name: run.name, id: run.id, run };
		}
		const g = this.monitor.findGroup(dir);
		if (g) {
			return { kind: g.kind, dir, name: g.name, id: g.id };
		}
		return undefined;
	}

	private async pickRun(arg: any, prompt: string, onlyRuns = true): Promise<Target | undefined> {
		const t = this.target(arg);
		if (t && (!onlyRuns || t.kind === 'run')) {
			return t;
		}
		const s = this.monitor.snapshot;
		const items: (vscode.QuickPickItem & { dir?: string })[] = [];
		const act = this.monitor.active();
		const push = (r: RunInfo) => items.push({ label: r.name, description: `${outcome(r)} · ${r.problem}`,
			detail: this.ath.rel(r.dir), dir: r.dir, iconPath: statusIcon(outcome(r)) });
		if (act.length) {
			items.push({ label: 'active', kind: vscode.QuickPickItemKind.Separator });
			act.forEach(push);
		}
		items.push({ label: 'runs', kind: vscode.QuickPickItemKind.Separator });
		s.runs.filter(r => !act.includes(r)).slice(0, 60).forEach(push);
		if (!onlyRuns) {
			for (const g of [...s.sweeps, ...s.verify].slice(0, 30)) {
				items.push({ label: g.name, description: `${g.kind} · ${g.status}`, detail: this.ath.rel(g.dir),
					dir: g.dir, iconPath: statusIcon(g.status) });
			}
		}
		const pick = await vscode.window.showQuickPick(items, { placeHolder: prompt, matchOnDetail: true });
		return pick?.dir ? this.target(pick.dir) : undefined;
	}

	// -- running -----------------------------------------------------------------------------

	private refresh(): void {
		this.monitor.refresh();
		this.problems.invalidate();
		this.views.studies.refresh();
		this.athinput.invalidate();
	}

	private async pickProblem(prompt: string): Promise<{ problem: string; variant?: string } | undefined> {
		type Item = vscode.QuickPickItem & { problem: string; variant?: string };
		// open at once: the variants come from `ath`, which takes a moment the first time
		const qp = vscode.window.createQuickPick<Item>();
		qp.placeholder = prompt;
		qp.busy = true;
		qp.items = this.problems.names().map(name => ({ label: name, problem: name, iconPath: new vscode.ThemeIcon('symbol-class') }));
		const chosen = new Promise<Item | undefined>(res => {
			qp.onDidAccept(() => res(qp.selectedItems[0]));
			qp.onDidHide(() => res(undefined));
		});
		qp.show();
		const items: Item[] = [];
		for (const name of this.problems.names()) {
			const info = await this.problems.get(name).catch(() => undefined);
			items.push({ label: name, description: info?.title, problem: name, iconPath: new vscode.ThemeIcon('symbol-class') });
			for (const v of info?.variants ?? []) {
				items.push({ label: `${name}:${v.variant}`, description: `${v.file}.cpp`, problem: name, variant: v.variant,
					iconPath: new vscode.ThemeIcon('git-branch') });
			}
		}
		qp.items = items;
		qp.busy = false;
		const pick = await chosen;
		qp.dispose();
		return pick;
	}

	// The parameter form: every parameter with its value, a click changes one, typing
	// `key=value ...` sets several; raw input keys (block/key=value) pass through to ath.
	private async form(problem: string, variant: string | undefined, base: Record<string, unknown>,
		title: string, changes: Map<string, string>, focus?: string, look: Look = {}): Promise<FormResult | 'dry' | undefined> {
		const info = await this.problems.get(problem);
		let tag = '';
		const presets = await this.presets(problem).catch(() => undefined);
		const defaultPreset = presets?.presets.find(p => p.default)?.name ?? 'standard';
		const defaultStyle = presets?.styles.find(st => st.default)?.name ?? 'screen';
		const params = Object.values(info.params);
		const edit = async (name: string) => {
			const p = info.params[name];
			const now = changes.get(name) ?? String(base[name] ?? p?.default ?? '');
			const v = await vscode.window.showInputBox({ title: `${name}${p?.unit ? ` [${p.unit}]` : ''}`, value: now,
				prompt: p ? `${p.doc} (${p.kind}; default ${fmtNum(p.default)})` : 'raw input key',
				validateInput: s => typeof p?.default === 'number' && s.trim() && isNaN(Number(s)) ? 'a number' : undefined });
			if (v === undefined) {
				return;
			}
			if (p && v.trim() === String(p.default) && base[name] === p.default) {
				changes.delete(name);
			} else {
				changes.set(name, v.trim());
			}
		};
		if (focus) {
			await edit(focus);
		}
		for (;;) {
			const qp = vscode.window.createQuickPick<vscode.QuickPickItem & { act?: string; name?: string }>();
			qp.title = title;
			qp.placeholder = 'pick a parameter to change, or type key=value … and Enter';
			qp.matchOnDescription = true;
			const summary = [...changes].map(([k, v]) => `${k}=${v}`).join(' ') || 'defaults';
			const head = [
				{ label: '$(play) Start', description: summary + (tag ? ` · tag ${tag}` : ''), act: 'start', alwaysShow: true },
				{ label: '$(checklist) Checks and estimate', description: 'dry run: nothing starts', act: 'dry', alwaysShow: true },
				{ label: '$(tag) Tag', description: tag || 'a few words for the run name', act: 'tag', alwaysShow: true },
				{ label: '$(graph) Figures', description: `${look.figures ?? `${defaultPreset} (your default)`} · drawn when it ends`,
					act: 'figures', alwaysShow: true },
				{ label: '$(symbol-color) Style', description: look.style ?? `${defaultStyle} (your default)`, act: 'style', alwaysShow: true },
			];
			const body: (vscode.QuickPickItem & { name?: string })[] = [];
			for (const kind of ['physical', 'numerical', 'run', 'build']) {
				const ps = params.filter(p => p.kind === kind);
				if (!ps.length) {
					continue;
				}
				body.push({ label: kind, kind: vscode.QuickPickItemKind.Separator });
				for (const p of ps) {
					const ch = changes.get(p.name);
					const v = ch ?? fmtNum(base[p.name] ?? p.default);
					body.push({ label: `${ch !== undefined ? '$(circle-filled) ' : ''}${p.name}`, name: p.name,
						description: `${v}${p.unit ? ' ' + p.unit : ''}${ch !== undefined ? `  (was ${fmtNum(base[p.name] ?? p.default)})` : ''}`,
						detail: p.doc });
				}
			}
			qp.items = [...head, ...body];
			// while a name is typed, Start must not stay first: Enter would launch instead of opening it
			const typed = (s: string) => {
				if (/\S+=\S+/.test(s)) {
					qp.items = [{ label: `$(edit) set ${s.trim()}`, act: 'set', alwaysShow: true }, ...head, ...body];
				} else if (s.trim()) {
					qp.items = [...head.map(h => ({ ...h, alwaysShow: false })), ...body];
				} else {
					qp.items = [...head, ...body];
				}
			};
			qp.onDidChangeValue(typed);
			const choice = await new Promise<(vscode.QuickPickItem & { act?: string; name?: string }) | undefined>(res => {
				qp.onDidAccept(() => res(qp.selectedItems[0] ?? (qp.value.includes('=') ? { label: '', act: 'set' } : undefined)));
				qp.onDidHide(() => res(undefined));
				qp.show();
			});
			const value = qp.value;
			qp.dispose();
			if (!choice) {
				return undefined;
			}
			if (choice.act === 'start') {
				return { changes, tag, ...look };
			}
			if (choice.act === 'figures') {
				look.figures = (await this.pickFigures(problem, look.figures)) ?? look.figures;
				continue;
			}
			if (choice.act === 'style') {
				look.style = (await this.pickStyle(problem, look.style)) ?? look.style;
				continue;
			}
			if (choice.act === 'dry') {
				await this.dryRun(problem, variant, changes);
				continue;
			}
			if (choice.act === 'tag') {
				tag = (await vscode.window.showInputBox({ title: 'tag', value: tag,
					validateInput: s => /^[\w.-]*$/.test(s) ? undefined : 'letters, digits, . _ -' })) ?? tag;
				continue;
			}
			if (choice.act === 'set') {
				for (const kv of value.trim().split(/\s+/)) {
					const [k, ...v] = kv.split('=');
					if (k && v.length) {
						changes.set(k, v.join('='));
					}
				}
				continue;
			}
			if (choice.name) {
				await edit(choice.name);
			}
		}
	}

	private args(problem: string, variant: string | undefined, changes: Map<string, string>): string[] {
		return [problem, ...(variant ? ['--variant', variant] : []), ...[...changes].map(([k, v]) => `${k}=${v}`)];
	}

	private async dryRun(problem: string, variant: string | undefined, changes: Map<string, string>): Promise<void> {
		const d = await this.ath.json(['run', ...this.args(problem, variant, changes), '--dry-run']);
		const bad = (d.checks as string[][]).filter(c => c[0] !== 'ok');
		const e = d.estimate ?? {};
		const mb = e.bytes ? `${(e.bytes / 1e6).toFixed(0)} MB` : '?';
		const est = `~${fmtDuration(e.seconds)} alone, ${mb} of output, ${fmtNum(e.cycles ?? 0)} cycles`;
		this.ath.output.appendLine(`dry run ${problem}: ${est}`);
		(d.checks as string[][]).forEach(c => this.ath.output.appendLine(`  ${c[0].padEnd(4)}  ${c[1]}: ${c[2]}`));
		const items: vscode.QuickPickItem[] = [
			{ label: `$(clock) ${est}` },
			...(d.checks as string[][]).map(c => ({ label: `${c[0] === 'ok' ? '$(pass)' : c[0] === 'warn' ? '$(warning)' : '$(error)'} ${c[1]}`,
				description: c[2] })),
		];
		await vscode.window.showQuickPick(items, { title: bad.length ? `${bad.length} check(s) not ok` : 'every check ok',
			placeHolder: 'Esc to go back to the form' });
	}

	private async start(args: string[], label: string, force = false): Promise<void> {
		const r = await vscode.window.withProgress({ location: vscode.ProgressLocation.Notification,
			title: `ath: checking and building ${label}…`, cancellable: true },
		(_p, token) => this.ath.run(['--json', 'run', ...args, ...(force ? ['--force'] : [])], token));
		let d: any;
		try {
			d = parseJson(r.stdout);
		} catch {
			throw new Error((r.stderr || r.stdout).trim().split('\n').pop() || 'ath run failed');
		}
		if (d.error || !d.dir) {
			const fails = (d.checks ?? []).filter((c: string[]) => c[0] === 'FAIL').map((c: string[]) => `${c[1]}: ${c[2]}`);
			const msg = d.error ?? (fails.join('; ') || 'ath run did not start');
			const pick = await vscode.window.showErrorMessage(msg, ...(fails.length && !force ? ['Run anyway'] : []));
			if (pick === 'Run anyway') {
				return this.start(args, label, true);
			}
			return;
		}
		this.monitor.refresh();
		if (vscode.workspace.getConfiguration('ath').get<boolean>('dashboard.openAfterRun', true)) {
			this.dashboards.open(d.dir);
		}
		const e = d.estimate ?? {};
		vscode.window.showInformationMessage(`started ${path.basename(d.dir)}${e.seconds ? ` · ~${fmtDuration(e.seconds)}` : ''}`);
	}

	private async runProblem(arg?: any): Promise<void> {
		let problem: string | undefined;
		let variant: string | undefined;
		let focus: string | undefined;
		if (arg?.t === 'problem') {
			problem = arg.name;
		} else if (arg?.problem) {
			problem = arg.problem;
			variant = arg.variant;
			focus = arg.focus;
		}
		if (!problem) {
			const p = await this.pickProblem('which problem');
			if (!p) {
				return;
			}
			({ problem, variant } = p);
		}
		const info = await this.problems.get(problem);
		const base = Object.fromEntries(Object.values(info.params).map(p => [p.name, p.default]));
		const label = variant ? `${problem}:${variant}` : problem;
		const res = await this.form(problem, variant, base, `Run ${label}`, new Map(), focus);
		if (!res || res === 'dry') {
			return;
		}
		await this.start([...this.args(problem, variant, res.changes), ...(res.tag ? ['--tag', res.tag] : []),
			...lookArgs(res)], label);
	}

	private async rerun(arg?: any): Promise<void> {
		const t = await this.pickRun(arg, 'run again: which run');
		if (!t?.run) {
			return;
		}
		const r = t.run;
		const res = await this.form(r.problem, r.variant ?? undefined, r.params, `Run ${r.name} again with changes`, new Map(),
			undefined, { figures: r.figureSet?.preset, style: r.figureSet?.style ?? undefined });
		if (!res || res === 'dry') {
			return;
		}
		const d = await vscode.window.withProgress({ location: vscode.ProgressLocation.Notification, title: `ath: starting a rerun of ${r.name}…` },
			() => this.ath.json(['rerun', r.dir, ...[...res.changes].map(([k, v]) => `${k}=${v}`), ...(res.tag ? ['--tag', res.tag] : []),
				...lookArgs(res)]));
		this.monitor.refresh();
		if (d.dir) {
			this.dashboards.open(d.dir);
		}
	}

	private async launchPlan(uri?: vscode.Uri): Promise<void> {
		const file = uri?.fsPath ?? vscode.window.activeTextEditor?.document.uri.fsPath;
		if (!file || path.basename(file) !== 'plan.toml') {
			throw new Error('open a plan.toml first');
		}
		await vscode.window.activeTextEditor?.document.save();
		const dry = await this.ath.text(['sweep', file, '--dry-run'], 'ath: assessing the plan…');
		const tail = dry.stdout.trim().split('\n').pop() ?? '';
		const go = await vscode.window.showInformationMessage(`${tail}`, { modal: true,
			detail: dry.code ? 'Some runs fail their checks: see the ath output.' : 'Every run passes its checks.' },
		'Launch', 'Show table');
		if (go === 'Show table') {
			this.ath.output.show(true);
			return;
		}
		if (go !== 'Launch') {
			return;
		}
		const d = await this.ath.json(['sweep', file]);
		this.monitor.refresh();
		if (d.dir) {
			this.dashboards.open(d.dir);
		}
	}

	// -- judging and drawing -----------------------------------------------------------------

	private async openDashboard(arg?: any): Promise<void> {
		const t = await this.pickRun(arg, 'open the dashboard of', false);
		if (t) {
			this.dashboards.open(t.dir);
		}
	}

	private async check(arg?: any): Promise<void> {
		const t = await this.pickRun(arg, 'check which run', false);
		if (!t) {
			return;
		}
		const r = await this.ath.text(['check', t.dir], `ath: checking ${t.name}…`);
		this.monitor.refresh();
		const first = r.stdout.trim().split('\n')[0] ?? '';
		const show = r.code ? vscode.window.showWarningMessage : vscode.window.showInformationMessage;
		const pick = await show(first || `checked ${t.name}`, 'Dashboard', 'Details');
		if (pick === 'Dashboard') {
			this.dashboards.open(t.dir);
		} else if (pick === 'Details') {
			this.ath.output.show(true);
		}
	}

	private async redraw(arg?: any): Promise<void> {
		const t = await this.pickRun(arg, 'redraw the figures of', false);
		if (!t) {
			return;
		}
		const d = await vscode.window.withProgress({ location: vscode.ProgressLocation.Notification,
			title: `ath: drawing ${t.name}…`, cancellable: true },
		(_p, token) => this.ath.json(['vis', t.dir], token));
		vscode.window.setStatusBarMessage(`$(graph) ${(d.figures ?? []).length} figures for ${t.name}`, 5000);
		this.monitor.soon();
	}

	// A run of ath, or any folder of Athena++ output picked in the Explorer.
	private async drawTarget(arg: any, prompt: string): Promise<{ dir: string; name: string } | undefined> {
		if (arg instanceof vscode.Uri && fs.statSync(arg.fsPath).isDirectory() && !this.target(arg)) {
			return { dir: arg.fsPath, name: path.basename(arg.fsPath) };
		}
		const t = await this.pickRun(arg, prompt);
		return t ? { dir: t.dir, name: t.name } : undefined;
	}

	private async draw(arg?: any): Promise<void> {
		const t = await this.drawTarget(arg, 'draw a figure of');
		if (!t) {
			return;
		}
		const kinds = [
			{ label: 'map', description: '2D colour map; a 3D run is cut through a plane' },
			{ label: 'cube', description: '3D volume in a box; a 2D axisymmetric run is revolved' },
			{ label: 'deviation', description: 'departure from the azimuthal mean: modes made visible' },
			{ label: 'profile', description: '1D cut or average along a coordinate' },
			{ label: 'spacetime', description: 'azimuthal mean against time' },
			{ label: 'history', description: '.hst columns against time' },
			{ label: 'diagnostics', description: "the generator's mass budget, floors, margins and timestep limits" },
			{ label: 'modes', description: 'azimuthal mode amplitudes with fitted growth' },
			{ label: 'forces', description: 'radial force balance from the uov output' },
			{ label: 'summary', description: 'one page' },
		];
		const kind = await vscode.window.showQuickPick(kinds, { title: `Draw ${t.name}`, placeHolder: 'what' });
		if (!kind) {
			return;
		}
		const args = ['vis', t.dir, kind.label];
		if (['map', 'cube', 'deviation', 'profile', 'spacetime', 'history'].includes(kind.label)) {
			const f = await this.pickFields(t.dir, kind.label);
			if (f === undefined) {
				return;
			}
			if (f.length) {
				args.push('-f', f.join(','));
			}
		}
		if (kind.label === 'cube' && !(await this.cubeOptions(args, false))) {
			return;
		}
		if (['map', 'cube', 'deviation', 'profile'].includes(kind.label)) {
			const frames = await vscode.window.showQuickPick([
				{ label: '-1', description: 'the last snapshot' },
				{ label: '0,mid,-1', description: 'first, middle, last' },
				{ label: 'every:5', description: 'every fifth' },
				{ label: 'custom…', description: 'index list, t=<model time> or o=<run units>' },
			], { title: 'which snapshots' });
			if (!frames) {
				return;
			}
			let fr = frames.label;
			if (fr === 'custom…') {
				fr = (await vscode.window.showInputBox({ title: 'frames', placeHolder: '0,10,-1  or  o=5,o=10' })) ?? '';
			}
			if (fr && fr !== '-1') {
				args.push('--frames', fr);
			}
		}
		if (!(await this.visForm(args, kind.label, t.dir, false))) {
			return;
		}
		const d = await vscode.window.withProgress({ location: vscode.ProgressLocation.Notification,
			title: `ath: drawing ${kind.label} of ${t.name}…`, cancellable: true },
		(_p, token) => this.ath.json(args, token));
		const figs: string[] = d.figures ?? [];
		for (const f of figs.slice(0, 4)) {
			await this.openFile(f, figs.length > 1);
		}
		this.monitor.soon();
	}

	// Mode and camera of a cube; false when the user backs out.
	private async cubeOptions(args: string[], movie: boolean): Promise<boolean> {
		const mode = await vscode.window.showQuickPick([
			{ label: 'auto', description: 'the bulk see-through, what stands out from it glows' },
			{ label: 'surface', description: 'the level as a lit surface' },
			{ label: 'threshold', description: 'what lies above the level, softly' },
			{ label: 'mip', description: 'the brightest value along each ray' },
		], { title: 'how to draw the volume' });
		if (!mode) {
			return false;
		}
		args.push('--mode', mode.label);
		const cam = await vscode.window.showQuickPick([
			{ label: '35,25', description: 'the default three-quarter view' },
			{ label: '0,0', description: 'side on' },
			{ label: '0,89', description: 'from above' },
			{ label: 'custom…', description: 'azimuth,elevation in degrees' },
			...(movie ? [{ label: 'turntable', description: 'one snapshot, the camera goes round it' }] : []),
		], { title: 'camera' });
		if (!cam) {
			return false;
		}
		if (cam.label === 'turntable') {
			args.push('--frames', '-1', '--spin', '6');
		} else if (cam.label === 'custom…') {
			const v = await vscode.window.showInputBox({ title: 'azimuth,elevation', value: '35,25',
				validateInput: x => /^-?\d+(\.\d+)?,-?\d+(\.\d+)?$/.test(x) ? undefined : 'two numbers, e.g. 35,25' });
			if (!v) {
				return false;
			}
			args.push('--view', v);
		} else if (cam.label !== '35,25') {
			args.push('--view', cam.label);
		}
		return true;
	}

	private async pickFields(dir: string, kind: string): Promise<string[] | undefined> {
		let names = FIELDS;
		if (kind === 'history') {
			const where = [path.join(dir, 'data'), dir].find(d => fs.existsSync(d) && fs.readdirSync(d).some(x => x.endsWith('.hst')));
			const f = where ? fs.readdirSync(where).find(x => x.endsWith('.hst')) : undefined;
			const head = f && where ? fs.readFileSync(path.join(where, f), 'utf8').split('\n').slice(0, 3).join(' ') : '';
			names = [...head.matchAll(/\[\d+\]=(\S+)/g)].map(m => m[1]).filter(n => n !== 'time');
		}
		const many = kind !== 'cube';
		if (!many) {
			const one = await vscode.window.showQuickPick(names, { title: 'cube: which field (one)' });
			return one ? [one] : undefined;
		}
		const picked = await vscode.window.showQuickPick(names.map(n => ({ label: n, picked: false })),
			{ title: `${kind}: which fields (none = the default set)`, canPickMany: true });
		return picked?.map(p => p.label);
	}

	private async movie(arg?: any): Promise<void> {
		const t = await this.drawTarget(arg, 'animate which run');
		if (!t) {
			return;
		}
		const kind = await vscode.window.showQuickPick([
			{ label: 'map', description: 'colour map through time' },
			{ label: 'cube', description: '3D volume through time, or one snapshot turned round' },
			{ label: 'deviation', description: 'departure from the azimuthal mean' },
			{ label: 'profile', description: 'a 1D profile through time' },
			{ label: 'forces', description: 'force balance through time (uov)' },
		], { title: `Movie of ${t.name}` });
		if (!kind) {
			return;
		}
		const args = ['vis', t.dir, kind.label, '--movie'];
		if (kind.label !== 'forces') {
			const f = await this.pickFields(t.dir, kind.label);
			if (f === undefined) {
				return;
			}
			if (f.length) {
				args.push('-f', f.join(','));
			}
		}
		if (kind.label === 'cube' && !(await this.cubeOptions(args, true))) {
			return;
		}
		if (!args.includes('--spin')) {
			const every = await vscode.window.showInputBox({ title: 'every Nth snapshot', value: '1',
				validateInput: s => /^\d+$/.test(s) && +s > 0 ? undefined : 'a positive integer' });
			if (!every) {
				return;
			}
			if (every !== '1') {
				args.push('--every', every);
			}
		}
		if (!(await this.visForm(args, kind.label, t.dir, true))) {
			return;
		}
		vscode.window.setStatusBarMessage(`$(paintcan) rendering a movie of ${t.name}: progress and Stop under Runs → Rendering`, 8000);
		setTimeout(() => this.monitor.refresh(), 1500);
		const d = await vscode.window.withProgress({ location: vscode.ProgressLocation.Window,
			title: `ath: movie of ${t.name}` }, () => this.ath.json(args));
		const file = d.figures?.[0];
		if (!file) {
			return;
		}
		const pick = await vscode.window.showInformationMessage(`movie: ${this.ath.rel(file)}`, 'Play', 'Open in VS Code');
		if (pick === 'Play') {
			await this.openExternal(file);
		} else if (pick === 'Open in VS Code') {
			await vscode.commands.executeCommand('vscode.open', vscode.Uri.file(file));
		}
		this.monitor.soon();
	}

	private async compare(arg?: any): Promise<void> {
		const t = await this.pickRun(arg, 'compare which run');
		if (!t?.run) {
			return;
		}
		const others = allRuns(this.monitor.snapshot).filter(r => r.dir !== t.dir)
			.sort((a, b) => Number(b.problem === t.run!.problem) - Number(a.problem === t.run!.problem));
		const picks = await vscode.window.showQuickPick(others.map(r => ({ label: r.name, description: `${outcome(r)} · ${r.problem}`,
			detail: this.ath.rel(r.dir), dir: r.dir, iconPath: statusIcon(outcome(r)) })),
		{ title: `Compare ${t.name} with`, canPickMany: true, matchOnDetail: true });
		if (!picks?.length) {
			return;
		}
		const d = await vscode.window.withProgress({ location: vscode.ProgressLocation.Notification, title: 'ath: comparing…' },
			() => this.ath.json(['compare', t.dir, ...picks.map(p => p.dir)]));
		const lines = [`# ${t.name} against ${picks.map(p => p.label).join(', ')}`, '', '## input differences', '',
			'| key | ' + t.name + ' | other | run |', '|---|---|---|---|',
			...(d.input_diff ?? []).map((r: unknown[]) => `| ${r.map(x => x ?? '—').join(' | ')} |`), ''];
		for (const [k, v] of Object.entries(d)) {
			if (k.startsWith('hst_vs_')) {
				const h = v as any;
				lines.push(`history against ${k.slice(7)}: ${h.rows} common rows, largest relative difference ${fmtNum(h.max_rel)} in ${h.column}`);
			}
		}
		const doc = await vscode.workspace.openTextDocument({ content: lines.join('\n'), language: 'markdown' });
		await vscode.window.showTextDocument(doc, { preview: true });
		if (d.figure) {
			await this.openFile(d.figure, true);
		}
	}

	// -- styles, presets, the text on a figure ---------------------------------------------------

	private presetCache = new Map<string, { at: number; data: PresetList }>();

	private async presets(problem?: string): Promise<PresetList> {
		const key = problem ?? '';
		const hit = this.presetCache.get(key);
		if (hit && Date.now() - hit.at < 5000) {
			return hit.data;
		}
		const data = await this.ath.json<PresetList>(['presets', ...(problem ? ['-p', problem] : [])]);
		this.presetCache.set(key, { at: Date.now(), data });
		return data;
	}

	private async pickFigures(problem: string, now?: string): Promise<string | undefined> {
		const d = await this.presets(problem);
		type It = vscode.QuickPickItem & { value?: string };
		const ordered = [...d.presets].sort((a, b) => Number(b.default) - Number(a.default));
		const items: It[] = ordered.map(p => ({
			label: `${p.name === now ? '$(check) ' : ''}${p.name}${p.default ? '  (default)' : ''}`, value: p.name,
			description: p.figures.map(f => typeof f === 'string' ? f : (f.name ?? f.kind) + (f.movie ? ' movie' : '')).join(', ') || 'nothing',
			detail: p.style ? `style ${p.style}` : undefined,
		}));
		items.push({ label: '', kind: vscode.QuickPickItemKind.Separator },
			{ label: '$(list-selection) Choose kinds…', description: 'a set of your own for this run', value: '*' },
			{ label: '$(gear) Edit presets…', description: 'vis.toml: presets, styles, the defaults', value: '!' });
		const pick = await vscode.window.showQuickPick(items, { title: 'Figures drawn when the run ends',
			placeHolder: 'a preset; your default is marked' });
		if (!pick?.value) {
			return undefined;
		}
		if (pick.value === '!') {
			await this.editPresets();
			return undefined;
		}
		if (pick.value === '*') {
			const kinds = await vscode.window.showQuickPick(d.kinds.map(k => ({ label: k })),
				{ title: 'Figure kinds', canPickMany: true });
			return kinds?.length ? kinds.map(k => k.label).join(',') : undefined;
		}
		return pick.value;
	}

	private async pickStyle(problem?: string, now?: string): Promise<string | undefined> {
		const d = await this.presets(problem);
		const pick = await vscode.window.showQuickPick(d.styles.map(st => ({
			label: `${st.name === now ? '$(check) ' : ''}${st.name}${st.default ? '  (default)' : ''}`, value: st.name,
			description: `${st.font} ${st.font_size}pt · ${st.format} · title ${st.title || 'none'} · parameters ${st.info} (${st.info_pos})`,
		})), { title: 'Style', placeHolder: 'type, title, parameter block, format' });
		return pick?.value;
	}

	// Style, title, parameter block, labels and the rest; false when the user backs out.
	private async visForm(args: string[], kind: string, dir: string, movie: boolean): Promise<boolean> {
		const run = this.monitor.findRun(dir);
		const st: Record<string, string> = {};
		const labels: string[] = [];
		let extra = '';
		let free = false;
		const infoChoices = ['short', 'physics', 'full', 'none'];
		for (;;) {
			type It = vscode.QuickPickItem & { act: string };
			const items: It[] = [
				{ label: movie ? '$(play) Render' : '$(paintcan) Draw', description: args.slice(2).join(' '), act: 'go', alwaysShow: true },
				{ label: '$(symbol-color) Style', description: st.style ?? 'your default', act: 'style' },
				{ label: '$(whole-word) Title', description: st.title ?? "the style's: {run} {time}, {field} …", act: 'title' },
				{ label: '$(list-unordered) Parameter block', description: `${st.info ?? "the style's"} · ${st.infoPos ?? 'where the style puts it'}`, act: 'info' },
				{ label: '$(tag) Labels', description: labels.join('; ') || 'rename a field, column or coordinate', act: 'labels' },
				{ label: '$(arrow-both) Axis labels', description: [st.xlabel && `x: ${st.xlabel}`, st.ylabel && `y: ${st.ylabel}`,
					st.clabel && `colour: ${st.clabel}`].filter(Boolean).join(' · ') || 'generated', act: 'axes' },
				...(movie ? [{ label: '$(lock) Axes', description: free ? 'free: each frame scales itself' : 'fixed over the movie', act: 'free' }] : []),
				{ label: '$(settings) More options', description: extra || (kind === 'cube' ? '--r 0,30 --opacity 0.5 --bg light'
					: '--cmap viridis --scale log --r 0.4,5 --unwrap --vectors --cut x2=pi/2'), act: 'extra' },
				{ label: '$(save) Save as a style…', description: st.saveStyle ?? 'keep these text settings under a name', act: 'saveStyle' },
				...(!movie ? [{ label: '$(add) Add to a preset…', description: st.preset ?? 'draw this figure for every run of that preset', act: 'preset' }] : []),
			];
			const pick = await vscode.window.showQuickPick(items, { title: `${movie ? 'Movie' : 'Figure'}: text and style`,
				placeHolder: 'Enter on the first item draws; the others change how it reads' });
			if (!pick) {
				return false;
			}
			const ask = async (key: string, title: string, prompt: string, placeHolder = '') => {
				const v = await vscode.window.showInputBox({ title, prompt, value: st[key] ?? '', placeHolder });
				if (v !== undefined) {
					st[key] = v;
				}
			};
			switch (pick.act) {
				case 'go': {
					const add = (flag: string, key: string) => st[key] !== undefined && args.push(flag, st[key]);
					add('--style', 'style');
					add('--title', 'title');
					add('--info', 'info');
					add('--info-pos', 'infoPos');
					add('--xlabel', 'xlabel');
					add('--ylabel', 'ylabel');
					add('--clabel', 'clabel');
					add('--save-style', 'saveStyle');
					add('--add-to-preset', 'preset');
					labels.forEach(l => args.push('--label', l));
					if (free) {
						args.push('--free-axes');
					}
					args.push(...(extra.match(/(?:[^\s']+|'[^']*')+/g) ?? []).map(x => x.replace(/^'|'$/g, '')));
					return true;
				}
				case 'style':
					st.style = (await this.pickStyle(run?.problem, st.style)) ?? st.style;
					break;
				case 'title':
					await ask('title', 'Title', 'placeholders: {run} {time} {t} {field} {name} {cycle} {problem} and any parameter, '
						+ 'e.g. {alpha}; mathtext in $…$; empty for none', '$\\alpha$ = {alpha},  {time}');
					break;
				case 'info': {
					const what = await vscode.window.showQuickPick([...infoChoices.map(c => ({ label: c })), { label: 'custom…' }],
						{ title: 'Parameter block: which parameters', placeHolder: 'short: the physical ones you changed' });
					if (!what) {
						break;
					}
					st.info = what.label === 'custom…'
						? (await vscode.window.showInputBox({ title: 'parameters, comma-separated', placeHolder: 'alpha,C_prime,nx1' })) ?? st.info
						: what.label;
					if (st.info === 'none') {
						break;
					}
					const where = await vscode.window.showQuickPick(['right', 'below', 'title', 'upper right', 'upper left',
						'lower right', 'lower left'], { title: 'Parameter block: where' });
					if (where) {
						st.infoPos = where;
					}
					break;
				}
				case 'labels': {
					const v = await vscode.window.showInputBox({ title: 'Labels', value: labels.join('; '),
						prompt: 'key=text; key=text. A bare $symbol$ renames and keeps the unit; any other text is the whole label',
						placeHolder: 'rho=$\\Sigma$; vel1=radial velocity; time=$t$ / orbits' });
					if (v !== undefined) {
						labels.splice(0, labels.length, ...v.split(';').map(x => x.trim()).filter(x => x.includes('=')));
					}
					break;
				}
				case 'axes':
					await ask('xlabel', 'x-axis label', 'empty keeps the generated one');
					await ask('ylabel', 'y-axis label', 'empty keeps the generated one');
					if (['map', 'cube', 'deviation', 'spacetime'].includes(kind)) {
						await ask('clabel', 'colour-bar label', 'empty keeps the generated one');
					}
					for (const k of ['xlabel', 'ylabel', 'clabel']) {
						if (st[k] === '') {
							delete st[k];
						}
					}
					break;
				case 'free':
					free = !free;
					break;
				case 'extra':
					extra = (await vscode.window.showInputBox({ title: 'More options', value: extra,
						prompt: 'ath vis --help lists them all' })) ?? extra;
					break;
				case 'saveStyle':
					await ask('saveStyle', 'Save as a style', 'a name; the style, title, parameter block and labels above are saved');
					break;
				case 'preset': {
					const d = await this.presets(run?.problem).catch(() => undefined);
					const names = (d?.presets ?? []).map(p => p.name).filter(n => n !== 'none');
					const pick2 = await vscode.window.showQuickPick([...names, '$(add) new…'], { title: 'Add this figure to the preset' });
					if (pick2 === '$(add) new…') {
						await ask('preset', 'New preset', 'a name');
					} else if (pick2) {
						st.preset = pick2;
					}
					break;
				}
			}
		}
	}

	private async editPresets(): Promise<void> {
		const d = await this.presets();
		const file = d.path;
		if (!fs.existsSync(file)) {
			fs.mkdirSync(path.dirname(file), { recursive: true });
			fs.writeFileSync(file, PRESETS_TEMPLATE);
		}
		this.presetCache.clear();
		await vscode.window.showTextDocument(vscode.Uri.file(file));
	}

	private async visDefaults(): Promise<void> {
		const which = await vscode.window.showQuickPick([
			{ label: 'Default style', description: 'how every figure reads unless asked otherwise', value: 'style' },
			{ label: 'Default preset', description: 'what every run draws when it ends', value: 'preset' },
		], { title: 'Figure defaults' });
		if (!which) {
			return;
		}
		const name = which.value === 'style' ? await this.pickStyle()
			: await this.pickFigures(this.problems.names()[0] ?? '', undefined);
		if (!name) {
			return;
		}
		await this.ath.json(['presets', 'default', which.value, name, ...(which.value === 'preset' ? ['-p', this.problems.names()[0] ?? ''] : [])]);
		this.presetCache.clear();
		vscode.window.setStatusBarMessage(`$(check) default ${which.value}: ${name}`, 5000);
	}

	// -- jobs, notes, deleting -------------------------------------------------------------------

	private async stopJob(arg?: any): Promise<void> {
		let job: JobInfo | undefined = arg?.t === 'job' ? arg.job : undefined;
		if (!job) {
			const live = this.monitor.rendering();
			if (!live.length) {
				vscode.window.showInformationMessage('nothing is rendering');
				return;
			}
			const pick = await vscode.window.showQuickPick(live.map(j => ({ label: j.title, description: jobProgress(j), job: j })),
				{ placeHolder: 'stop which' });
			job = pick?.job;
		}
		if (!job) {
			return;
		}
		await this.ath.json(['jobs', 'stop', job.id]);
		vscode.window.setStatusBarMessage(`$(debug-stop) stopping ${job.title}; finished files stay`, 5000);
		setTimeout(() => this.monitor.refresh(), 1000);
	}

	private async delete(arg?: any): Promise<void> {
		const t = await this.pickRun(arg, 'delete which', false);
		if (!t) {
			return;
		}
		const run = t.run;
		if (run && ['running', 'queued'].includes(run.status)) {
			throw new Error(`${t.name} is ${run.status}; stop it first`);
		}
		const size = dirSize(t.dir);
		const what = t.kind === 'run' ? 'run' : t.kind === 'sweep' ? 'campaign (every run in it)' : 'verification';
		const ok = await vscode.window.showWarningMessage(`Delete ${what} ${t.name}?`, { modal: true,
			detail: `${this.ath.rel(t.dir)}, ${(size / 1e6).toFixed(1)} MB: data, figures, input, log. This cannot be undone.` }, 'Delete');
		if (ok !== 'Delete') {
			return;
		}
		this.dashboards.close?.(t.dir);
		await this.ath.json(['rm', t.dir, '--yes']);
		this.monitor.refresh();
		vscode.window.setStatusBarMessage(`$(trash) deleted ${t.name}`, 5000);
	}

	private async note(arg?: any): Promise<void> {
		const t = await this.pickRun(arg, 'note on which run');
		if (!t?.run) {
			return;
		}
		const v = await vscode.window.showInputBox({ title: `Note on ${t.name}`, value: t.run.note ?? '',
			prompt: 'why it exists, what it showed; shown in the tooltip and on the dashboard. Empty removes it' });
		if (v === undefined) {
			return;
		}
		await this.ath.json(v.trim() ? ['note', t.dir, v.trim()] : ['note', t.dir, '--clear']);
		this.monitor.refresh();
	}

	private async rerunExact(arg?: any): Promise<void> {
		const t = await this.pickRun(arg, 'run exactly again: which run');
		if (!t?.run) {
			return;
		}
		const ok = await vscode.window.showInformationMessage(`Run ${t.name} again exactly?`, { modal: true,
			detail: 'The same binary and the same input file, byte for byte: a reproduction, not a new experiment.' }, 'Run');
		if (ok !== 'Run') {
			return;
		}
		const d = await this.ath.json(['rerun', t.dir, '--exact']);
		this.monitor.refresh();
		if (d.dir) {
			this.dashboards.open(d.dir);
		}
	}

	// -- control -------------------------------------------------------------------------------

	private async stop(arg?: any): Promise<void> {
		const t = this.target(arg) ?? await this.pickRunActive('stop which');
		if (!t) {
			return;
		}
		const what = t.kind === 'run' ? t.name : `${t.kind === 'sweep' ? 'campaign' : 'verification'} ${t.name} (every run in it)`;
		const ok = await vscode.window.showWarningMessage(`Stop ${what}?`, { modal: true,
			detail: 'Athena++ gets SIGTERM and writes its final dump; the run can be resumed from its last restart file.' }, 'Stop');
		if (ok !== 'Stop') {
			return;
		}
		const d = await this.ath.json(['stop', t.dir]);
		vscode.window.setStatusBarMessage(`$(debug-stop) stopped: ${(d.stopped ?? []).join(', ') || 'nothing was running'}`, 6000);
		this.monitor.refresh();
	}

	private async pickRunActive(prompt: string): Promise<Target | undefined> {
		const act = this.monitor.active();
		if (!act.length) {
			vscode.window.showInformationMessage('nothing is running');
			return undefined;
		}
		const pick = await vscode.window.showQuickPick(act.map(r => ({ label: r.name, description: r.status, dir: r.dir,
			iconPath: statusIcon(r.status) })), { placeHolder: prompt });
		return pick ? this.target(pick.dir) : undefined;
	}

	private async resume(arg?: any): Promise<void> {
		const t = await this.pickRun(arg, 'resume which', false);
		if (!t) {
			return;
		}
		const args = ['resume', t.dir];
		if (t.run?.status === 'collapsed') {
			const go = await vscode.window.showWarningMessage(`${t.name} collapsed: ${t.run.reason ?? ''}`, { modal: true,
				detail: 'Resuming continues from the last restart dump with the same input; it will collapse again unless something changed. "Run again…" starts a changed copy instead.' },
			'Resume anyway', 'Run again with changes…');
			if (go === 'Run again with changes…') {
				return this.rerun(t.dir);
			}
			if (go !== 'Resume anyway') {
				return;
			}
		}
		if (t.kind === 'sweep') {
			const pick = await vscode.window.showQuickPick([{ label: 'failed and stopped runs' },
				{ label: 'collapsed runs too', flag: '--collapsed' }], { title: `Resume campaign ${t.name}` });
			if (!pick) {
				return;
			}
			if ((pick as any).flag) {
				args.push((pick as any).flag);
			}
		}
		const r = await this.ath.text(args, `ath: resuming ${t.name}…`);
		if (r.code) {
			const noDump = /restart/.test(r.stderr + r.stdout);
			const pick = await vscode.window.showErrorMessage((r.stderr || r.stdout).trim().split('\n').pop() ?? 'resume failed',
				...(noDump && t.kind === 'run' ? ['From scratch'] : []));
			if (pick === 'From scratch') {
				await this.ath.text(['resume', t.dir, '--from-scratch'], `ath: restarting ${t.name} from t = 0…`);
			}
		}
		this.monitor.refresh();
	}

	private async showActive(): Promise<void> {
		const s = this.monitor.snapshot;
		const act = this.monitor.active();
		const items: (vscode.QuickPickItem & { dir?: string })[] = [];
		const row = (r: RunInfo) => {
			const pct = r.progress.fraction !== undefined ? `${(100 * r.progress.fraction).toFixed(1)}%` : '';
			const eta = r.status === 'running' && r.progress.eta_s ? `ETA ${fmtDuration(r.progress.eta_s)}` : '';
			return { label: r.name, description: [outcome(r), pct, eta].filter(Boolean).join(' · '),
				detail: r.parent ? `${r.parent.kind} ${path.basename(r.parent.dir)}` : r.problem, dir: r.dir, iconPath: statusIcon(outcome(r)) };
		};
		if (act.length) {
			items.push({ label: 'active', kind: vscode.QuickPickItemKind.Separator }, ...act.map(row));
		}
		const groups = [...s.sweeps, ...s.verify].filter(g => g.status === 'running' || g.status === 'queued');
		if (groups.length) {
			items.push({ label: 'campaigns and verification', kind: vscode.QuickPickItemKind.Separator },
				...groups.map(g => ({ label: g.name, description: g.status, dir: g.dir, iconPath: statusIcon(g.status) })));
		}
		items.push({ label: 'recent', kind: vscode.QuickPickItemKind.Separator }, ...s.runs.filter(r => !act.includes(r)).slice(0, 8).map(row));
		const pick = await vscode.window.showQuickPick(items, { placeHolder: act.length ? `${act.length} active` : 'nothing active: recent runs' });
		if (pick?.dir) {
			this.dashboards.open(pick.dir);
		}
	}

	private reveal(arg?: any): void {
		const dir = this.target(arg)?.dir ?? (arg?.dir as string | undefined) ?? (arg?.t === 'study' ? arg.dir : undefined);
		if (dir) {
			vscode.commands.executeCommand('revealInExplorer', vscode.Uri.file(dir));
		}
	}

	private copyId(arg?: any): void {
		const t = this.target(arg);
		if (t) {
			vscode.env.clipboard.writeText(t.id);
			vscode.window.setStatusBarMessage(`$(copy) ${t.id}`, 3000);
		}
	}

	private async followLog(arg?: any): Promise<void> {
		const t = await this.pickRun(arg, 'follow the log of');
		if (!t) {
			return;
		}
		const term = vscode.window.createTerminal({ name: `log: ${t.name}`, cwd: t.dir, iconPath: new vscode.ThemeIcon('output') });
		term.show();
		term.sendText(`tail -n 40 -F log.txt`);
	}

	private async attach(arg?: any): Promise<void> {
		const t = await this.pickRun(arg, 'attach which run', false);
		if (!t) {
			return;
		}
		const d = await this.ath.json(['study', 'ls']);
		const pick = await vscode.window.showQuickPick((d.studies ?? []).map((s: string[]) => ({ label: s[0], description: `${s[1]} · ${s[2]}`, detail: s[3] })).reverse(),
			{ title: `Attach ${t.name} to a study` }) as vscode.QuickPickItem | undefined;
		if (!pick) {
			return;
		}
		await this.ath.text(['study', 'attach', pick.label, t.dir], `ath: attaching ${t.name}…`);
		this.views.studies.refresh();
		vscode.window.setStatusBarMessage(`$(link) ${t.name} → ${pick.label}`, 5000);
	}

	// -- problems, verification, theory -----------------------------------------------------

	private async problemArg(arg: any, prompt: string): Promise<string | undefined> {
		if (arg?.t === 'problem') {
			return arg.name;
		}
		if (typeof arg === 'string' && this.problems.names().includes(arg)) {
			return arg;
		}
		const names = this.problems.names();
		return names.length === 1 ? names[0] : vscode.window.showQuickPick(names, { placeHolder: prompt });
	}

	private async verifyQuick(arg?: any): Promise<void> {
		const p = await this.problemArg(arg, 'verify which problem');
		if (p) {
			this.ath.terminal(['verify', p], 'ath verify');
		}
	}

	private async verifyFull(arg?: any): Promise<void> {
		const p = await this.problemArg(arg, 'verify which problem');
		if (!p) {
			return;
		}
		const dry = await this.ath.text(['verify', p, '--full', '--dry-run'], 'ath: planning the full verification…');
		const tail = dry.stdout.trim().split('\n').pop() ?? '';
		const go = await vscode.window.showInformationMessage(`Full verification of ${p}: ${tail}`, { modal: true,
			detail: 'It runs detached on the shared slots; a notification comes when REPORT.md is written.' }, 'Start', 'Show the cases');
		if (go === 'Show the cases') {
			this.ath.output.show(true);
			return;
		}
		if (go !== 'Start') {
			return;
		}
		const d = await this.ath.json(['verify', p, '--full']);
		this.monitor.refresh();
		if (d.dir) {
			this.dashboards.open(d.dir);
		}
	}

	private async theory(arg?: any): Promise<void> {
		const p = await this.problemArg(arg, 'theory of which problem');
		if (!p) {
			return;
		}
		const r = await this.ath.text(['theory', p], `ath: predictions for ${p}…`);
		const doc = await vscode.workspace.openTextDocument({ content: r.stdout || r.stderr, language: 'plaintext' });
		await vscode.window.showTextDocument(doc, { preview: true });
	}

	private async theoryAudit(arg?: any): Promise<void> {
		const p = await this.problemArg(arg, 'audit the theory of which problem');
		if (p) {
			this.ath.terminal(['theory', p, '--audit'], 'ath theory');
		}
	}

	private async previewInput(arg?: any): Promise<void> {
		let problem: string | undefined = arg?.t === 'problem' ? arg.name : undefined;
		let variant: string | undefined;
		if (!problem) {
			const p = await this.pickProblem('input of which problem');
			if (!p) {
				return;
			}
			({ problem, variant } = p);
		}
		const kv = await vscode.window.showInputBox({ title: `Input for ${problem}${variant ? ':' + variant : ''}`,
			placeHolder: 'alpha=0.01 nx1=256   (empty: the defaults)' });
		if (kv === undefined) {
			return;
		}
		const r = await this.ath.run(['input', problem, ...(variant ? ['--variant', variant] : []), ...kv.split(/\s+/).filter(Boolean)]);
		if (r.code) {
			throw new Error((r.stderr || r.stdout).trim().split('\n').pop());
		}
		const doc = await vscode.workspace.openTextDocument({ content: r.stdout, language: 'athinput' });
		await vscode.window.showTextDocument(doc, { preview: true });
	}

	private async newStudy(): Promise<void> {
		const slug = await vscode.window.showInputBox({ title: 'New study: short name', placeHolder: 'viscous-spreading',
			validateInput: s => /^[a-z0-9][a-z0-9-]*$/.test(s) ? undefined : 'lowercase words joined by -' });
		if (!slug) {
			return;
		}
		const kind = await vscode.window.showQuickPick(['investigation', 'validation', 'campaign', 'verification', 'report'],
			{ title: 'kind' });
		if (!kind) {
			return;
		}
		const title = await vscode.window.showInputBox({ title: 'title (the report language is fine)', value: slug.replace(/-/g, ' ') });
		if (title === undefined) {
			return;
		}
		const d = await this.ath.json(['study', 'new', slug, '--kind', kind, '--title', title]);
		this.views.studies.refresh();
		const dir = d.dir ?? d.study;
		if (dir && fs.existsSync(path.join(dir, 'README.md'))) {
			await this.openFile(path.join(dir, 'README.md'));
		}
	}

	private async newProblem(): Promise<void> {
		const name = await vscode.window.showInputBox({ title: 'New problem: name (also the generator file)',
			validateInput: s => /^[a-z][a-z0-9_]*$/.test(s) ? undefined : 'lowercase, digits and _' });
		if (!name) {
			return;
		}
		const coord = await vscode.window.showQuickPick(['cartesian', 'cylindrical', 'spherical_polar'], { title: 'coordinates' });
		if (!coord) {
			return;
		}
		const from = await vscode.window.showQuickPick(['(empty template)', ...this.problems.names()], { title: 'start from' });
		if (!from) {
			return;
		}
		const args = ['new', name, '--coord', coord, ...(from.startsWith('(') ? [] : ['--from', from])];
		const r = await this.ath.text(args, `ath: scaffolding ${name}…`, true);
		if (!r.code) {
			this.problems.invalidate();
			await this.openFile(path.join(this.ath.root, 'problems', name, 'problem.toml'));
		}
	}

	private async variantStatus(arg?: any): Promise<void> {
		const p = arg?.problem ?? await this.problemArg(arg, 'variants of which problem');
		if (p) {
			await this.ath.text(['variant', 'status', p], `ath: variants of ${p}…`, true);
		}
	}

	private async doctor(): Promise<void> {
		const r = await this.ath.text(['doctor'], 'ath: checking the environment…', true);
		if (r.code) {
			vscode.window.showWarningMessage('ath doctor found problems: see the ath output');
		}
	}

	private async lint(uri?: vscode.Uri): Promise<void> {
		const doc = uri ? await vscode.workspace.openTextDocument(uri) : vscode.window.activeTextEditor?.document;
		if (!doc) {
			return;
		}
		if (doc.isDirty) {
			await doc.save();
		}
		const n = await this.athinput.lint(doc);
		vscode.window.setStatusBarMessage(n > 0 ? `$(warning) ath lint: ${n} finding(s)` : n === 0 ? '$(pass) ath lint: clean' : '$(error) ath lint failed', 5000);
	}

	// -- files -----------------------------------------------------------------------------------

	async openFile(file: string, beside = false): Promise<void> {
		if (!file) {
			return;
		}
		if (!fs.existsSync(file)) {
			vscode.window.showWarningMessage(`${this.ath.rel(file)} does not exist (yet)`);
			return;
		}
		const uri = vscode.Uri.file(file);
		const column = beside ? vscode.ViewColumn.Beside : undefined;
		if (/\.pdf$/i.test(file)) {
			await this.openExternal(file);                      // VS Code has no PDF viewer of its own
		} else if (/\.(png|jpe?g|gif|svg|mp4|webm)$/i.test(file)) {
			await vscode.commands.executeCommand('vscode.open', uri, column);
		} else if (/\.md$/i.test(file)) {
			await vscode.commands.executeCommand('markdown.showPreview', uri);
		} else {
			await vscode.window.showTextDocument(uri, { viewColumn: column, preview: true });
		}
	}

	async openExternal(file: string): Promise<void> {
		if (process.env.WSL_DISTRO_NAME) {
			execFile('wslpath', ['-w', file], (err, out) => {
				if (!err) {
					execFile('explorer.exe', [out.trim()], () => undefined);
				}
			});
			return;
		}
		await vscode.env.openExternal(vscode.Uri.file(file));
	}
}


interface Look {
	figures?: string;
	style?: string;
}

type FormResult = { changes: Map<string, string>; tag: string } & Look;

interface PresetList {
	path: string;
	kinds: string[];
	styles: { name: string; default: boolean; font: string; font_size: number; format: string; title: string;
		info: string; info_pos: string }[];
	presets: { name: string; default: boolean; style?: string | null;
		figures: (string | { kind: string; name?: string; movie?: boolean })[] }[];
}

function lookArgs(l: Look): string[] {
	return [...(l.figures ? ['--figures', l.figures] : []), ...(l.style ? ['--style', l.style] : [])];
}

function dirSize(dir: string): number {
	let n = 0;
	const walk = (d: string) => {
		for (const e of fs.readdirSync(d, { withFileTypes: true })) {
			const p = path.join(d, e.name);
			if (e.isDirectory()) {
				walk(p);
			} else if (e.isFile()) {
				n += fs.statSync(p).size;
			}
		}
	};
	try {
		walk(dir);
	} catch {
		// a file went away while counting
	}
	return n;
}

const PRESETS_TEMPLATE = `# ath vis: figure styles and presets. \`ath presets\` lists them, \`ath vis --help\` explains the keys.
#
# default_style  = "screen"        # screen | paper | talk | one of yours
# default_preset = "standard"      # what every run draws when it ends
#
# [styles.thesis]
# base     = "paper"               # start from a built-in style
# title    = "{field},  {time}"    # {run} {time} {t} {field} {name} {cycle} {problem} {<parameter>}
# info     = "alpha, C_prime"      # none | short | physics | full | a list of parameters
# info_pos = "upper right"         # right | below | title | upper/lower left/right | none
# font_size = 10
# labels   = { rho = "$\\Sigma$", time = "$t$ / orbits" }
#
# [presets.quick]
# style   = "screen"
# figures = ["history", "diagnostics", { kind = "map", fields = ["rho"], frames = "0,mid,-1" }]
#
# [presets.movies]
# figures = [{ kind = "map", fields = ["rho"], norm = "azimuthal", movie = true }]
`;

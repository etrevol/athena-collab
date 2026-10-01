// What results/ holds, read straight from the files ath writes: run.json, status.json,
// progress.json, health.json for a run; sweep.json and status.json for a campaign;
// verify.json and results.json for a verification. No vscode import: tested under node.

import * as fs from 'fs';
import * as path from 'path';

export type Status = 'queued' | 'running' | 'completed' | 'failed' | 'stopped' | 'collapsed'
	| 'killed' | 'lost' | 'done' | 'unknown';

export const ACTIVE: Status[] = ['queued', 'running'];
export const BAD: Status[] = ['failed', 'collapsed', 'killed', 'lost'];

export interface Check {
	status: string;
	name: string;
	value: unknown;
	detail: string;
	group?: string;
}

export interface Health {
	verdict: string;
	checks: Check[];
}

export interface Progress {
	updated?: string;
	cycle?: number;
	time?: number;
	tlim?: number;
	orbits?: number;
	dt?: number;
	dt0?: number | null;
	dt_hyperbolic?: number;
	dt_parabolic?: number;
	fraction?: number;
	eta_s?: number | null;
	cycles_per_time?: number;
}

export interface RunInfo {
	kind: 'run';
	id: string;
	dir: string;
	name: string;
	parent?: { kind: 'sweep' | 'verify'; id: string; dir: string };
	problem: string;
	variant: string | null;
	overrides: Record<string, unknown>;
	params: Record<string, unknown>;
	derived: Record<string, unknown>;
	raw: Record<string, unknown>;
	estimate: Record<string, number>;
	status: Status;
	reason?: string;
	created?: string;
	started?: string;
	ended?: string;
	pid?: number;
	progress: Progress;
	health?: Health;
	timeUnit: number;
	timeUnitName: string;
	tlim: number;
	note?: string;
	build?: { binary?: string; configure?: string[]; pgen_sha1?: string; git?: { commit?: string; branch?: string; dirty?: boolean } };
	source?: { commit?: string; pgen?: string; pgen_sha1?: string; problem_sha1?: string; uncommitted?: boolean };
	figureSet?: { preset?: string; style?: string | null; list?: unknown[] };
	rerunOf?: string;
	exact?: boolean;
}

// A figure set or a movie being drawn: .ath/jobs/<id>.json, written by ath as it goes.
export interface JobInfo {
	id: string;
	kind: 'figures' | 'movie';
	title: string;
	run?: string | null;
	run_dir?: string | null;
	pid: number;
	started: string;
	updated: string;
	ended?: string | null;
	status: 'running' | 'completed' | 'stopped' | 'failed' | 'died';
	done: number;
	total: number;
	unit: string;
	detail: string;
	outputs: string[];
	error?: string | null;
}

export interface GroupInfo {
	kind: 'sweep' | 'verify';
	id: string;
	dir: string;
	name: string;
	problem: string;
	status: Status;
	note?: string;
	varying: string[];
	verdict?: string;
	rows?: Check[];
	created?: string;
	runs: RunInfo[];
}

export interface Snapshot {
	runs: RunInfo[];
	sweeps: GroupInfo[];
	verify: GroupInfo[];
	jobs: JobInfo[];
}

// Python's json writes NaN and Infinity, which JSON.parse refuses.
export function parseJson(text: string): any {
	return JSON.parse(text.replace(/([:\[,]\s*)-?(?:NaN|Infinity)(?=\s*[,}\]])/g, '$1null'));
}

function readJson(p: string): any {
	try {
		return parseJson(fs.readFileSync(p, 'utf8'));
	} catch {
		return undefined;
	}
}

function subdirs(p: string): string[] {
	try {
		return fs.readdirSync(p, { withFileTypes: true })
			.filter(d => d.isDirectory() || d.isSymbolicLink())
			.map(d => path.join(p, d.name));
	} catch {
		return [];
	}
}

export function alive(pid: number | undefined): boolean {
	if (!pid) {
		return false;
	}
	try {
		process.kill(pid, 0);
	} catch (e: any) {
		if (e.code !== 'EPERM') {
			return false;
		}
	}
	try {
		return fs.readFileSync(`/proc/${pid}/stat`, 'utf8').split(' ')[2] !== 'Z';
	} catch {
		return true;
	}
}

export function readRun(dir: string, parent?: RunInfo['parent']): RunInfo | undefined {
	const spec = readJson(path.join(dir, 'run.json'));
	if (!spec) {
		return undefined;
	}
	const st = readJson(path.join(dir, 'status.json')) ?? {};
	let status: Status = st.status ?? 'unknown';
	if (status === 'running' && !alive(st.pid)) {
		status = 'lost';
	}
	const id: string = spec.id ?? path.basename(dir);
	const problem: string = spec.problem ?? '?';
	const cut = id.indexOf(`-${problem}-`);
	const stamp = /^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})/.exec(id);
	const untagged = stamp ? `${problem} ${stamp[2]}-${stamp[3]} ${stamp[4]}:${stamp[5]}` : id;
	const name = parent ? path.basename(dir) : (cut >= 0 ? id.slice(cut + problem.length + 2) : untagged);
	return {
		kind: 'run', id, dir, name, parent, problem,
		variant: spec.variant ?? null,
		overrides: spec.overrides ?? {},
		params: spec.params ?? {},
		derived: spec.derived ?? {},
		raw: spec.raw ?? {},
		estimate: spec.estimate ?? {},
		status, reason: st.reason ?? undefined,
		created: st.created ?? spec.created, started: st.started, ended: st.ended, pid: st.pid,
		progress: readJson(path.join(dir, 'progress.json')) ?? {},
		health: readJson(path.join(dir, 'health.json')),
		timeUnit: spec.time_unit ?? 1,
		timeUnitName: spec.time_unit_name ?? 't',
		tlim: spec.tlim ?? 0,
		note: spec.note ?? undefined,
		build: spec.build, source: spec.source,
		figureSet: typeof spec.figures === 'object' && spec.figures ? spec.figures : undefined,
		rerunOf: spec.rerun_of, exact: !!spec.exact,
	};
}

// Jobs still running, and those that ended within the last ten minutes; a running job
// whose process is gone has died.
export function readJobs(root: string, recentMs = 600000): JobInfo[] {
	const dir = path.join(root, '.ath', 'jobs');
	let names: string[];
	try {
		names = fs.readdirSync(dir).filter(f => f.endsWith('.json'));
	} catch {
		return [];
	}
	const out: JobInfo[] = [];
	const now = Date.now();
	for (const f of names) {
		const j = readJson(path.join(dir, f)) as JobInfo | undefined;
		if (!j) {
			continue;
		}
		if (j.status === 'running' && !alive(j.pid)) {
			j.status = 'died';
		}
		const ended = Date.parse(j.ended ?? j.updated ?? '');
		if (j.status === 'running' || (isFinite(ended) && now - ended < recentMs)) {
			out.push(j);
		}
	}
	return out.sort((a, b) => b.id.localeCompare(a.id));
}

export function jobProgress(j: JobInfo): string {
	const count = j.total ? `${j.done}/${j.total} ${j.unit}` : `${j.done} ${j.unit}`;
	if (j.status === 'running') {
		const pct = j.total ? ` (${Math.round(100 * j.done / j.total)}%)` : '';
		return j.unit === 'frames' || !j.detail ? count + pct : `${count}${pct} · ${j.detail}`;
	}
	if (j.status === 'completed') {
		return `${j.outputs.length} file${j.outputs.length === 1 ? '' : 's'}`;
	}
	return `${j.status} at ${count}${j.error ? ` · ${j.error}` : ''}`;
}

function groupStatus(own: Status | undefined, runs: RunInfo[], pid?: number): Status {
	if (runs.some(r => r.status === 'running')) {
		return 'running';
	}
	if (own === 'running') {
		if (alive(pid)) {
			return 'running';
		}
		return runs.some(r => r.status === 'queued') ? 'lost' : 'done';
	}
	return own ?? 'done';
}

export function readSweep(dir: string): GroupInfo | undefined {
	const spec = readJson(path.join(dir, 'sweep.json'));
	if (!spec) {
		return undefined;
	}
	const st = readJson(path.join(dir, 'status.json')) ?? {};
	const parent = { kind: 'sweep' as const, id: spec.id ?? path.basename(dir), dir };
	const order: string[] = (spec.runs ?? []).map((r: any) => r.name);
	const runs = subdirs(path.join(dir, 'runs'))
		.map(d => readRun(d, parent))
		.filter((r): r is RunInfo => !!r)
		.sort((a, b) => order.indexOf(a.name) - order.indexOf(b.name));
	return {
		kind: 'sweep', id: parent.id, dir, name: spec.tag || parent.id, problem: spec.problem ?? '?',
		status: groupStatus(st.status, runs, st.scheduler_pid), note: spec.note,
		varying: spec.varying ?? [], created: spec.created, runs,
	};
}

export function readVerify(dir: string): GroupInfo | undefined {
	const spec = readJson(path.join(dir, 'verify.json'));
	if (!spec) {
		return undefined;
	}
	const res = readJson(path.join(dir, 'results.json'));
	const st = readJson(path.join(dir, 'status.json')) ?? {};
	const parent = { kind: 'verify' as const, id: spec.id ?? path.basename(dir), dir };
	const order: string[] = (spec.cases ?? []).map((c: any) => c.name);
	const runs = subdirs(path.join(dir, 'cases'))
		.map(d => readRun(d, parent))
		.filter((r): r is RunInfo => !!r)
		.sort((a, b) => order.indexOf(a.name) - order.indexOf(b.name));
	let status = groupStatus(st.status, runs, st.pid);
	if (res?.finished) {
		status = 'done';
	}
	return {
		kind: 'verify', id: parent.id, dir, name: `${spec.problem} ${spec.profile}`,
		problem: spec.problem ?? '?', status, varying: [], created: spec.created, runs,
		verdict: res?.verdict, rows: res?.rows,
	};
}

export function scan(results: string): Snapshot {
	const byNewest = (a: { id: string }, b: { id: string }) => b.id.localeCompare(a.id);
	return {
		jobs: readJobs(path.dirname(results)),
		runs: subdirs(path.join(results, 'runs')).map(d => readRun(d))
			.filter((r): r is RunInfo => !!r).sort(byNewest),
		sweeps: subdirs(path.join(results, 'sweeps')).map(readSweep)
			.filter((g): g is GroupInfo => !!g).sort(byNewest),
		verify: subdirs(path.join(results, 'verify')).map(readVerify)
			.filter((g): g is GroupInfo => !!g).sort(byNewest),
	};
}

export function allRuns(s: Snapshot): RunInfo[] {
	return [...s.runs, ...s.sweeps.flatMap(g => g.runs), ...s.verify.flatMap(g => g.runs)];
}

// What a run's state reads as in one word, verdict included.
export function outcome(r: RunInfo): string {
	if (ACTIVE.includes(r.status) || r.status !== 'completed') {
		return r.status;
	}
	return r.health?.verdict ?? 'completed';
}

export function changed(r: RunInfo): [string, unknown][] {
	const skip = new Set(['frames', 'uov_frames', 'hst_per_orbit', 'restart_every', 'digits']);
	return Object.entries(r.overrides).filter(([k]) => !skip.has(k));
}

export function fmtNum(v: unknown): string {
	if (typeof v !== 'number') {
		return String(v);
	}
	if (Number.isInteger(v) && Math.abs(v) < 1e6) {
		return String(v);
	}
	const a = Math.abs(v);
	if (a !== 0 && (a < 1e-3 || a >= 1e5)) {
		return v.toExponential(2).replace('e+', 'e');
	}
	return String(Number(v.toPrecision(4)));
}

export function fmtDuration(s: number | null | undefined): string {
	if (s === null || s === undefined || !isFinite(s)) {
		return '-';
	}
	s = Math.round(s);
	const h = Math.floor(s / 3600);
	const m = Math.floor((s % 3600) / 60);
	if (h > 48) {
		return `${Math.round(h / 24)} d`;
	}
	if (h) {
		return `${h} h ${String(m).padStart(2, '0')} min`;
	}
	if (m) {
		return `${m} min ${String(s % 60).padStart(2, '0')} s`;
	}
	return `${s} s`;
}

export function dtDrop(p: Progress): number | undefined {
	return p.dt0 && p.dt ? p.dt0 / p.dt : undefined;
}

// Model time in the run's own unit, as `12.3 / 50 orbits`.
export function progressText(r: RunInfo): string {
	const p = r.progress;
	const unit = r.timeUnitName === 'orbit' ? 'orbits' : r.timeUnitName;
	const total = r.tlim / (r.timeUnit || 1);
	const now = p.time !== undefined ? p.time / (r.timeUnit || 1) : undefined;
	if (now === undefined) {
		return `${fmtNum(total)} ${unit}`;
	}
	return `${fmtNum(Number(now.toFixed(2)))} / ${fmtNum(total)} ${unit}`;
}

export function listFiles(dir: string, exts: string[]): string[] {
	try {
		return fs.readdirSync(dir)
			.filter(f => exts.includes(path.extname(f).toLowerCase()))
			.sort()
			.map(f => path.join(dir, f));
	} catch {
		return [];
	}
}

// a movie's still is .<name>.poster.png beside it, hidden here
export function figures(dir: string): string[] {
	return listFiles(path.join(dir, 'figs'), ['.png', '.svg', '.pdf', '.mp4', '.gif'])
		.filter(f => !path.basename(f).startsWith('.'));
}

export function poster(movie: string): string {
	return path.join(path.dirname(movie), `.${path.basename(movie, path.extname(movie))}.poster.png`);
}

export function hstFile(dir: string): string | undefined {
	return listFiles(path.join(dir, 'data'), ['.hst'])[0];
}

export function tail(file: string, lines: number): string[] {
	try {
		const fd = fs.openSync(file, 'r');
		const size = fs.fstatSync(fd).size;
		const n = Math.min(size, 16384);
		const buf = Buffer.alloc(n);
		fs.readSync(fd, buf, 0, n, size - n);
		fs.closeSync(fd);
		return buf.toString('utf8').split('\n').filter(l => l.trim()).slice(-lines);
	} catch {
		return [];
	}
}

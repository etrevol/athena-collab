import { test } from 'node:test';
import * as assert from 'node:assert';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { fmtDuration, fmtNum, jobProgress, outcome, parseJson, progressText, readJobs, scan } from '../model';

test('Python JSON with Infinity and NaN parses, strings untouched', () => {
	const d = parseJson('{"a": Infinity, "b": [-Infinity, NaN], "c": "NaN here", "d": 1}');
	assert.deepStrictEqual(d, { a: null, b: [null, null], c: 'NaN here', d: 1 });
});

test('numbers and durations read the way ath prints them', () => {
	assert.strictEqual(fmtNum(128), '128');
	assert.strictEqual(fmtNum(1e-4), '1.00e-4');
	assert.strictEqual(fmtNum(0.019819), '0.01982');
	assert.strictEqual(fmtDuration(3725), '1 h 02 min');
	assert.strictEqual(fmtDuration(null), '-');
});

function write(p: string, d: unknown) {
	fs.mkdirSync(path.dirname(p), { recursive: true });
	fs.writeFileSync(p, JSON.stringify(d));
}

test('scan reads runs, a campaign and a dead run as lost', () => {
	const root = fs.mkdtempSync(path.join(os.tmpdir(), 'ath-'));
	const run = path.join(root, 'runs', '20260101-000000-disk-a');
	write(path.join(run, 'run.json'), { id: '20260101-000000-disk-a', problem: 'disk', overrides: { alpha: 0.01 },
		params: {}, time_unit: 2, time_unit_name: 'orbit', tlim: 20 });
	write(path.join(run, 'status.json'), { status: 'completed' });
	write(path.join(run, 'health.json'), { verdict: 'warn', checks: [] });
	write(path.join(run, 'progress.json'), { time: 5 });
	const dead = path.join(root, 'runs', '20260102-000000-disk-b');
	write(path.join(dead, 'run.json'), { id: '20260102-000000-disk-b', problem: 'disk' });
	write(path.join(dead, 'status.json'), { status: 'running', pid: 999999 });
	const sw = path.join(root, 'sweeps', '20260103-000000-grid');
	write(path.join(sw, 'sweep.json'), { id: '20260103-000000-grid', tag: 'grid', problem: 'disk', varying: ['alpha'],
		runs: [{ name: 'b' }, { name: 'a' }] });
	write(path.join(sw, 'status.json'), { status: 'done' });
	for (const n of ['a', 'b']) {
		write(path.join(sw, 'runs', n, 'run.json'), { id: n, problem: 'disk' });
		write(path.join(sw, 'runs', n, 'status.json'), { status: 'queued' });
	}
	const s = scan(root);
	assert.deepStrictEqual(s.runs.map(r => r.name), ['b', 'a']);
	assert.strictEqual(s.runs[0].status, 'lost');
	assert.strictEqual(outcome(s.runs[1]), 'warn');
	assert.strictEqual(progressText(s.runs[1]), '2.5 / 10 orbits');
	assert.deepStrictEqual(s.sweeps[0].runs.map(r => r.name), ['b', 'a']);
	fs.rmSync(root, { recursive: true });
});

test('jobs: a running job of a dead process has died, old finished ones are dropped', () => {
	const root = fs.mkdtempSync(path.join(os.tmpdir(), 'ath-jobs-'));
	const d = path.join(root, '.ath', 'jobs');
	fs.mkdirSync(d, { recursive: true });
	const now = new Date(Date.now() - new Date().getTimezoneOffset() * 60000).toISOString().slice(0, 19);   // local, as ath writes it
	const base = { kind: 'movie', title: 'map movie rho', pid: process.pid, started: now, updated: now, done: 41,
		total: 101, unit: 'frames', detail: 'frame 41 of 101', outputs: [] };
	fs.writeFileSync(path.join(d, 'b.json'), JSON.stringify({ ...base, id: 'b', status: 'running' }));
	fs.writeFileSync(path.join(d, 'c.json'), JSON.stringify({ ...base, id: 'c', status: 'running', pid: 2 ** 22 + 7 }));
	fs.writeFileSync(path.join(d, 'a.json'), JSON.stringify({ ...base, id: 'a', status: 'completed', ended: '2020-01-01T00:00:00',
		outputs: ['x.mp4'] }));
	const jobs = readJobs(root);
	assert.deepStrictEqual(jobs.map(j => [j.id, j.status]), [['c', 'died'], ['b', 'running']]);
	assert.strictEqual(jobProgress(jobs[1]), '41/101 frames (41%)');
	assert.strictEqual(jobProgress({ ...jobs[1], status: 'completed', outputs: ['x.mp4'] }), '1 file');
	fs.rmSync(root, { recursive: true, force: true });
});

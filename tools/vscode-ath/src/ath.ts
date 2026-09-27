// The ath command: where it is, and running it for JSON, for text, or in a terminal.

import { execFile, ChildProcess } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as vscode from 'vscode';
import { parseJson } from './model';

export interface Result {
	code: number;
	stdout: string;
	stderr: string;
}

export class Ath {
	readonly output = vscode.window.createOutputChannel('ath');
	private term: vscode.Terminal | undefined;

	constructor(readonly root: string) {}

	static find(): Ath | undefined {
		const folders = vscode.workspace.workspaceFolders ?? [];
		for (const f of folders) {
			const p = f.uri.fsPath;
			if (fs.existsSync(path.join(p, 'ath')) || fs.existsSync(path.join(p, 'problems'))) {
				return new Ath(p);
			}
		}
		return undefined;
	}

	get command(): string {
		const set = vscode.workspace.getConfiguration('ath').get<string>('command', '');
		if (set) {
			return set;
		}
		const local = path.join(this.root, 'ath');
		return fs.existsSync(local) ? local : 'ath';
	}

	get results(): string {
		return path.join(this.root, 'results');
	}

	rel(p: string): string {
		return path.relative(this.root, p);
	}

	run(args: string[], token?: vscode.CancellationToken): Promise<Result> {
		this.output.appendLine(`$ ath ${args.join(' ')}`);
		return new Promise(resolve => {
			let child: ChildProcess | undefined;
			child = execFile(this.command, args, { cwd: this.root, maxBuffer: 64 << 20,
				env: { ...process.env, ATH_ROOT: this.root } },
			(err, stdout, stderr) => {
				const code = err ? (typeof (err as any).code === 'number' ? (err as any).code : 1) : 0;
				if (stderr.trim()) {
					this.output.appendLine(stderr.trimEnd());
				}
				resolve({ code, stdout, stderr });
			});
			token?.onCancellationRequested(() => child?.kill('SIGINT'));
		});
	}

	async json<T = any>(args: string[], token?: vscode.CancellationToken): Promise<T> {
		const r = await this.run(['--json', ...args], token);
		try {
			const d = parseJson(r.stdout);
			if (d && typeof d === 'object' && 'error' in d && Object.keys(d).length === 1) {
				throw new Error(d.error);
			}
			return d as T;
		} catch (e) {
			if (e instanceof SyntaxError) {
				throw new Error((r.stderr || r.stdout).trim().split('\n').pop() || `ath ${args[0]} failed`);
			}
			throw e;
		}
	}

	// Text output shown in the output channel; a failure is raised with its last line.
	async text(args: string[], title: string, show = false): Promise<Result> {
		const r = await vscode.window.withProgress(
			{ location: vscode.ProgressLocation.Notification, title, cancellable: true },
			(_p, token) => this.run(args, token));
		if (r.stdout.trim()) {
			this.output.appendLine(r.stdout.trimEnd());
		}
		if (show) {
			this.output.show(true);
		}
		return r;
	}

	terminal(args: string[], name = 'ath'): void {
		if (!this.term || this.term.exitStatus !== undefined || this.term.name !== name) {
			this.term = vscode.window.terminals.find(t => t.name === name && t.exitStatus === undefined)
				?? vscode.window.createTerminal({ name, cwd: this.root, env: { ATH_ROOT: this.root },
					iconPath: new vscode.ThemeIcon('pulse') });
		}
		this.term.show();
		this.term.sendText([this.command, ...args].map(quote).join(' '));
	}
}

function quote(s: string): string {
	return /^[\w@%+=:,./-]+$/.test(s) ? s : `'${s.replace(/'/g, `'\\''`)}'`;
}

// The Problems and Studies views.

import * as fs from 'fs';
import * as path from 'path';
import * as vscode from 'vscode';
import { Ath } from './ath';
import { fmtNum } from './model';

export interface Param {
	name: string;
	default: unknown;
	unit: string;
	kind: string;
	doc: string;
	block: string | null;
}

export interface Variant {
	variant: string;
	file: string;
	base_commit: string;
	base_changed: number;
	own_changes: number;
}

export interface ProblemInfo {
	name: string;
	title: string;
	pgen: string;
	params: Record<string, Param>;
	variants: Variant[];
	history: string[];
	uov: string[];
}

// One `ath info` and one `ath variant ls` per problem, until something under it changes.
export class Problems {
	private cache = new Map<string, Promise<ProblemInfo>>();
	private emitter = new vscode.EventEmitter<void>();
	readonly onDidChange = this.emitter.event;

	constructor(private ath: Ath) {}

	names(): string[] {
		try {
			return fs.readdirSync(path.join(this.ath.root, 'problems'))
				.filter(n => fs.existsSync(path.join(this.ath.root, 'problems', n, 'problem.toml'))).sort();
		} catch {
			return [];
		}
	}

	invalidate(): void {
		this.cache.clear();
		this.emitter.fire();
	}

	get(name: string): Promise<ProblemInfo> {
		let p = this.cache.get(name);
		if (!p) {
			p = this.load(name);
			this.cache.set(name, p);
			p.catch(() => this.cache.delete(name));
		}
		return p;
	}

	private async load(name: string): Promise<ProblemInfo> {
		const [info, vars] = await Promise.all([
			this.ath.json(['info', name]),
			this.ath.json(['variant', 'ls', name]).catch(() => ({ variants: [] })),
		]);
		const toml = fs.readFileSync(path.join(this.ath.root, 'problems', name, 'problem.toml'), 'utf8');
		const title = /^title\s*=\s*"([^"]*)"/m.exec(toml)?.[1] ?? name;
		const pgen = /^pgen\s*=\s*"([^"]*)"/m.exec(toml)?.[1] ?? name;
		return { name, title, pgen, params: info.params ?? {}, variants: vars.variants ?? [],
			history: info.history ?? [], uov: info.uov ?? [] };
	}
}

type PNode =
	| { t: 'problem'; name: string }
	| { t: 'kind'; problem: string; kind: string; params: Param[] }
	| { t: 'param'; problem: string; param: Param }
	| { t: 'variants'; problem: string; variants: Variant[] }
	| { t: 'variant'; problem: string; variant: Variant }
	| { t: 'files'; problem: string; files: string[] }
	| { t: 'file'; file: string };

const KIND_ICON: Record<string, string> = { physical: 'symbol-constant', numerical: 'symbol-numeric',
	run: 'watch', build: 'tools' };

export class ProblemsTree implements vscode.TreeDataProvider<PNode> {
	private emitter = new vscode.EventEmitter<PNode | undefined>();
	readonly onDidChangeTreeData = this.emitter.event;

	constructor(private ath: Ath, private problems: Problems) {
		problems.onDidChange(() => this.emitter.fire(undefined));
	}

	async getChildren(node?: PNode): Promise<PNode[]> {
		if (!node) {
			return this.problems.names().map(name => ({ t: 'problem', name }));
		}
		switch (node.t) {
			case 'problem': {
				const info = await this.problems.get(node.name).catch(e => {
					vscode.window.showErrorMessage(`ath info ${node.name}: ${e.message}`);
					return undefined;
				});
				if (!info) {
					return [];
				}
				const out: PNode[] = [];
				for (const kind of ['physical', 'numerical', 'run', 'build']) {
					const params = Object.values(info.params).filter(p => p.kind === kind);
					if (params.length) {
						out.push({ t: 'kind', problem: node.name, kind, params });
					}
				}
				if (info.variants.length) {
					out.push({ t: 'variants', problem: node.name, variants: info.variants });
				}
				const dir = path.join(this.ath.root, 'problems', node.name);
				const files = ['problem.toml', 'model.py', 'theory.py', 'athinput.template', 'theory.ipynb',
					'variants.toml'].map(f => path.join(dir, f)).filter(f => fs.existsSync(f));
				files.push(path.join(this.ath.root, 'src', 'pgen', `${info.pgen}.cpp`));
				out.push({ t: 'files', problem: node.name, files });
				return out;
			}
			case 'kind': return node.params.map(param => ({ t: 'param', problem: node.problem, param }));
			case 'variants': return node.variants.map(variant => ({ t: 'variant', problem: node.problem, variant }));
			case 'files': return node.files.map(file => ({ t: 'file', file }));
			default: return [];
		}
	}

	async resolveTreeItem(item: vscode.TreeItem, node: PNode): Promise<vscode.TreeItem> {
		if (node.t === 'problem') {
			const info = await this.problems.get(node.name).catch(() => undefined);
			item.tooltip = info ? `${info.title}\ngenerator src/pgen/${info.pgen}.cpp` : node.name;
		}
		return item;
	}

	getTreeItem(node: PNode): vscode.TreeItem {
		const Collapsed = vscode.TreeItemCollapsibleState.Collapsed;
		const None = vscode.TreeItemCollapsibleState.None;
		switch (node.t) {
			case 'problem': {
				const it = new vscode.TreeItem(node.name, Collapsed);
				it.id = `problem:${node.name}`;
				it.iconPath = new vscode.ThemeIcon('symbol-class');
				it.contextValue = 'problem';
				return it;
			}
			case 'kind': {
				const it = new vscode.TreeItem(node.kind, Collapsed);
				it.id = `kind:${node.problem}:${node.kind}`;
				it.description = `${node.params.length}`;
				it.iconPath = new vscode.ThemeIcon(KIND_ICON[node.kind] ?? 'symbol-field');
				it.tooltip = {
					physical: 'the model being simulated',
					numerical: 'must not change the answer; ath verify scans these for a plateau',
					run: 'how long, how often to write',
					build: 'configure flags: a different binary',
				}[node.kind];
				return it;
			}
			case 'param': {
				const p = node.param;
				const it = new vscode.TreeItem(p.name, None);
				it.description = `${fmtNum(p.default)}${p.unit ? ' ' + p.unit : ''}`;
				it.tooltip = new vscode.MarkdownString(`**${p.name}** = \`${fmtNum(p.default)}\` ${p.unit}\n\n${p.doc}`
					+ (p.block ? `\n\nwritten to \`<${p.block}>\`` : ''));
				it.contextValue = 'param';
				it.command = { command: 'ath.runProblem', title: 'Run…', arguments: [{ problem: node.problem, focus: p.name }] };
				return it;
			}
			case 'variants': {
				const it = new vscode.TreeItem('variants', Collapsed);
				it.id = `variants:${node.problem}`;
				it.description = `${node.variants.length}`;
				it.iconPath = new vscode.ThemeIcon('git-branch');
				it.contextValue = 'problem.variants';
				return it;
			}
			case 'variant': {
				const v = node.variant;
				const it = new vscode.TreeItem(v.variant, None);
				it.description = `${v.file}.cpp · ${v.own_changes} own lines`
					+ (v.base_changed ? ` · base moved ${v.base_changed}` : '');
				it.iconPath = new vscode.ThemeIcon('git-branch',
					v.base_changed ? new vscode.ThemeColor('charts.yellow') : undefined);
				it.tooltip = v.base_changed
					? `The base generator changed by ${v.base_changed} lines since ${v.base_commit}: ath variant sync`
					: `In step with the base generator (${v.base_commit})`;
				it.contextValue = 'problem.variant';
				it.command = { command: 'ath.openFile', title: 'Open',
					arguments: [path.join(this.ath.root, 'src', 'pgen', `${v.file}.cpp`)] };
				return it;
			}
			case 'files': {
				const it = new vscode.TreeItem('files', Collapsed);
				it.id = `files:${node.problem}`;
				it.iconPath = new vscode.ThemeIcon('files');
				return it;
			}
			case 'file': {
				const it = new vscode.TreeItem(path.basename(node.file), None);
				it.resourceUri = vscode.Uri.file(node.file);
				it.command = { command: 'ath.openFile', title: 'Open', arguments: [node.file] };
				return it;
			}
		}
	}
}

type SNode = { t: 'study'; slug: string; kind: string; status: string; title: string; dir: string }
	| { t: 'entry'; path: string; dir: boolean };

export class StudiesTree implements vscode.TreeDataProvider<SNode> {
	private emitter = new vscode.EventEmitter<SNode | undefined>();
	readonly onDidChangeTreeData = this.emitter.event;

	constructor(private ath: Ath) {}

	refresh(): void {
		this.emitter.fire(undefined);
	}

	async getChildren(node?: SNode): Promise<SNode[]> {
		const base = path.join(this.ath.root, 'materials', 'studies');
		if (!node) {
			let names: string[] = [];
			try {
				names = fs.readdirSync(base).filter(n => fs.existsSync(path.join(base, n, 'study.toml'))).sort().reverse();
			} catch {
				return [];
			}
			return names.map(slug => {
				const toml = fs.readFileSync(path.join(base, slug, 'study.toml'), 'utf8');
				const get = (k: string) => new RegExp(`^${k}\\s*=\\s*"([^"]*)"`, 'm').exec(toml)?.[1] ?? '';
				return { t: 'study', slug, kind: get('kind'), status: get('status'), title: get('title'), dir: path.join(base, slug) };
			});
		}
		const dir = node.t === 'study' ? node.dir : node.path;
		try {
			return fs.readdirSync(dir, { withFileTypes: true })
				.filter(e => !e.name.startsWith('.'))
				.sort((a, b) => Number(b.isDirectory()) - Number(a.isDirectory()) || a.name.localeCompare(b.name))
				.map(e => ({ t: 'entry', path: path.join(dir, e.name), dir: e.isDirectory() }));
		} catch {
			return [];
		}
	}

	getTreeItem(node: SNode): vscode.TreeItem {
		if (node.t === 'study') {
			const it = new vscode.TreeItem(node.slug, vscode.TreeItemCollapsibleState.Collapsed);
			it.id = `study:${node.slug}`;
			it.description = `${node.kind} · ${node.status}`;
			it.tooltip = node.title;
			it.iconPath = new vscode.ThemeIcon(node.status === 'done' || node.status === 'sent' ? 'folder-library' : 'folder-active');
			it.contextValue = 'study';
			it.resourceUri = vscode.Uri.file(node.dir);
			return it;
		}
		const it = new vscode.TreeItem(path.basename(node.path),
			node.dir ? vscode.TreeItemCollapsibleState.Collapsed : vscode.TreeItemCollapsibleState.None);
		it.resourceUri = vscode.Uri.file(node.path);
		if (!node.dir) {
			it.command = { command: 'ath.openFile', title: 'Open', arguments: [node.path] };
		}
		return it;
	}
}

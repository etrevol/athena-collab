// athinput files: outline, folding, hover, completion, go to definition and diagnostics.
// What a key means comes from `ath keys` (the generator, the problem, and athenapp or a scan
// of the source); what is wrong with a file comes from `ath lint`.

import * as fs from 'fs';
import * as path from 'path';
import * as vscode from 'vscode';
import { Ath } from './ath';
import { parseJson } from './model';
import { Problems } from './problemsTree';

const BLOCK = /^\s*<([^>]+)>/;
const ENTRY = /^(\s*)([A-Za-z0-9_\-]+)(\s*=\s*)([^#]*?)\s*(#.*)?$/;

interface Entry {
	key: string;
	line: number;
	keyRange: vscode.Range;
	value: string;
	valueRange: vscode.Range;
}

interface Block {
	name: string;
	line: number;
	end: number;
	entries: Entry[];
}

export interface KeyInfo {
	type: string | null;
	default: unknown;
	required: boolean;
	read_at: string[];
	origin: string;
	doc?: string | null;
	unit?: string;
	kind?: string;
	param?: string;
	param_default?: unknown;
	legal?: string[] | null;
	template?: string;
}

interface Dict {
	source: string;
	problem: string | null;
	blocks: Record<string, Record<string, KeyInfo>>;
}

export function parse(doc: vscode.TextDocument): Block[] {
	const blocks: Block[] = [];
	for (let i = 0; i < doc.lineCount; i++) {
		const text = doc.lineAt(i).text;
		if (text.trimStart().startsWith('#')) {
			continue;
		}
		const b = BLOCK.exec(text);
		if (b) {
			if (blocks.length) {
				blocks[blocks.length - 1].end = i - 1;
			}
			blocks.push({ name: b[1].trim(), line: i, end: doc.lineCount - 1, entries: [] });
			continue;
		}
		const e = ENTRY.exec(text);
		if (e && blocks.length) {
			const k0 = e[1].length;
			const v0 = k0 + e[2].length + e[3].length;
			blocks[blocks.length - 1].entries.push({
				key: e[2], line: i, value: e[4],
				keyRange: new vscode.Range(i, k0, i, k0 + e[2].length),
				valueRange: new vscode.Range(i, v0, i, v0 + e[4].length),
			});
		}
	}
	return blocks;
}

function blockAt(blocks: Block[], line: number): Block | undefined {
	return blocks.filter(b => b.line <= line).pop();
}

class Keys {
	private cache = new Map<string, Promise<Dict>>();

	constructor(private ath: Ath) {}

	get(problem: string | undefined): Promise<Dict> {
		const k = problem ?? '';
		let p = this.cache.get(k);
		if (!p) {
			p = this.ath.json<{ keys: Dict }>(['keys', ...(problem ? ['-p', problem] : [])]).then(d => d.keys);
			this.cache.set(k, p);
			p.catch(() => this.cache.delete(k));
		}
		return p;
	}

	invalidate(): void {
		this.cache.clear();
	}
}

export class AthinputSupport implements vscode.Disposable,
	vscode.DocumentSymbolProvider, vscode.FoldingRangeProvider, vscode.HoverProvider,
	vscode.CompletionItemProvider, vscode.DefinitionProvider {

	private keys: Keys;
	private diagnostics = vscode.languages.createDiagnosticCollection('ath');
	private lintProblem = new Map<string, string>();
	private timers = new Map<string, NodeJS.Timeout>();
	private disposables: vscode.Disposable[] = [];

	constructor(private ath: Ath, private problems: Problems) {
		this.keys = new Keys(ath);
		const sel: vscode.DocumentSelector = { language: 'athinput' };
		this.disposables.push(
			this.diagnostics,
			vscode.languages.registerDocumentSymbolProvider(sel, this),
			vscode.languages.registerFoldingRangeProvider(sel, this),
			vscode.languages.registerHoverProvider(sel, this),
			vscode.languages.registerCompletionItemProvider(sel, this, '<', '='),
			vscode.languages.registerDefinitionProvider(sel, this),
			vscode.workspace.onDidOpenTextDocument(d => this.lintSoon(d, 0)),
			vscode.workspace.onDidSaveTextDocument(d => this.lintSoon(d, 0)),
			vscode.workspace.onDidCloseTextDocument(d => this.diagnostics.delete(d.uri)),
		);
		vscode.workspace.textDocuments.forEach(d => this.lintSoon(d, 500));
	}

	dispose(): void {
		this.disposables.forEach(d => d.dispose());
	}

	invalidate(): void {
		this.keys.invalidate();
	}

	// problems/<p>/athinput.template, a run's own input, or what lint found from the file
	problemOf(doc: vscode.TextDocument): string | undefined {
		const rel = path.relative(path.join(this.ath.root, 'problems'), doc.uri.fsPath);
		if (!rel.startsWith('..') && rel.includes(path.sep)) {
			return rel.split(path.sep)[0];
		}
		let dir = path.dirname(doc.uri.fsPath);
		for (let i = 0; i < 3; i++) {
			try {
				const spec = parseJson(fs.readFileSync(path.join(dir, 'run.json'), 'utf8'));
				return spec.variant ? `${spec.problem}:${spec.variant}` : spec.problem;
			} catch {
				dir = path.dirname(dir);
			}
		}
		return this.lintProblem.get(doc.uri.toString());
	}

	private dict(doc: vscode.TextDocument): Promise<Dict | undefined> {
		return this.keys.get(this.problemOf(doc)).catch(() => undefined);
	}

	// -- diagnostics -------------------------------------------------------------------

	lintSoon(doc: vscode.TextDocument, delay: number): void {
		if (doc.languageId !== 'athinput' || doc.uri.scheme !== 'file'
			|| !vscode.workspace.getConfiguration('ath').get<boolean>('lint.enabled', true)) {
			return;
		}
		const key = doc.uri.toString();
		clearTimeout(this.timers.get(key));
		this.timers.set(key, setTimeout(() => this.lint(doc), delay));
	}

	async lint(doc: vscode.TextDocument): Promise<number> {
		const problem = this.problemOf(doc);
		let res: any;
		try {
			res = (await this.ath.json(['lint', doc.uri.fsPath, ...(problem ? ['-p', problem] : [])])).lint;
		} catch (e: any) {
			this.ath.output.appendLine(`lint ${doc.uri.fsPath}: ${e.message}`);
			return -1;
		}
		if (res.problem) {
			this.lintProblem.set(doc.uri.toString(), res.problem);
		}
		const blocks = parse(doc);
		const diags = (res.findings ?? []).map((f: any) => {
			const line = Math.max(0, (f.line ?? 1) - 1);
			const entry = blocks.flatMap(b => b.entries).find(e => e.line === line);
			const range = entry ? entry.keyRange.union(entry.valueRange) : doc.lineAt(Math.min(line, doc.lineCount - 1)).range;
			const sev = f.severity === 'error' ? vscode.DiagnosticSeverity.Error
				: f.severity === 'warning' ? vscode.DiagnosticSeverity.Warning : vscode.DiagnosticSeverity.Information;
			const d = new vscode.Diagnostic(range, f.message, sev);
			d.source = 'ath lint';
			d.code = f.code;
			return d;
		});
		if (!res.problem) {
			diags.push(Object.assign(new vscode.Diagnostic(new vscode.Range(0, 0, 0, 0),
				'No problem generator found for this file: only core keys are checked. Add '
				+ '`configure = --prob=<name>` under <comment>, or <job>/problem_id.',
			vscode.DiagnosticSeverity.Hint), { source: 'ath lint' }));
		}
		this.diagnostics.set(doc.uri, diags);
		return diags.length;
	}

	// -- structure -----------------------------------------------------------------------

	provideDocumentSymbols(doc: vscode.TextDocument): vscode.DocumentSymbol[] {
		return parse(doc).map(b => {
			const full = new vscode.Range(b.line, 0, b.end, doc.lineAt(b.end).text.length);
			const sym = new vscode.DocumentSymbol(`<${b.name}>`, '', vscode.SymbolKind.Namespace, full,
				doc.lineAt(b.line).range);
			sym.children = b.entries.map(e => new vscode.DocumentSymbol(e.key, e.value,
				vscode.SymbolKind.Property, doc.lineAt(e.line).range, e.keyRange));
			return sym;
		});
	}

	provideFoldingRanges(doc: vscode.TextDocument): vscode.FoldingRange[] {
		return parse(doc).map(b => {
			let end = b.end;
			while (end > b.line && !doc.lineAt(end).text.trim()) {
				end--;
			}
			return new vscode.FoldingRange(b.line, end);
		}).filter(r => r.end > r.start);
	}

	// -- meaning ---------------------------------------------------------------------------

	private link(where: string): string {
		const m = /^(.*):(\d+)$/.exec(where);
		if (!m) {
			return where;
		}
		const uri = vscode.Uri.file(path.join(this.ath.root, m[1])).with({ fragment: `L${m[2]}` });
		return `[${m[1]}:${m[2]}](${uri.toString()})`;
	}

	describe(block: string, key: string, k: KeyInfo | undefined): vscode.MarkdownString {
		const md = new vscode.MarkdownString(undefined, true);
		md.isTrusted = true;
		if (!k) {
			md.appendMarkdown(`**&lt;${block}&gt;/${key}**\n\nNothing in this tree reads this key: Athena++ stores it and ignores it.`);
			return md;
		}
		const tags = [k.type, k.required ? 'required' : undefined, k.origin].filter(Boolean).join(' · ');
		md.appendMarkdown(`**&lt;${block}&gt;/${key}**  ${tags ? `\`${tags}\`` : ''}\n\n`);
		if (k.doc) {
			md.appendMarkdown(`${k.doc}\n\n`);
		}
		if (k.param) {
			md.appendMarkdown(`ath parameter **${k.param}** (${k.kind}), default \`${k.param_default}\``
				+ `${k.unit ? ' ' + k.unit : ''}\n\n`);
		} else if (k.template && k.template !== key) {
			md.appendMarkdown(`rendered from \`{${k.template}}\`\n\n`);
		}
		if (k.default !== null && k.default !== undefined) {
			md.appendMarkdown(`C++ default \`${k.default}\`${k.required ? ' (required at other sites)' : ''}\n\n`);
		}
		if (k.legal?.length) {
			md.appendMarkdown(`one of: ${k.legal.map(v => `\`${v}\``).join(', ')}\n\n`);
		}
		if (k.read_at.length) {
			const shown = k.read_at.slice(0, 6).map(w => this.link(w)).join('  \n');
			md.appendMarkdown(`read at  \n${shown}${k.read_at.length > 6 ? `  \n… ${k.read_at.length - 6} more (F12)` : ''}`);
		}
		return md;
	}

	async provideHover(doc: vscode.TextDocument, pos: vscode.Position): Promise<vscode.Hover | undefined> {
		const blocks = parse(doc);
		const b = blockAt(blocks, pos.line);
		const dict = await this.dict(doc);
		if (!b || !dict) {
			return undefined;
		}
		if (b.line === pos.line) {
			const known = Object.keys(dict.blocks[b.name] ?? {});
			const set = new Set(b.entries.map(e => e.key));
			const md = new vscode.MarkdownString(`**&lt;${b.name}&gt;**: ${b.entries.length} keys set, `
				+ `${known.length} known in this tree` + (dict.problem ? ` for ${dict.problem}` : '')
				+ (known.length ? `\n\nnot set here: ${known.filter(k => !set.has(k)).slice(0, 30).map(k => `\`${k}\``).join(' ')}` : ''));
			return new vscode.Hover(md, doc.lineAt(pos.line).range);
		}
		const e = b.entries.find(x => x.line === pos.line);
		if (!e) {
			return undefined;
		}
		const ph = doc.getWordRangeAtPosition(pos, /\{\w+\}/);
		if (ph && dict.problem) {
			const name = doc.getText(ph).slice(1, -1);
			const info = await this.problems.get(dict.problem.split(':')[0]).catch(() => undefined);
			const p = info?.params[name];
			const md = new vscode.MarkdownString(p
				? `**{${name}}**: ath parameter (${p.kind}), default \`${p.default}\`${p.unit ? ' ' + p.unit : ''}\n\n${p.doc}`
				: `**{${name}}**: computed by \`model.inputs\` from the parameters`);
			return new vscode.Hover(md, ph);
		}
		if (e.keyRange.contains(pos) || e.valueRange.contains(pos)) {
			return new vscode.Hover(this.describe(b.name, e.key, dict.blocks[b.name]?.[e.key]), e.keyRange);
		}
		return undefined;
	}

	async provideCompletionItems(doc: vscode.TextDocument, pos: vscode.Position): Promise<vscode.CompletionItem[]> {
		const dict = await this.dict(doc);
		if (!dict) {
			return [];
		}
		const before = doc.lineAt(pos.line).text.slice(0, pos.character);
		const blocks = parse(doc);
		if (/^\s*<[\w]*$/.test(before)) {
			const lt = before.lastIndexOf('<');
			const range = new vscode.Range(pos.line, lt, pos.line, doc.lineAt(pos.line).text.length);
			return Object.keys(dict.blocks).sort().map(name => {
				const it = new vscode.CompletionItem(`<${name}>`, vscode.CompletionItemKind.Module);
				it.range = range;
				it.detail = `${Object.keys(dict.blocks[name]).length} keys`;
				return it;
			});
		}
		const b = blockAt(blocks, pos.line);
		if (!b) {
			return [];
		}
		const eq = /^\s*([A-Za-z0-9_\-]+)\s*=\s*(\S*)$/.exec(before);
		if (eq) {
			const k = dict.blocks[b.name]?.[eq[1]];
			const values = k?.legal?.length ? k.legal : k?.type === 'Boolean' ? ['true', 'false'] : [];
			return values.map(v => new vscode.CompletionItem(String(v), vscode.CompletionItemKind.EnumMember));
		}
		if (!/^\s*[A-Za-z0-9_\-]*$/.test(before)) {
			return [];
		}
		const set = new Set(b.entries.filter(e => e.line !== pos.line).map(e => e.key));
		const rank = (k: KeyInfo) => (k.param ? 0 : k.origin.includes('generator') ? 1 : k.required ? 2 : 3);
		return Object.entries(dict.blocks[b.name] ?? {}).filter(([name]) => !set.has(name)).map(([name, k]) => {
			const it = new vscode.CompletionItem(name, vscode.CompletionItemKind.Property);
			const def = k.param_default ?? k.default;
			it.insertText = new vscode.SnippetString(`${name} = \${1:${def ?? ''}}`);
			it.detail = [k.type, k.required ? 'required' : def !== undefined && def !== null ? `default ${def}` : '', k.origin]
				.filter(Boolean).join(' · ');
			it.documentation = this.describe(b.name, name, k);
			it.sortText = `${rank(k)}${name}`;
			return it;
		});
	}

	async provideDefinition(doc: vscode.TextDocument, pos: vscode.Position): Promise<vscode.Location[]> {
		const b = blockAt(parse(doc), pos.line);
		const e = b?.entries.find(x => x.keyRange.contains(pos));
		const dict = await this.dict(doc);
		const k = b && e && dict?.blocks[b.name]?.[e.key];
		if (!k) {
			return [];
		}
		const locs = k.read_at.map(w => /^(.*):(\d+)$/.exec(w)).filter((m): m is RegExpExecArray => !!m)
			.map(m => new vscode.Location(vscode.Uri.file(path.join(this.ath.root, m[1])), new vscode.Position(+m[2] - 1, 0)));
		const pgen = locs.filter(l => l.uri.fsPath.includes(`${path.sep}pgen${path.sep}`));
		return pgen.length ? [...pgen, ...locs.filter(l => !pgen.includes(l))] : locs;
	}
}

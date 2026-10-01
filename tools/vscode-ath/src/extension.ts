import * as vscode from 'vscode';
import { Ath } from './ath';
import { AthinputSupport } from './athinput';
import { Commands } from './commands';
import { Dashboards } from './dashboard';
import { Monitor } from './monitor';
import { Problems, ProblemsTree, StudiesTree } from './problemsTree';
import { RunsTree } from './runsTree';

export function activate(ctx: vscode.ExtensionContext): void {
	const ath = Ath.find();
	vscode.commands.executeCommand('setContext', 'ath.ready', !!ath);
	if (!ath) {
		return;
	}
	const monitor = new Monitor(ath);
	const problems = new Problems(ath);
	const athinput = new AthinputSupport(ath, problems);
	const dashboards = new Dashboards(ctx, ath, monitor);
	const views = { problems: new ProblemsTree(ath, problems), studies: new StudiesTree(ath) };
	ctx.subscriptions.push(ath.output, monitor, athinput,
		vscode.window.createTreeView('ath.runs', { treeDataProvider: new RunsTree(monitor), showCollapseAll: true }),
		vscode.window.createTreeView('ath.problems', { treeDataProvider: views.problems, showCollapseAll: true }),
		vscode.window.createTreeView('ath.studies', { treeDataProvider: views.studies }));

	// what `ath info` and `ath keys` report changes with the generators and problem files
	const sources = vscode.workspace.createFileSystemWatcher(
		new vscode.RelativePattern(vscode.Uri.file(ath.root), '{src/pgen/*.cpp,problems/*/*}'));
	const stale = () => {
		problems.invalidate();
		athinput.invalidate();
	};
	ctx.subscriptions.push(sources, sources.onDidChange(stale), sources.onDidCreate(stale), sources.onDidDelete(stale));

	new Commands(ctx, ath, monitor, dashboards, problems, athinput, views).register();
	// what the forms and hovers need, fetched once in the background
	setTimeout(() => problems.names().forEach(n => problems.get(n).catch(() => undefined)), 1500);
}

export function deactivate(): void {
	// every disposable is registered with the context
}

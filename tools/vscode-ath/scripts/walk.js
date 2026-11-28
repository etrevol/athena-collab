// Walks the extension in a real VS Code window, a screenshot per step, into walk/.
//
//     npm run walk            (needs a display: WSLg or X)
//
// VS Code is downloaded once into .vscode-test/; the user data is thrown away, so the
// walk never touches the user's own VS Code. Nothing in the tree is saved.

const { _electron } = require('playwright-core');
const { downloadAndUnzipVSCode } = require('@vscode/test-electron');
const fs = require('fs');
const os = require('os');
const path = require('path');

const EXT = path.resolve(__dirname, '..');
const ROOT = path.resolve(EXT, '..', '..');
const OUT = path.join(EXT, 'walk');
// --installed walks the packaged athena-workbench.vsix, as someone who was sent it would
const INSTALLED = process.argv.includes('--installed');
const ONLY = process.argv.slice(2).filter(a => !a.startsWith('--'));

const sleep = ms => new Promise(r => setTimeout(r, ms));

async function main() {
	fs.rmSync(OUT, { recursive: true, force: true });
	fs.mkdirSync(OUT, { recursive: true });
	const exe = await downloadAndUnzipVSCode({ version: 'stable', cachePath: path.join(EXT, '.vscode-test') });
	const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ath-walk-'));
	// an input with a typo, to show the diagnostics; results/ is git-ignored, so it opens at launch
	const lintDir = path.join(ROOT, 'results', 'samples', 'lint-demo');
	const lintFile = path.join(lintDir, 'athinput.acc_disk_visc');
	fs.mkdirSync(lintDir, { recursive: true });
	fs.writeFileSync(lintFile, fs.readFileSync(path.join(ROOT, 'inputs', 'hydro', 'athinput.acc_disk_visc'), 'utf8')
		.replace(/^(alpha\s*=.*)$/m, '$1\nalhpa    = 0.01       # a typo'));
	if (INSTALLED) {
		const cli = path.join(path.dirname(exe), 'bin', 'code');
		require('child_process').execFileSync(cli, [`--extensions-dir=${tmp}/ext`, `--user-data-dir=${tmp}/data`,
			'--install-extension', path.join(EXT, 'athena-workbench.vsix')],
			{ stdio: 'inherit', timeout: 120000, env: { ...process.env, DONT_PROMPT_WSL_INSTALL: '1' } });
	}
	// modal dialogs inside the window, where the script can click them (Linux shows native ones)
	fs.mkdirSync(`${tmp}/data/User`, { recursive: true });
	fs.writeFileSync(`${tmp}/data/User/settings.json`, JSON.stringify({ 'window.dialogStyle': 'custom' }));
	const app = await _electron.launch({
		executablePath: exe,
		args: [ROOT, ...(ONLY.length === 0 || ONLY.includes('lint') ? [lintFile] : []), ...(INSTALLED ? [] : [`--extensionDevelopmentPath=${EXT}`]), `--user-data-dir=${tmp}/data`,
			`--extensions-dir=${tmp}/ext`, '--disable-workspace-trust', '--skip-welcome',
			'--skip-release-notes', '--disable-gpu', '--no-sandbox'],
		env: { ...process.env, ATH_ROOT: ROOT },
	});
	const win = await app.firstWindow();
	await sleep(1500);
	await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().forEach(w => w.setSize(1600, 1000)));
	let n = 0;
	const shot = async name => {
		n += 1;
		const f = path.join(OUT, `${String(n).padStart(2, '0')}-${name}.png`);
		await win.screenshot({ path: f });
		console.log('shot', path.basename(f));
	};
	const step = async (name, fn) => {
		if (ONLY.length && !ONLY.includes(name)) {
			return;
		}
		try {
			await fn();
		} catch (e) {
			console.log('STEP FAILED', name, String(e).split('\n')[0]);
			await shot(`${name}-failed`).catch(() => undefined);
		}
	};
	// a web view keeps the keyboard; an empty spot of the status bar hands it back
	const unfocus = async () => {
		await win.locator('.part.statusbar').click({ position: { x: 760, y: 10 } }).catch(() => undefined);
		await sleep(300);
	};
	const palette = async text => {
		await unfocus();
		await win.keyboard.press('F1');
		await sleep(400);
		await win.keyboard.type(text, { delay: 15 });
		await sleep(700);
		await win.keyboard.press('Enter');
	};
	const dashboardFrame = async () => {
		for (let i = 0; i < 20; i++) {
			for (const f of win.frames()) {
				if (await f.$('#app').catch(() => null)) {
					return f;
				}
			}
			await sleep(300);
		}
		throw new Error('no dashboard frame');
	};
	const row = text => win.locator(`.monaco-list-row:has-text("${text}")`).first();
	const athena = async () => {
		if (!(await win.locator('.pane-header:has-text("Problems")').first().isVisible().catch(() => false))) {
			await win.locator('.activitybar a[aria-label^="Athena++"], .activitybar li[aria-label^="Athena++"]').first().click();
			await sleep(2000);
		}
	};

	await sleep(7000);
	await unfocus();
	await win.keyboard.press('Control+Alt+B');              // the secondary side bar (chat) out of the way
	await sleep(800);
	await step('start', async () => shot('start'));
	await step('runs', async () => {
		await win.locator('.activitybar a[aria-label^="Athena++"], .activitybar li[aria-label^="Athena++"]').first().click();
		await sleep(2500);
		await shot('runs-view');
	});
	await step('dashboard', async () => {
		await athena();
		await row('viscous').click();
		await sleep(5000);
		await shot('run-dashboard');
		const f = await dashboardFrame();
		await f.evaluate(() => window.scrollTo(0, 700));
		await sleep(800);
		await shot('run-dashboard-health');
		await f.evaluate(() => window.scrollTo(0, 1500));
		await sleep(800);
		await shot('run-dashboard-figures');
	});
	await step('torus3d', async () => {
		await athena();
		await win.locator('.monaco-list-row:has-text("pp_torus3d · ok")').first().click();
		await sleep(5000);
		const f = await dashboardFrame();
		await f.evaluate(() => window.scrollTo(0, 1600));
		await sleep(1500);
		await shot('torus3d-dashboard');
	});
	await step('rendering', async () => {
		// a movie drawn from the terminal shows up under Runs -> Rendering, with Stop
		const child = require('child_process').spawn(path.join(ROOT, 'ath'), ['vis', 'seed-ppi-m1-atm', 'map', '-f', 'rho',
			'--norm', 'azimuthal', '--movie', '--out', path.join(os.tmpdir(), 'ath-walk-movie.mp4')],
		{ cwd: ROOT, env: { ...process.env, ATH_ROOT: ROOT }, stdio: 'ignore' });
		await athena();
		await sleep(7000);
		await shot('rendering');
		await win.locator('.monaco-list-row:has-text("map movie")').first().click({ button: 'right' });
		await sleep(800);
		await shot('rendering-menu');
		await win.locator('.action-label:has-text("Stop Rendering")').first().click();
		await sleep(4000);
		await shot('rendering-stopped');
		child.kill();
	});
	await step('campaign', async () => {
		await athena();
		await row('alpha-scan').click();
		await sleep(4000);
		await shot('campaign-dashboard');
	});
	await step('verify', async () => {
		await athena();
		await row('acc_disk_visc quick').click();
		await sleep(4000);
		await shot('verification-dashboard');
	});
	await step('problems', async () => {
		await athena();
		await win.keyboard.press('Escape');
		const pane = win.locator('.pane:has(.pane-header:has-text("Problems"))');
		await pane.locator('.monaco-list-row:has-text("acc_disk_visc")').first().click();
		await sleep(2500);
		await pane.locator('.monaco-list-row:has-text("physical")').first().click();
		await sleep(1500);
		await shot('problems-view');
	});
	await step('runform', async () => {
		await palette('Athena: Run Problem');
		await sleep(2500);
		await shot('run-form-problem');
		await win.keyboard.press('Enter');                  // acc_disk_visc, the base problem
		await sleep(2500);
		await shot('run-form');
		await win.keyboard.type('alpha=0.01 orbits=0.3', { delay: 15 });
		await sleep(800);
		await shot('run-form-typed');
		await win.keyboard.press('Control+A');
		await win.keyboard.press('Backspace');
		await win.keyboard.type('Figures', { delay: 15 });          // a name filters; Start no longer leads
		await sleep(600);
		await shot('run-form-filtered');
		await win.keyboard.press('Enter');
		await sleep(2500);
		await shot('run-form-figures');
		await win.keyboard.press('Escape');
		await sleep(1200);
		await win.keyboard.press('Escape');
		await sleep(400);
		await win.keyboard.press('Escape');
	});
	await step('athinput', async () => {
		await win.keyboard.press('Control+P');
		await sleep(500);
		await win.keyboard.type('inputs/hydro/athinput.acc_disk_visc', { delay: 10 });
		await sleep(1200);
		await win.keyboard.press('Enter');
		await sleep(4000);
		await shot('athinput');
		await win.locator('.view-lines').getByText('cfl_number', { exact: true }).first().click();
		await palette('Show or Focus Hover');
		await sleep(3500);
		await shot('athinput-hover');
	});
	await step('completion', async () => {
		await win.locator('.view-lines').getByText('cfl_number', { exact: true }).first().click();
		await win.keyboard.press('End');
		await win.keyboard.press('Enter');
		await win.keyboard.type('dt_', { delay: 60 });
		await win.keyboard.press('Control+Space');
		await sleep(3000);
		await shot('athinput-completion');
		await win.keyboard.press('Escape');
		for (let i = 0; i < 6; i++) {
			await win.keyboard.press('Control+Z');
		}
	});
	await step('lint', async () => {
		await win.locator('.tab:has-text("athinput.acc_disk_visc")').first().click();
		await sleep(6000);
		await win.keyboard.press('Control+Shift+M');
		await sleep(1500);
		await shot('athinput-lint');
	});
	await step('statusbar', async () => {
		await win.locator('.statusbar-item:has-text("ath")').first().click();
		await sleep(1500);
		await shot('statusbar-active');
		await win.keyboard.press('Escape');
	});
	await step('run', async () => {
		await palette('Athena: Run Problem');
		await sleep(2500);
		await win.keyboard.press('Enter');                  // the problem
		await sleep(2500);
		await win.keyboard.type('orbits=0.3 frames=4', { delay: 15 });
		await sleep(600);
		await win.keyboard.press('Enter');                  // set
		await sleep(1500);
		await win.keyboard.press('Enter');                  // "Start" is the first item
		await sleep(9000);
		await shot('run-started');
		await sleep(30000);
		await shot('run-finished');
	});
	await step('explorer', async () => {
		await unfocus();
		await win.keyboard.press('Control+Shift+E');
		await sleep(1000);
		const ex = win.locator('.explorer-folders-view');
		await ex.locator('.monaco-list-row:has-text("results")').first().click();
		await sleep(600);
		await ex.locator('.monaco-list-row:has-text("samples")').first().click();
		await sleep(600);
		await ex.locator('.monaco-list-row:has-text("blast3d")').first().click({ button: 'right' });
		await sleep(1200);
		await shot('explorer-menu');
		await win.keyboard.press('Escape');
	});
	await step('drawfolder', async () => {
		await unfocus();
		await win.keyboard.press('Control+Shift+E');
		await sleep(1000);
		const ex = win.locator('.explorer-folders-view');
		for (const name of ['results', 'samples']) {
			const r = ex.locator(`.monaco-list-row:has-text("${name}")`).first();
			if ((await r.getAttribute('aria-expanded')) !== 'true') {
				await r.click();
				await sleep(600);
			}
		}
		await ex.locator('.monaco-list-row:has-text("fm_torus2d")').first().click({ button: 'right' });
		await sleep(1000);
		await win.locator('.action-label:has-text("Draw Figure")').first().click();
		const pick = async (text) => {
			await sleep(1200);
			if (text) {
				await win.keyboard.type(text, { delay: 20 });
				await sleep(500);
			}
			await win.keyboard.press('Enter');
		};
		await pick('cube');
		await pick('rho');
		await pick('surface');
		await pick('');                                   // the default camera
		await pick('');                                   // the last snapshot
		await sleep(800);
		await win.keyboard.type('--r 0,30', { delay: 20 });
		await win.keyboard.press('Enter');
		await sleep(25000);
		await shot('draw-folder-cube');
	});
	await step('visform', async () => {
		await palette('Athena: Draw Figure');
		await sleep(1500);
		await win.keyboard.type('seed-ppi-m1-atm', { delay: 15 });
		await sleep(600);
		await win.keyboard.press('Enter');
		const pick = async (text) => {
			await sleep(1200);
			if (text) {
				await win.keyboard.type(text, { delay: 20 });
				await sleep(500);
			}
			await win.keyboard.press('Enter');
		};
		await pick('map');
		await pick('');                                       // fields: the default set
		await pick('');                                       // the last snapshot
		await sleep(1500);
		await shot('vis-form');
		await win.keyboard.type('Style', { delay: 15 });
		await sleep(500);
		await win.keyboard.press('Enter');
		await sleep(2500);
		await shot('vis-form-style');
		await win.keyboard.press('Escape');
		await sleep(800);
		await win.keyboard.press('Escape');
	});
	await step('walkthrough', async () => {
		await palette('Welcome: Open Walkthrough');
		await sleep(1500);
		await win.keyboard.type('Athena', { delay: 20 });
		await sleep(800);
		await win.keyboard.press('Enter');
		await sleep(3000);
		await shot('walkthrough');
	});
	await step('details', async () => {
		await unfocus();
		await win.keyboard.press('Control+Shift+X');
		await sleep(1500);
		await win.keyboard.type('@installed Athena', { delay: 20 });
		await sleep(3000);
		await win.locator('.extensions-viewlet .monaco-list-row:has-text("Athena++ Workbench")').first().click();
		await sleep(5000);
		await shot('extension-details');
	});
	await app.close();
	// errors the extension host logged, for the record
	const logs = [];
	const walk = d => fs.readdirSync(d, { withFileTypes: true }).forEach(e => e.isDirectory()
		? walk(path.join(d, e.name)) : /exthost|athena/i.test(e.name) && logs.push(path.join(d, e.name)));
	walk(path.join(tmp, 'data', 'logs'));
	for (const f of logs) {
		const bad = fs.readFileSync(f, 'utf8').split('\n').filter(l => /error|athena-workbench|etrevol/i.test(l));
		if (bad.length) {
			console.log(`--- ${path.basename(f)}\n${bad.slice(-15).join('\n')}`);
		}
	}
	fs.rmSync(tmp, { recursive: true, force: true });
}

main().catch(e => {
	console.error(e);
	process.exit(1);
});

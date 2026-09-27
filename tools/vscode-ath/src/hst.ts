// Athena++ history files: named columns, restarts joined, thinned for drawing.

import * as fs from 'fs';

export interface History {
	columns: string[];
	data: number[][];              // one array per column
}

export function parseHst(text: string): History {
	let columns: string[] = [];
	const rows: number[][] = [];
	for (const line of text.split('\n')) {
		if (line.startsWith('#')) {
			const names = [...line.matchAll(/\[\d+\]=(\S+)/g)].map(m => m[1]);
			if (names.length) {
				columns = names;
			}
			continue;
		}
		const v = line.trim().split(/\s+/).map(Number);
		if (v.length !== columns.length || v.some(x => Number.isNaN(x))) {
			continue;
		}
		while (rows.length && rows[rows.length - 1][0] >= v[0]) {
			rows.pop();                // a restart rewrites the tail from its dump time
		}
		rows.push(v);
	}
	return { columns, data: columns.map((_, i) => rows.map(r => r[i])) };
}

export function readHst(file: string): History | undefined {
	try {
		return parseHst(fs.readFileSync(file, 'utf8'));
	} catch {
		return undefined;
	}
}

// Every k-th row, always keeping the last, so a chart never draws more than max points.
export function thin(h: History, max: number): History {
	const n = h.data[0]?.length ?? 0;
	if (n <= max) {
		return h;
	}
	const k = Math.ceil(n / max);
	const keep = (a: number[]) => a.filter((_, i) => i % k === 0 || i === n - 1);
	return { columns: h.columns, data: h.data.map(keep) };
}

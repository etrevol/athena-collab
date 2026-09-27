import { test } from 'node:test';
import * as assert from 'node:assert';
import { parseHst, thin } from '../hst';

const TEXT = `# Athena++ history data
# [1]=time     [2]=dt       [3]=disk_mass
 0.0 1e-3 1.0
 1.0 1e-3 1.1
 2.0 1e-3 1.2
 1.5 1e-3 9.9
 2.5 1e-3 1.3
\u0000\u0000
`;

test('columns are named and a restart replaces the tail it rewrites', () => {
	const h = parseHst(TEXT);
	assert.deepStrictEqual(h.columns, ['time', 'dt', 'disk_mass']);
	assert.deepStrictEqual(h.data[0], [0, 1, 1.5, 2.5]);
	assert.deepStrictEqual(h.data[2], [1.0, 1.1, 9.9, 1.3]);
});

test('thinning keeps the last row', () => {
	const h = { columns: ['t'], data: [Array.from({ length: 10 }, (_, i) => i)] };
	assert.deepStrictEqual(thin(h, 4).data[0], [0, 3, 6, 9]);
	assert.deepStrictEqual(thin(h, 3).data[0], [0, 4, 8, 9]);
});

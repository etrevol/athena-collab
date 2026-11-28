// The README for the package. The Details page of an extension installed from a .vsix
// shows images only from web addresses; relative and embedded ones break. The packaged
// copy leaves the screenshots out and says where they are: the walkthrough shows them.
const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..');
let text = fs.readFileSync(path.join(root, 'README.md'), 'utf8').replace(/^!\[[^\]]*\]\([^)]+\)\n\n?/gm, '');
text = text.replace(/\n## Contents/, '\n> Screenshots of every view are in the walkthrough: *Help → Welcome → Walkthroughs →\n'
	+ '> Get started with Athena++ Workbench*, and in this README in the repository.\n\n## Contents');
fs.mkdirSync(path.join(root, 'out'), { recursive: true });
fs.writeFileSync(path.join(root, 'out', 'README.packaged.md'), text);

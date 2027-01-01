// Runs the embedding runner on .NET for WebAssembly under Node.js.
//
//   node run.mjs [-in HOST=WASM ...] [-out WASM=HOST ...] -- [arguments for the runner]
//
// The runner sees only the runtime's in-memory file system, so -in copies a file from this machine into it
// before the run, and -out copies a file the runner wrote back out afterwards. The exit code is the runner's.
import { dotnet } from './_framework/dotnet.js';
import fs from 'node:fs';
import path from 'node:path';

// Node prints the whole source line of an uncaught error, and the runtime's is a megabyte long, so the message gets lost.
process.on('uncaughtException', e => {
    fs.writeSync(2, `run.mjs: ${String(e?.stack ?? e).slice(0, 4000)}\n`);
    process.exit(1);
});

const argv = process.argv.slice(2);
const copyIn = [], copyOut = [];
let i = 0;
for (; i < argv.length && argv[i] !== '--'; i += 2) {
    const [flag, spec] = [argv[i], argv[i + 1]];
    const eq = spec?.indexOf('=') ?? -1;
    if ((flag !== '-in' && flag !== '-out') || eq <= 0) {
        console.error(`run.mjs: expected -in HOST=WASM or -out WASM=HOST before --, got "${flag} ${spec ?? ''}".`);
        process.exit(2);
    }
    (flag === '-in' ? copyIn : copyOut).push([spec.slice(0, eq), spec.slice(eq + 1)]);
}

const runtime = await dotnet.withApplicationArguments(...argv.slice(i + 1)).create();
const FS = runtime.Module.FS;
for (const [host, wasm] of copyIn) {
    FS.mkdirTree(path.posix.dirname(wasm));
    FS.writeFile(wasm, fs.readFileSync(host));
}

const code = await runtime.runMain();

for (const [wasm, host] of copyOut) {
    if (FS.analyzePath(wasm).exists) {
        fs.writeFileSync(host, FS.readFile(wasm));
    } else {
        console.error(`run.mjs: the runner did not write ${wasm}.`);
    }
}
process.exit(code);

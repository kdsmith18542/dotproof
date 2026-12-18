// Runs the Gate 3 runner on .NET for WebAssembly under Node.js.
//
//   node run.mjs [-in HOST=WASM ...] [-out WASM=HOST ...] [-outdir WASM=HOST ...] -- [arguments for the runner]
//
// The runner sees only the runtime's in-memory file system, so -in copies a file from this machine into it
// before the run, -out copies a file the runner wrote back out afterwards, and -outdir copies every file in a
// folder the runner wrote (not its subfolders). The exit code is the runner's.
import { dotnet } from './_framework/dotnet.js';
import fs from 'node:fs';
import path from 'node:path';

const argv = process.argv.slice(2);
const copyIn = [], copyOut = [], copyOutDir = [];
let i = 0;
for (; i < argv.length && argv[i] !== '--'; i += 2) {
    const [flag, spec] = [argv[i], argv[i + 1]];
    const eq = spec?.indexOf('=') ?? -1;
    if ((flag !== '-in' && flag !== '-out' && flag !== '-outdir') || eq <= 0) {
        console.error(`run.mjs: expected -in HOST=WASM, -out WASM=HOST or -outdir WASM=HOST before --, got "${flag} ${spec ?? ''}".`);
        process.exit(2);
    }
    (flag === '-in' ? copyIn : flag === '-out' ? copyOut : copyOutDir).push([spec.slice(0, eq), spec.slice(eq + 1)]);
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
for (const [wasm, host] of copyOutDir) {
    if (!FS.analyzePath(wasm).exists) {
        console.error(`run.mjs: the runner did not write ${wasm}.`);
        continue;
    }
    fs.mkdirSync(host, { recursive: true });
    for (const name of FS.readdir(wasm)) {
        const from = path.posix.join(wasm, name);
        if (name !== '.' && name !== '..' && FS.isFile(FS.stat(from).mode)) fs.writeFileSync(path.join(host, name), FS.readFile(from));
    }
}
process.exit(code);

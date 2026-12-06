#!/usr/bin/env node
// gtp2ogs 9.0.2 predates the rules synchronization now present in upstream Bot.ts.
// Apply that small compatibility fix in memory; never modify installed dependencies.
const fs = require("node:fs");
const Module = require("node:module");

function replaceOnce(source, needle, replacement) {
    if (source.split(needle).length !== 2) {
        throw new Error("Unsupported gtp2ogs bundle; reinstall the pinned dependency with npm ci");
    }
    return source.replace(needle, replacement);
}

function patchedSource() {
    const filename = require.resolve("gtp2ogs/dist/gtp2ogs.js");
    let source = fs.readFileSync(filename, "utf8").split("//# sourceMappingURL=")[0];
    const marker = 'yield this.command("clear_board");';
    source = replaceOnce(source, marker, `${marker}
                const rules = new Map([
                    ["chinese", "chinese-ogs"], ["japanese", "japanese"],
                    ["korean", "korean"], ["aga", "aga"],
                    ["ing", "ing"], ["nz", "new-zealand"]
                ]).get(state.rules);
                if (!rules || !this.available_commands["kata-set-rules"]) {
                    throw new Error("Cannot synchronize OGS rules with this engine");
                }
                yield this.command("kata-set-rules " + rules);
    `);
    return { filename, source };
}

function load(mode = "run") {
    let { filename, source } = patchedSource();
    const entry = 'var __webpack_exports__ = __webpack_require__("./src/main.ts");';
    if (mode === "config") {
        source = replaceOnce(source, entry, 'module.exports = __webpack_require__("./src/config.ts").config;');
    } else if (mode === "modules") {
        source = replaceOnce(source, entry,
            'module.exports = { load: __webpack_require__, factories: __webpack_modules__ };');
    }
    const bridge = new Module(filename, module);
    bridge.filename = filename;
    bridge.paths = Module._nodeModulePaths(require("node:path").dirname(filename));
    bridge._compile(source, filename);
    return bridge.exports;
}

module.exports = { load, patchedSource };
if (require.main === module) {
    if (process.argv.includes("--check-config")) {
        process.argv.splice(process.argv.indexOf("--check-config"), 1);
        load("config");
        console.log("gtp2ogs configuration valid (offline)");
        process.exit(0); // The upstream config loader watches its file for changes.
    } else {
        load();
    }
}

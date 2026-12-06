// Exercise the installed, patched official bridge against a real Python GTP child.
// Replace only the network socket; no external server or credential is involved.
const assert = require("node:assert/strict");
const { load } = require("./bridge.cjs");
const modules = load("modules");
modules.factories["./src/socket.ts"] = (module) => {
    module.exports = { socket: { clock_drift: 0 } };
};
const { config } = modules.load("./src/config.ts");
const { Bot } = modules.load("./src/Bot.ts");

async function run() {
    const bot = new Bot({ ...config.bot, manager: "pool" });
    try {
        await bot.ready;
        const commands = [];
        const command = bot.command.bind(bot);
        bot.command = (text, ...args) => {
            commands.push(text);
            return command(text, ...args);
        };
        for (const rules of ["chinese", "japanese", "korean", "aga", "ing", "nz"]) {
            await bot.loadState({ game_id: 1, width: 9, height: 9, komi: 7.5,
                rules, initial_player: "black", handicap: 0, moves: [] });
        }
        assert(commands.includes("kata-set-rules chinese-ogs"));
        assert(commands.includes("kata-set-rules new-zealand"));
        const state = { game_id: 2, width: 9, height: 9, komi: 7.5,
            rules: "chinese", initial_player: "black", handicap: 0, moves: [],
            time_control: { system: "simple", per_move: 30 },
            clock: { current_player: 1, black_player_id: 1, white_player_id: 2, last_move: Date.now() } };
        await bot.loadState(state);
        const moves = await bot.getMoves("genmove black", state);
        assert.equal(moves.length, 1);
        assert.equal(moves[0].resign, false);
        assert(moves[0].pass || (moves[0].x >= 0 && moves[0].x < 9 && moves[0].y >= 0 && moves[0].y < 9));
        assert(commands.includes("time_settings 0 30 1"));
        // Reconnect/replay an existing game, then continue as white.
        state.moves = [[4, 4]];
        state.clock.current_player = 2;
        state.clock.last_move = Date.now();
        state.time_control = { system: "byoyomi", main_time: 0, period_time: 30, periods: 5 };
        state.clock.black_time = state.clock.white_time = { thinking_time: 0, period_time: 30, periods: 5 };
        await bot.loadState(state);
        await bot.getMoves("genmove white", state);
        assert(commands.includes("play black e5"));
        assert(commands.includes("kgs-time_settings byoyomi 0 30 5"));
        await bot.command("clear_board");
        await bot.command("play black pass");
        await bot.command("play white pass");
        assert.equal(await bot.command("final_score"), "W+7.5");
        await bot.command("final_status_list dead");
        assert.equal(bot.failed, false);
        console.log("OGS bridge roundtrip passed: rules, clock, moves and replay");
    } finally {
        const exited = bot.proc.exitCode === null
            ? new Promise(resolve => bot.proc.once("exit", resolve)) : Promise.resolve();
        bot.kill();
        await exited;
    }
}

run().then(() => process.exit(0), error => { console.error(error); process.exit(1); });

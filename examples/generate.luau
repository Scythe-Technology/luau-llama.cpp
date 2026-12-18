--!strict

local io = zune.io
local process = zune.process

local llama = require("@llama")

local user_args: { string } = {}
for i = 2, #process.args do
    local a: string = process.args[i]
    if a ~= "--" or #user_args > 0 then
        table.insert(user_args, a)
    end
end

local model_path: string? = user_args[1] or process.env.LLAMA_MODEL
local user_prompt: string = user_args[2] or "Write one short sentence introducing Luau."
local n_gpu_layers: number = tonumber(process.env.LLAMA_NGL) or 0

if model_path == nil or #model_path == 0 then
    io.stderr:write("Usage: zune run examples/generate.luau -- <model.gguf> [prompt]\n")
    process.exit(1)
    return
end

llama.setLogLevel("warn")
llama.init()
io.stderr:write(`llama.cpp {llama.version()} | devices: {table.concat(llama.devices(), ", ")}\n`)

local model = llama.loadModel(model_path, {
    n_gpu_layers = n_gpu_layers,
})
io.stderr:write(`Loaded {tostring(model)} (layers={model:nLayer()}, embd={model:nEmbd()}, vocab={model:nVocab()})\n`)

local ctx = model:createContext({
    n_ctx = 2048,
    flash_attn = "auto",
})

local prompt: string = llama.formatChatML({
    { role = "system", content = "You are a concise, helpful assistant." },
    { role = "user", content = user_prompt },
}, false)

local res = ctx:generate(prompt, {
    max_tokens = 128,
    sampler = {
        temperature = 0.7,
        top_k = 40,
        top_p = 0.9,
        min_p = 0.05,
    },
    on_token = function(piece: string): boolean
        io.stdout:write(piece)
        return true
    end,
})

io.stdout:write("\n")
io.stderr:write(
    `[{res.prompt_tokens} prompt @ {string.format("%.1f", res.prompt_tps)} tok/s | `
        .. `{res.generated_tokens} gen @ {string.format("%.1f", res.eval_tps)} tok/s | stopped={res.stopped_by}]\n`
)

ctx:free()
model:free()
llama.shutdown()

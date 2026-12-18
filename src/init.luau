--!strict
--!optimize 2

local c = zune.c
local io = zune.io

local native = require("@self/native")
local ModelMod = require("@self/Model")
local ContextMod = require("@self/Context")
local SamplerMod = require("@self/Sampler")

export type CPointer = native.CPointer
export type RawBindings = native.RawBindings

export type LogLevelName = "none" | "error" | "warn" | "info" | "debug"
export type LogCallback = (level: number, text: string) -> ()

export type LoadModeName = ModelMod.LoadModeName
export type ModelOptions = ModelMod.ModelOptions
export type ChatMessage = ModelMod.ChatMessage
export type Model = ModelMod.Model

export type FlashAttnName = ContextMod.FlashAttnName
export type KvCacheTypeName = ContextMod.KvCacheTypeName
export type ContextOptions = ContextMod.ContextOptions
export type GenerateOptions = ContextMod.GenerateOptions
export type GenerateResult = ContextMod.GenerateResult
export type PerfData = ContextMod.PerfData
export type Context = ContextMod.Context

export type SamplerOptions = SamplerMod.SamplerOptions
export type Sampler = SamplerMod.Sampler

local LOG_LEVEL_THRESHOLDS: { [string]: number } = {
    debug = native.LogLevel.DEBUG,
    info = native.LogLevel.INFO,
    warn = native.LogLevel.WARN,
    error = native.LogLevel.ERROR,
    none = 99,
}

local llama = {}

llama.native = native
llama.ffi = native
llama.LogLevel = native.LogLevel
llama.Model = ModelMod
llama.Context = ContextMod
llama.Sampler = SamplerMod

local raw_instance: native.RawBindings? = nil
-- Keep active C closure pinned in a module upvalue while registered with libllama
local active_log_closure: CPointer? = nil

local function registerClosure(closure: CPointer?): ()
    local prev: CPointer? = active_log_closure
    active_log_closure = closure
    if raw_instance ~= nil then
        raw_instance.llama_log_set(closure or native.NULL, native.NULL)
    end
    local _keep = prev
end

local function ensureInit(bin_dir: string?): native.RawBindings
    if raw_instance == nil then
        raw_instance = native.load(bin_dir, active_log_closure)
    end
    return raw_instance :: native.RawBindings
end

--- Initializes the llama.cpp and ggml backends from `bin_dir`, `LLAMA_LIB_DIR`, local dirs, or the system linker.
function llama.init(bin_dir: string?): native.RawBindings
    return ensureInit(bin_dir)
end

--- Registers a custom log callback for llama.cpp and ggml, or passes `nil` to restore default stderr logging.
--- Safe to call before or after `llama.init()`.
function llama.setLogCallback(callback: LogCallback?): ()
    if callback == nil then
        registerClosure(nil)
        return
    end
    local closure: CPointer = c.closure(
        c.types.void,
        { c.types.int32, c.types.pointer, c.types.pointer },
        function(level: number, text_ptr: CPointer, _: CPointer): any
            callback(level, native.readCString(text_ptr) or "")
            return nil
        end
    )
    registerClosure(closure)
end

--- Filters llama.cpp and ggml stderr output by minimum severity (`"none"` | `"error"` | `"warn"` | `"info"` | `"debug"`).
--- Safe to call before or after `llama.init()`.
function llama.setLogLevel(level: LogLevelName): ()
    local threshold: number? = LOG_LEVEL_THRESHOLDS[level]
    if threshold == nil then
        error(`Invalid log level: {tostring(level)} (expected "none" | "error" | "warn" | "info" | "debug")`)
    end

    if level == "debug" then
        registerClosure(nil)
        return
    end

    if level == "none" then
        local silent: CPointer = c.closure(
            c.types.void,
            { c.types.int32, c.types.pointer, c.types.pointer },
            function(_: number, _: CPointer, _: CPointer): any
                return nil
            end
        )
        registerClosure(silent)
        return
    end

    local min_level: number = threshold
    local last_level: number = native.LogLevel.INFO
    local filter: CPointer = c.closure(
        c.types.void,
        { c.types.int32, c.types.pointer, c.types.pointer },
        function(lvl: number, text_ptr: CPointer, _: CPointer): any
            local effective: number = if lvl == native.LogLevel.CONT then last_level else lvl
            if lvl ~= native.LogLevel.CONT then
                last_level = lvl
            end
            if effective < min_level then
                return nil
            end
            local text: string? = native.readCString(text_ptr)
            if text ~= nil and #text > 0 then
                io.stderr:write(text)
            end
            return nil
        end
    )
    registerClosure(filter)
end

--- Frees llama.cpp backend resources.
function llama.shutdown(): ()
    if raw_instance ~= nil then
        raw_instance.llama_backend_free()
    end
end

--- Returns the loaded llama.cpp shared library version string.
function llama.version(): string
    local raw = ensureInit(nil)
    return native.readCString(raw.llama_version()) or ""
end

--- Lists available ggml backend devices.
function llama.devices(): { string }
    local raw = ensureInit(nil)
    local count: number = native.readU64Number(raw.ggml_backend_dev_count())
    local list: { string } = table.create(count) :: { string }
    for i = 0, count - 1 do
        local dev: CPointer = raw.ggml_backend_dev_get(i)
        local name: string? = native.readCString(raw.ggml_backend_dev_name(dev))
        if name ~= nil then
            table.insert(list, name)
        end
    end
    return list
end

--- Loads a GGUF model and returns a `Model` object.
function llama.loadModel(model_path: string, opts: ModelOptions?): Model
    return ModelMod.load(ensureInit(nil), model_path, opts)
end

--- Formats a ChatML conversation string with optional `<think>` prefill toggle.
function llama.formatChatML(messages: { ChatMessage }, enable_thinking: boolean?): string
    local parts: { string } = table.create(#messages + 2) :: { string }
    for _, msg in messages do
        table.insert(parts, `<|im_start|>{msg.role}\n{msg.content}<|im_end|>\n`)
    end
    if enable_thinking == false then
        table.insert(parts, "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    elseif enable_thinking == true then
        table.insert(parts, "<|im_start|>assistant\n<think>\n")
    else
        table.insert(parts, "<|im_start|>assistant\n")
    end
    return table.concat(parts)
end

return llama

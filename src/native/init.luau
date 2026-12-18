--!strict
--!optimize 2

local c = zune.c
local io = zune.io
local path = zune.fs.path
local process = zune.process

local mem = require("@self/memory")
local native_types = require("@self/types")

export type CPointer = mem.CPointer

export type RawBindings = {
    bin_dir: string?,
    lib_llama: any,
    lib_ggml: any,
    lib_ggml_base: any,

    ModelTensorBuftOverride: any,
    ModelParams: any,
    ContextParams: any,
    SamplerChainParams: any,
    ChatMessage: any,
    PerfContextData: any,

    ggml_log_set: (cb: CPointer, user_data: CPointer) -> (),
    ggml_backend_load_all: (() -> ())?,
    ggml_backend_load_all_from_path: (dir_path: string | CPointer) -> (),
    ggml_backend_cpu_buffer_type: () -> CPointer,
    ggml_backend_dev_count: () -> buffer,
    ggml_backend_dev_get: (index: number) -> CPointer,
    ggml_backend_dev_name: (dev: CPointer) -> CPointer,

    llama_version: () -> CPointer,
    llama_log_set: (cb: CPointer, user_data: CPointer) -> (),
    llama_backend_init: () -> (),
    llama_backend_free: () -> (),

    llama_model_default_params: () -> buffer,
    llama_context_default_params: () -> buffer,
    llama_sampler_chain_default_params: () -> buffer,

    llama_model_load_from_file: (model_path: string | CPointer, params: buffer) -> CPointer,
    llama_model_free: (model: CPointer) -> (),
    llama_model_get_vocab: (model: CPointer) -> CPointer,
    llama_model_chat_template: (model: CPointer, name: string | CPointer) -> CPointer,
    llama_model_desc: (model: CPointer, buf: buffer | CPointer, buf_size: number) -> number,
    llama_model_n_ctx_train: (model: CPointer) -> number,
    llama_model_n_layer: (model: CPointer) -> number,
    llama_model_n_embd: (model: CPointer) -> number,
    llama_model_size: (model: CPointer) -> buffer,
    llama_model_n_params: (model: CPointer) -> buffer,

    llama_vocab_n_tokens: (vocab: CPointer) -> number,
    llama_vocab_bos: (vocab: CPointer) -> number,
    llama_vocab_eos: (vocab: CPointer) -> number,
    llama_vocab_is_eog: (vocab: CPointer, token: number) -> boolean,
    llama_tokenize: (
        vocab: CPointer,
        text: string | buffer | CPointer,
        text_len: number,
        tokens: buffer | CPointer,
        n_tokens_max: number,
        add_special: boolean,
        parse_special: boolean
    ) -> number,
    llama_token_to_piece: (
        vocab: CPointer,
        token: number,
        buf: buffer | CPointer,
        length: number,
        lstrip: number,
        special: boolean
    ) -> number,
    llama_detokenize: (
        vocab: CPointer,
        tokens: buffer | CPointer,
        n_tokens: number,
        text: buffer | CPointer,
        text_len_max: number,
        remove_special: boolean,
        unparse_special: boolean
    ) -> number,

    llama_chat_apply_template: (
        tmpl: string | CPointer,
        chat: buffer | CPointer,
        n_msg: number,
        add_ass: boolean,
        buf: buffer | CPointer,
        length: number
    ) -> number,

    llama_init_from_model: (model: CPointer, params: buffer) -> CPointer,
    llama_free: (ctx: CPointer) -> (),
    llama_n_ctx: (ctx: CPointer) -> number,
    llama_get_memory: (ctx: CPointer) -> CPointer,
    llama_memory_clear: (mem: CPointer, data: boolean) -> (),
    llama_synchronize: (ctx: CPointer) -> (),
    llama_perf_context: (ctx: CPointer) -> buffer,
    llama_perf_context_reset: (ctx: CPointer) -> (),

    llama_batch_ext_init: (ctx: CPointer) -> CPointer,
    llama_batch_ext_free: (batch: CPointer) -> (),
    llama_batch_ext_clear: (batch: CPointer) -> (),
    llama_batch_ext_add_token: (batch: CPointer, seq_id: number, token_id: number) -> number,
    llama_batch_ext_set_pos: (batch: CPointer, idx: number, pos: buffer | CPointer) -> boolean,
    llama_batch_ext_set_output_logits: (batch: CPointer, idx: number, value: boolean) -> boolean,
    llama_process: (ctx: CPointer, process_type: number, batch: CPointer) -> number,

    llama_sampler_chain_init: (params: buffer) -> CPointer,
    llama_sampler_chain_add: (chain: CPointer, smpl: CPointer) -> (),
    llama_sampler_init_greedy: () -> CPointer,
    llama_sampler_init_dist: (seed: number) -> CPointer,
    llama_sampler_init_top_k: (k: number) -> CPointer,
    llama_sampler_init_top_p: (p: number, min_keep: number) -> CPointer,
    llama_sampler_init_min_p: (p: number, min_keep: number) -> CPointer,
    llama_sampler_init_temp: (t: number) -> CPointer,
    llama_sampler_init_penalties: (
        penalty_last_n: number,
        penalty_repeat: number,
        penalty_freq: number,
        penalty_present: number
    ) -> CPointer,
    llama_sampler_sample: (smpl: CPointer, ctx: CPointer, idx: number) -> number,
    llama_sampler_accept: (smpl: CPointer, token: number) -> (),
    llama_sampler_reset: (smpl: CPointer) -> (),
    llama_sampler_free: (smpl: CPointer) -> (),
}

local native = {}

native.structs = native_types.structs
native.SplitMode = native_types.SplitMode
native.LoadMode = native_types.LoadMode
native.LazyMode = native_types.LazyMode
native.ContextType = native_types.ContextType
native.RopeScalingType = native_types.RopeScalingType
native.PoolingType = native_types.PoolingType
native.AttentionType = native_types.AttentionType
native.FlashAttnType = native_types.FlashAttnType
native.ProcessType = native_types.ProcessType
native.GgmlType = native_types.GgmlType
native.LogLevel = native_types.LogLevel

native.NULL = mem.NULL
native.isNull = mem.isNull
native.readCString = mem.readCString
native.allocCString = mem.allocCString
native.writePtrToBuf = mem.writePtrToBuf
native.readU64Number = mem.readU64Number

local function bindFn(lib: any, name: string, ret: any, args: { any }): any
    local sym = lib:getSymbol(name)
    if not sym then
        error(`llama.cpp FFI symbol not found: {name}`)
    end
    return c.fn(ret, args, sym)
end

local function resolveDefaultLibDir(): string?
    local env_dir: string? = process.env.LLAMA_LIB_DIR
    if env_dir ~= nil and #env_dir > 0 then
        return env_dir
    end
    local candidates: { string } = {}
    if zune.compiled then
        local exe_dir: string = path.dirname(process.getExePath()) or "."
        table.insert(candidates, path.join(exe_dir, "lib"))
        table.insert(candidates, exe_dir)
    end
    table.insert(candidates, path.resolve(".", "lib"))
    table.insert(candidates, path.resolve(".", "bin"))
    local cwd = io.cwd()
    for _, dir in candidates do
        local primary: string = path.join(dir, `{c.prefix}llama.{c.suffix}`)
        if cwd:access(primary) or cwd:access(`{primary}.1`) then
            return dir
        end
    end
    return nil
end

local function openSharedLib(dir: string?, base_name: string): any
    local base_file: string = `{c.prefix}{base_name}.{c.suffix}`
    local primary: string = if dir ~= nil then path.join(dir, base_file) else base_file
    local ok1, lib1 = pcall(c.dlopen, primary)
    if ok1 and lib1 ~= nil then
        return lib1
    end
    local versioned_file: string = `{base_file}.1`
    local versioned: string = if dir ~= nil then path.join(dir, versioned_file) else versioned_file
    local ok2, lib2 = pcall(c.dlopen, versioned)
    if ok2 and lib2 ~= nil then
        return lib2
    end
    error(`Failed to dlopen '{primary}' or '{versioned}': {tostring(lib1)}`)
end

local cached: RawBindings? = nil

function native.load(bin_dir: string?, log_cb_ptr: CPointer?): RawBindings
    if cached ~= nil then
        return cached
    end

    local dir: string? = bin_dir or resolveDefaultLibDir()
    local lib_ggml_base = openSharedLib(dir, "ggml-base")
    local lib_ggml = openSharedLib(dir, "ggml")
    local lib_llama = openSharedLib(dir, "llama")

    local load_all_sym = lib_ggml:getSymbol("ggml_backend_load_all")
    local structs = native_types.structs
    local bindings: RawBindings = {
        bin_dir = dir,
        lib_llama = lib_llama,
        lib_ggml = lib_ggml,
        lib_ggml_base = lib_ggml_base,

        ModelTensorBuftOverride = structs.ModelTensorBuftOverride,
        ModelParams = structs.ModelParams,
        ContextParams = structs.ContextParams,
        SamplerChainParams = structs.SamplerChainParams,
        ChatMessage = structs.ChatMessage,
        PerfContextData = structs.PerfContextData,

        ggml_log_set = bindFn(lib_ggml_base, "ggml_log_set", c.types.void, { c.types.pointer, c.types.pointer }),
        ggml_backend_load_all = if load_all_sym then c.fn(c.types.void, {}, load_all_sym) :: any else nil,
        ggml_backend_load_all_from_path = bindFn(
            lib_ggml,
            "ggml_backend_load_all_from_path",
            c.types.void,
            { c.types.pointer }
        ),
        ggml_backend_cpu_buffer_type = bindFn(lib_ggml_base, "ggml_backend_cpu_buffer_type", c.types.pointer, {}),
        ggml_backend_dev_count = bindFn(lib_ggml, "ggml_backend_dev_count", c.types.usize, {}),
        ggml_backend_dev_get = bindFn(lib_ggml, "ggml_backend_dev_get", c.types.pointer, { c.types.usize }),
        ggml_backend_dev_name = bindFn(lib_ggml_base, "ggml_backend_dev_name", c.types.pointer, { c.types.pointer }),

        llama_version = bindFn(lib_llama, "llama_version", c.types.pointer, {}),
        llama_log_set = bindFn(lib_llama, "llama_log_set", c.types.void, { c.types.pointer, c.types.pointer }),
        llama_backend_init = bindFn(lib_llama, "llama_backend_init", c.types.void, {}),
        llama_backend_free = bindFn(lib_llama, "llama_backend_free", c.types.void, {}),

        llama_model_default_params = bindFn(lib_llama, "llama_model_default_params", structs.ModelParams, {}),
        llama_context_default_params = bindFn(lib_llama, "llama_context_default_params", structs.ContextParams, {}),
        llama_sampler_chain_default_params = bindFn(
            lib_llama,
            "llama_sampler_chain_default_params",
            structs.SamplerChainParams,
            {}
        ),

        llama_model_load_from_file = bindFn(
            lib_llama,
            "llama_model_load_from_file",
            c.types.pointer,
            { c.types.pointer, structs.ModelParams }
        ),
        llama_model_free = bindFn(lib_llama, "llama_model_free", c.types.void, { c.types.pointer }),
        llama_model_get_vocab = bindFn(lib_llama, "llama_model_get_vocab", c.types.pointer, { c.types.pointer }),
        llama_model_chat_template = bindFn(
            lib_llama,
            "llama_model_chat_template",
            c.types.pointer,
            { c.types.pointer, c.types.pointer }
        ),
        llama_model_desc = bindFn(
            lib_llama,
            "llama_model_desc",
            c.types.int32,
            { c.types.pointer, c.types.pointer, c.types.usize }
        ),
        llama_model_n_ctx_train = bindFn(lib_llama, "llama_model_n_ctx_train", c.types.int32, { c.types.pointer }),
        llama_model_n_layer = bindFn(lib_llama, "llama_model_n_layer", c.types.int32, { c.types.pointer }),
        llama_model_n_embd = bindFn(lib_llama, "llama_model_n_embd", c.types.int32, { c.types.pointer }),
        llama_model_size = bindFn(lib_llama, "llama_model_size", c.types.uint64, { c.types.pointer }),
        llama_model_n_params = bindFn(lib_llama, "llama_model_n_params", c.types.uint64, { c.types.pointer }),

        llama_vocab_n_tokens = bindFn(lib_llama, "llama_vocab_n_tokens", c.types.int32, { c.types.pointer }),
        llama_vocab_bos = bindFn(lib_llama, "llama_vocab_bos", c.types.int32, { c.types.pointer }),
        llama_vocab_eos = bindFn(lib_llama, "llama_vocab_eos", c.types.int32, { c.types.pointer }),
        llama_vocab_is_eog = bindFn(lib_llama, "llama_vocab_is_eog", c.types.bool, { c.types.pointer, c.types.int32 }),
        llama_tokenize = bindFn(lib_llama, "llama_tokenize", c.types.int32, {
            c.types.pointer,
            c.types.pointer,
            c.types.int32,
            c.types.pointer,
            c.types.int32,
            c.types.bool,
            c.types.bool,
        }),
        llama_token_to_piece = bindFn(lib_llama, "llama_token_to_piece", c.types.int32, {
            c.types.pointer,
            c.types.int32,
            c.types.pointer,
            c.types.int32,
            c.types.int32,
            c.types.bool,
        }),
        llama_detokenize = bindFn(lib_llama, "llama_detokenize", c.types.int32, {
            c.types.pointer,
            c.types.pointer,
            c.types.int32,
            c.types.pointer,
            c.types.int32,
            c.types.bool,
            c.types.bool,
        }),

        llama_chat_apply_template = bindFn(lib_llama, "llama_chat_apply_template", c.types.int32, {
            c.types.pointer,
            c.types.pointer,
            c.types.usize,
            c.types.bool,
            c.types.pointer,
            c.types.int32,
        }),

        llama_init_from_model = bindFn(
            lib_llama,
            "llama_init_from_model",
            c.types.pointer,
            { c.types.pointer, structs.ContextParams }
        ),
        llama_free = bindFn(lib_llama, "llama_free", c.types.void, { c.types.pointer }),
        llama_n_ctx = bindFn(lib_llama, "llama_n_ctx", c.types.uint32, { c.types.pointer }),
        llama_get_memory = bindFn(lib_llama, "llama_get_memory", c.types.pointer, { c.types.pointer }),
        llama_memory_clear = bindFn(lib_llama, "llama_memory_clear", c.types.void, { c.types.pointer, c.types.bool }),
        llama_synchronize = bindFn(lib_llama, "llama_synchronize", c.types.void, { c.types.pointer }),
        llama_perf_context = bindFn(lib_llama, "llama_perf_context", structs.PerfContextData, { c.types.pointer }),
        llama_perf_context_reset = bindFn(lib_llama, "llama_perf_context_reset", c.types.void, { c.types.pointer }),

        llama_batch_ext_init = bindFn(lib_llama, "llama_batch_ext_init", c.types.pointer, { c.types.pointer }),
        llama_batch_ext_free = bindFn(lib_llama, "llama_batch_ext_free", c.types.void, { c.types.pointer }),
        llama_batch_ext_clear = bindFn(lib_llama, "llama_batch_ext_clear", c.types.void, { c.types.pointer }),
        llama_batch_ext_add_token = bindFn(
            lib_llama,
            "llama_batch_ext_add_token",
            c.types.int32,
            { c.types.pointer, c.types.int32, c.types.int32 }
        ),
        llama_batch_ext_set_pos = bindFn(
            lib_llama,
            "llama_batch_ext_set_pos",
            c.types.bool,
            { c.types.pointer, c.types.int32, c.types.pointer }
        ),
        llama_batch_ext_set_output_logits = bindFn(
            lib_llama,
            "llama_batch_ext_set_output_logits",
            c.types.bool,
            { c.types.pointer, c.types.int32, c.types.bool }
        ),
        llama_process = bindFn(
            lib_llama,
            "llama_process",
            c.types.int32,
            { c.types.pointer, c.types.int32, c.types.pointer }
        ),

        llama_sampler_chain_init = bindFn(
            lib_llama,
            "llama_sampler_chain_init",
            c.types.pointer,
            { structs.SamplerChainParams }
        ),
        llama_sampler_chain_add = bindFn(
            lib_llama,
            "llama_sampler_chain_add",
            c.types.void,
            { c.types.pointer, c.types.pointer }
        ),
        llama_sampler_init_greedy = bindFn(lib_llama, "llama_sampler_init_greedy", c.types.pointer, {}),
        llama_sampler_init_dist = bindFn(lib_llama, "llama_sampler_init_dist", c.types.pointer, { c.types.uint32 }),
        llama_sampler_init_top_k = bindFn(lib_llama, "llama_sampler_init_top_k", c.types.pointer, { c.types.int32 }),
        llama_sampler_init_top_p = bindFn(
            lib_llama,
            "llama_sampler_init_top_p",
            c.types.pointer,
            { c.types.float, c.types.usize }
        ),
        llama_sampler_init_min_p = bindFn(
            lib_llama,
            "llama_sampler_init_min_p",
            c.types.pointer,
            { c.types.float, c.types.usize }
        ),
        llama_sampler_init_temp = bindFn(lib_llama, "llama_sampler_init_temp", c.types.pointer, { c.types.float }),
        llama_sampler_init_penalties = bindFn(lib_llama, "llama_sampler_init_penalties", c.types.pointer, {
            c.types.int32,
            c.types.float,
            c.types.float,
            c.types.float,
        }),
        llama_sampler_sample = bindFn(
            lib_llama,
            "llama_sampler_sample",
            c.types.int32,
            { c.types.pointer, c.types.pointer, c.types.int32 }
        ),
        llama_sampler_accept = bindFn(
            lib_llama,
            "llama_sampler_accept",
            c.types.void,
            { c.types.pointer, c.types.int32 }
        ),
        llama_sampler_reset = bindFn(lib_llama, "llama_sampler_reset", c.types.void, { c.types.pointer }),
        llama_sampler_free = bindFn(lib_llama, "llama_sampler_free", c.types.void, { c.types.pointer }),
    }

    if log_cb_ptr ~= nil then
        bindings.llama_log_set(log_cb_ptr, mem.NULL)
    end

    if dir ~= nil then
        bindings.ggml_backend_load_all_from_path(dir)
    elseif bindings.ggml_backend_load_all ~= nil then
        bindings.ggml_backend_load_all()
    else
        bindings.ggml_backend_load_all_from_path(mem.NULL)
    end
    bindings.llama_backend_init()

    cached = bindings
    return bindings
end

return native

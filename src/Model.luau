--!strict
--!optimize 2

local c = zune.c

local native = require("./native")
local ContextMod = require("./Context")

export type CPointer = native.CPointer
export type Context = ContextMod.Context
export type ContextOptions = ContextMod.ContextOptions

export type LoadModeName = "auto" | "none" | "mmap" | "mlock" | "mmap+mlock" | "dio"

export type ModelOptions = {
    n_gpu_layers: number?,
    cpu_moe: boolean?,
    n_cpu_moe: number?,
    no_host: boolean?,
    load_mode: LoadModeName?,
    main_gpu: number?,
    split_mode: number?,
    vocab_only: boolean?,
    check_tensors: boolean?,
    use_extra_bufts: boolean?,
}

export type ChatMessage = {
    role: string,
    content: string,
}

local LOAD_MODE_MAP: { [string]: number } = {
    auto = native.LoadMode.AUTO,
    none = native.LoadMode.NONE,
    mmap = native.LoadMode.MMAP,
    mlock = native.LoadMode.MLOCK,
    ["mmap+mlock"] = native.LoadMode.MMAP_MLOCK,
    dio = native.LoadMode.DIRECT_IO,
}

type ModelImpl = {
    __index: ModelImpl,
    __tostring: (self: Model) -> string,
    load: (raw: native.RawBindings, model_path: string, opts: ModelOptions?) -> Model,
    desc: (self: Model) -> string,
    nCtxTrain: (self: Model) -> number,
    nLayer: (self: Model) -> number,
    nEmbd: (self: Model) -> number,
    nVocab: (self: Model) -> number,
    sizeBytes: (self: Model) -> number,
    nParams: (self: Model) -> number,
    bosToken: (self: Model) -> number,
    eosToken: (self: Model) -> number,
    isEog: (self: Model, token: number) -> boolean,
    chatTemplate: (self: Model, name: string?) -> string?,
    tokenize: (self: Model, text: string, add_special: boolean?, parse_special: boolean?) -> { number },
    tokenToPiece: (self: Model, token: number, lstrip: number?, special: boolean?) -> string,
    detokenize: (self: Model, tokens: { number }, remove_special: boolean?, unparse_special: boolean?) -> string,
    applyChatTemplate: (
        self: Model,
        messages: { ChatMessage },
        add_assistant: boolean?,
        template: string?
    ) -> string,
    createContext: (self: Model, opts: ContextOptions?) -> Context,
    isFreed: (self: Model) -> boolean,
    rawPtr: (self: Model) -> CPointer,
    vocabPtr: (self: Model) -> CPointer,
    free: (self: Model) -> (),
}

export type Model = setmetatable<{
    _raw: native.RawBindings,
    _ptr: CPointer,
    _vocab: CPointer,
    _piece_ptr: CPointer,
    _piece_cap: number,
    _freed: boolean,
}, ModelImpl>

local Model = {} :: ModelImpl
Model.__index = Model

function Model.__tostring(self: Model): string
    if self._freed then
        return "Model<freed>"
    end
    local d: string = self:desc()
    return if #d > 0 then `Model<{d}>` else `Model<vocab={self:nVocab()}>`
end

function Model.load(raw: native.RawBindings, model_path: string, opts: ModelOptions?): Model
    local layout = raw.ModelParams
    local o: ModelOptions = opts or {}

    local params: buffer = raw.llama_model_default_params()

    if o.n_gpu_layers ~= nil then
        buffer.writei32(params, layout:offset("n_gpu_layers"), o.n_gpu_layers)
    else
        buffer.writei32(params, layout:offset("n_gpu_layers"), 99)
    end

    if o.split_mode ~= nil then
        buffer.writei32(params, layout:offset("split_mode"), o.split_mode)
    end
    if o.main_gpu ~= nil then
        buffer.writei32(params, layout:offset("main_gpu"), o.main_gpu)
    end

    local use_cpu_moe: boolean = o.cpu_moe == true or (o.n_cpu_moe ~= nil and o.n_cpu_moe > 0)

    local load_mode_name: string = o.load_mode or (if use_cpu_moe then "none" else "auto")
    local load_mode: number? = LOAD_MODE_MAP[load_mode_name]
    if load_mode == nil then
        error(`Invalid load_mode: {load_mode_name}`)
    end
    buffer.writei32(params, layout:offset("load_mode"), load_mode)

    if o.vocab_only ~= nil then
        buffer.writeu8(params, layout:offset("vocab_only"), if o.vocab_only then 1 else 0)
    end
    if o.check_tensors ~= nil then
        buffer.writeu8(params, layout:offset("check_tensors"), if o.check_tensors then 1 else 0)
    end
    if o.use_extra_bufts ~= nil then
        buffer.writeu8(params, layout:offset("use_extra_bufts"), if o.use_extra_bufts then 1 else 0)
    end

    -- Default no_host = true when offloading MoE experts to CPU to prevent CUDA_Host stalls
    local no_host: boolean = if o.no_host ~= nil then o.no_host else use_cpu_moe
    buffer.writeu8(params, layout:offset("no_host"), if no_host then 1 else 0)

    local override_arr: CPointer? = nil
    local pattern_ptr: CPointer? = nil
    if use_cpu_moe then
        local pattern: string
        if o.cpu_moe == true then
            pattern = "\\.ffn_.*_exps\\."
        else
            local n_layers: number = o.n_cpu_moe :: number
            local indices: { string } = table.create(n_layers) :: { string }
            for i = 0, n_layers - 1 do
                indices[i + 1] = tostring(i)
            end
            pattern = `blk\\.({table.concat(indices, "|")})\\.ffn_.*_exps\\.`
        end
        pattern_ptr = native.allocCString(pattern)
        local cpu_buft: CPointer = raw.ggml_backend_cpu_buffer_type()

        -- NULL-terminated 2-entry llama_model_tensor_buft_override array (zero-init by c.alloc)
        local arr: CPointer = c.alloc(32, 8)
        arr:writeptr(0, pattern_ptr :: CPointer)
        arr:writeptr(8, cpu_buft)
        override_arr = arr
        native.writePtrToBuf(params, layout:offset("tensor_buft_overrides"), arr)
    end

    local ptr: CPointer = raw.llama_model_load_from_file(model_path, params)
    -- Keep override buffers pinned across the C call (GC-managed; never c.free)
    local _keep_arr, _keep_pat = override_arr, pattern_ptr

    if native.isNull(ptr) then
        error(`Failed to load model from file: {model_path}`)
    end

    return setmetatable({
        _raw = raw,
        _ptr = ptr,
        _vocab = raw.llama_model_get_vocab(ptr),
        _piece_ptr = c.alloc(256, 1),
        _piece_cap = 256,
        _freed = false,
    }, Model)
end

function Model.desc(self: Model): string
    assert(not self._freed, "Model has been freed")
    local ptr: CPointer = c.alloc(256, 1)
    local n: number = self._raw.llama_model_desc(self._ptr, ptr, 256)
    if n <= 0 then
        return ""
    end
    local len: number = math.min(n, 255)
    local buf: buffer = buffer.create(len)
    ptr:read(0, buf, 0, len)
    return buffer.readstring(buf, 0, len)
end

function Model.nCtxTrain(self: Model): number
    assert(not self._freed, "Model has been freed")
    return self._raw.llama_model_n_ctx_train(self._ptr)
end

function Model.nLayer(self: Model): number
    assert(not self._freed, "Model has been freed")
    return self._raw.llama_model_n_layer(self._ptr)
end

function Model.nEmbd(self: Model): number
    assert(not self._freed, "Model has been freed")
    return self._raw.llama_model_n_embd(self._ptr)
end

function Model.nVocab(self: Model): number
    assert(not self._freed, "Model has been freed")
    return self._raw.llama_vocab_n_tokens(self._vocab)
end

function Model.sizeBytes(self: Model): number
    assert(not self._freed, "Model has been freed")
    return native.readU64Number(self._raw.llama_model_size(self._ptr))
end

function Model.nParams(self: Model): number
    assert(not self._freed, "Model has been freed")
    return native.readU64Number(self._raw.llama_model_n_params(self._ptr))
end

function Model.bosToken(self: Model): number
    assert(not self._freed, "Model has been freed")
    return self._raw.llama_vocab_bos(self._vocab)
end

function Model.eosToken(self: Model): number
    assert(not self._freed, "Model has been freed")
    return self._raw.llama_vocab_eos(self._vocab)
end

function Model.isEog(self: Model, token: number): boolean
    assert(not self._freed, "Model has been freed")
    return self._raw.llama_vocab_is_eog(self._vocab, token)
end

function Model.chatTemplate(self: Model, name: string?): string?
    assert(not self._freed, "Model has been freed")
    local ptr: CPointer = self._raw.llama_model_chat_template(self._ptr, if name ~= nil then name else native.NULL)
    return native.readCString(ptr)
end

function Model.tokenize(self: Model, text: string, add_special: boolean?, parse_special: boolean?): { number }
    assert(not self._freed, "Model has been freed")
    local raw = self._raw
    local add_sp: boolean = if add_special == nil then true else add_special
    local parse_sp: boolean = if parse_special == nil then true else parse_special
    local len: number = #text

    local needed: number = -raw.llama_tokenize(self._vocab, text, len, native.NULL, 0, add_sp, parse_sp)
    if needed <= 0 then
        return {}
    end

    local out: CPointer = c.alloc(needed * 4, 4)
    local count: number = raw.llama_tokenize(self._vocab, text, len, out, needed, add_sp, parse_sp)
    if count < 0 then
        error(`llama_tokenize failed with code {count}`)
    end

    local tokens: { number } = table.create(count) :: { number }
    for i = 0, count - 1 do
        tokens[i + 1] = out:readi32(i * 4)
    end
    return tokens
end

function Model.tokenToPiece(self: Model, token: number, lstrip: number?, special: boolean?): string
    assert(not self._freed, "Model has been freed")
    local raw = self._raw
    local ls: number = lstrip or 0
    local sp: boolean = if special == nil then false else special

    local ptr: CPointer = self._piece_ptr
    local cap: number = self._piece_cap
    local n: number = raw.llama_token_to_piece(self._vocab, token, ptr, cap, ls, sp)
    if n < 0 then
        cap = -n
        ptr = c.alloc(cap, 1)
        self._piece_ptr = ptr
        self._piece_cap = cap
        n = raw.llama_token_to_piece(self._vocab, token, ptr, cap, ls, sp)
    end
    if n <= 0 then
        return ""
    end
    local buf: buffer = buffer.create(n)
    ptr:read(0, buf, 0, n)
    return buffer.readstring(buf, 0, n)
end

function Model.detokenize(self: Model, tokens: { number }, remove_special: boolean?, unparse_special: boolean?): string
    assert(not self._freed, "Model has been freed")
    local n_tokens: number = #tokens
    if n_tokens == 0 then
        return ""
    end

    local tok_buf: buffer = buffer.create(n_tokens * 4)
    for i = 1, n_tokens do
        buffer.writei32(tok_buf, (i - 1) * 4, tokens[i])
    end

    local rem_sp: boolean = if remove_special == nil then false else remove_special
    local unp_sp: boolean = if unparse_special == nil then false else unparse_special

    local cap: number = n_tokens * 8 + 64
    local out: CPointer = c.alloc(cap, 1)
    local n: number = self._raw.llama_detokenize(self._vocab, tok_buf, n_tokens, out, cap, rem_sp, unp_sp)
    if n < 0 then
        cap = -n
        out = c.alloc(cap, 1)
        n = self._raw.llama_detokenize(self._vocab, tok_buf, n_tokens, out, cap, rem_sp, unp_sp)
    end
    if n <= 0 then
        return ""
    end
    local buf: buffer = buffer.create(n)
    out:read(0, buf, 0, n)
    return buffer.readstring(buf, 0, n)
end

function Model.applyChatTemplate(
    self: Model,
    messages: { ChatMessage },
    add_assistant: boolean?,
    template: string?
): string
    assert(not self._freed, "Model has been freed")
    local raw = self._raw
    local n_msg: number = #messages
    if n_msg == 0 then
        return ""
    end

    local tmpl: string | CPointer = if template ~= nil
        then template
        else raw.llama_model_chat_template(self._ptr, native.NULL)

    local msg_size: number = 16
    local msg_arr: CPointer = c.alloc(n_msg * msg_size, 8)
    local pinned: { CPointer } = table.create(n_msg * 2) :: { CPointer }
    local est_len: number = 64

    for i = 1, n_msg do
        local msg = messages[i]
        local role_ptr: CPointer = native.allocCString(msg.role)
        local content_ptr: CPointer = native.allocCString(msg.content)
        table.insert(pinned, role_ptr)
        table.insert(pinned, content_ptr)

        local off: number = (i - 1) * msg_size
        msg_arr:writeptr(off, role_ptr)
        msg_arr:writeptr(off + 8, content_ptr)
        est_len += #msg.role + #msg.content + 32
    end

    local add_ass: boolean = if add_assistant == nil then true else add_assistant
    local cap: number = est_len * 2
    local out: CPointer = c.alloc(cap, 1)
    local n: number = raw.llama_chat_apply_template(tmpl, msg_arr, n_msg, add_ass, out, cap)
    if n > cap then
        cap = n + 1
        out = c.alloc(cap, 1)
        n = raw.llama_chat_apply_template(tmpl, msg_arr, n_msg, add_ass, out, cap)
    end

    local _keep = pinned

    if n < 0 then
        error(`llama_chat_apply_template failed with code {n} (template may require Jinja formatting)`)
    end
    local buf: buffer = buffer.create(n)
    out:read(0, buf, 0, n)
    return buffer.readstring(buf, 0, n)
end

function Model.createContext(self: Model, opts: ContextOptions?): Context
    return ContextMod.create(self._raw, self, opts)
end

function Model.isFreed(self: Model): boolean
    return self._freed
end

function Model.rawPtr(self: Model): CPointer
    assert(not self._freed, "Model has been freed")
    return self._ptr
end

function Model.vocabPtr(self: Model): CPointer
    assert(not self._freed, "Model has been freed")
    return self._vocab
end

function Model.free(self: Model): ()
    if not self._freed then
        self._freed = true
        self._raw.llama_model_free(self._ptr)
    end
end

return Model

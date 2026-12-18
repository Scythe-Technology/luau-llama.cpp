--!strict
--!optimize 2

local task = zune.task
local time = zune.time

local native = require("./native")
local SamplerMod = require("./Sampler")

export type CPointer = native.CPointer
export type Sampler = SamplerMod.Sampler
export type SamplerOptions = SamplerMod.SamplerOptions

export type FlashAttnName = "auto" | "off" | "on"
export type KvCacheTypeName = "f32" | "f16" | "bf16" | "q8_0" | "f8_e4m3" | "q4_0" | "q4_1" | "q5_0" | "q5_1" | "iq4_nl"

export type ContextOptions = {
    n_ctx: number?,
    n_batch: number?,
    n_ubatch: number?,
    n_seq_max: number?,
    n_threads: number?,
    n_threads_batch: number?,
    flash_attn: FlashAttnName?,
    type_k: KvCacheTypeName?,
    type_v: KvCacheTypeName?,
    offload_kqv: boolean?,
    op_offload: boolean?,
    no_perf: boolean?,
    embeddings: boolean?,
}

export type GenerateOptions = {
    max_tokens: number?,
    add_special: boolean?,
    parse_special: boolean?,
    render_special: boolean?,
    sampler: SamplerOptions?,
    stop_strings: { string }?,
    on_token: ((piece: string, token_id: number) -> boolean?)?,
}

export type PerfData = {
    t_start_ms: number,
    t_load_ms: number,
    t_prompt_eval_ms: number,
    t_eval_ms: number,
    n_prompt_eval: number,
    n_eval: number,
    n_reused: number,
    prompt_tps: number,
    eval_tps: number,
}

export type GenerateResult = {
    text: string,
    tokens: { number },
    prompt_tokens: number,
    generated_tokens: number,
    prompt_ms: number,
    eval_ms: number,
    prompt_tps: number,
    eval_tps: number,
    stopped_by: "eog" | "max_tokens" | "stop_string" | "callback",
}

local FLASH_ATTN_MAP: { [string]: number } = {
    auto = native.FlashAttnType.AUTO,
    off = native.FlashAttnType.DISABLED,
    on = native.FlashAttnType.ENABLED,
}

local KV_TYPE_MAP: { [string]: number } = {
    f32 = native.GgmlType.F32,
    f16 = native.GgmlType.F16,
    bf16 = native.GgmlType.BF16,
    q8_0 = native.GgmlType.Q8_0,
    f8_e4m3 = native.GgmlType.F8_E4M3,
    q4_0 = native.GgmlType.Q4_0,
    q4_1 = native.GgmlType.Q4_1,
    q5_0 = native.GgmlType.Q5_0,
    q5_1 = native.GgmlType.Q5_1,
    iq4_nl = native.GgmlType.IQ4_NL,
}

type ContextImpl = {
    __index: ContextImpl,
    __tostring: (self: Context) -> string,
    create: (raw: native.RawBindings, model: any, opts: ContextOptions?) -> Context,
    model: (self: Context) -> any,
    nCtx: (self: Context) -> number,
    position: (self: Context, seq_id: number?) -> number,
    clearMemory: (self: Context, data: boolean?) -> (),
    synchronize: (self: Context) -> (),
    decode: (self: Context, tokens: { number }, seq_id: number?) -> number,
    createSampler: (self: Context, opts: SamplerOptions?) -> Sampler,
    generate: (self: Context, prompt: string, opts: GenerateOptions?) -> GenerateResult,
    perf: (self: Context) -> PerfData,
    resetPerf: (self: Context) -> (),
    isFreed: (self: Context) -> boolean,
    rawPtr: (self: Context) -> CPointer,
    free: (self: Context) -> (),
}

export type Context = setmetatable<{
    _raw: native.RawBindings,
    _model: any,
    _ptr: CPointer,
    _batch: CPointer,
    _pos_buf: buffer,
    _seq_pos: { [number]: number },
    _n_batch: number,
    _freed: boolean,
}, ContextImpl>

local Context = {} :: ContextImpl
Context.__index = Context

function Context.__tostring(self: Context): string
    if self._freed then
        return "Context<freed>"
    end
    return `Context<n_ctx={self:nCtx()}, pos={self:position(0)}>`
end

function Context.create(raw: native.RawBindings, model: any, opts: ContextOptions?): Context
    assert(not model._freed, "Model has been freed")
    local layout = raw.ContextParams
    local o: ContextOptions = opts or {}

    local params: buffer = raw.llama_context_default_params()
    local n_batch: number = o.n_batch or 2048
    local n_ubatch: number = o.n_ubatch or 512

    if o.n_ctx ~= nil then
        buffer.writeu32(params, layout:offset("n_ctx"), o.n_ctx)
    end
    buffer.writeu32(params, layout:offset("n_batch"), n_batch)
    buffer.writeu32(params, layout:offset("n_ubatch"), n_ubatch)
    if o.n_seq_max ~= nil then
        buffer.writeu32(params, layout:offset("n_seq_max"), o.n_seq_max)
    end
    if o.n_threads ~= nil then
        buffer.writei32(params, layout:offset("n_threads"), o.n_threads)
    end
    if o.n_threads_batch ~= nil then
        buffer.writei32(params, layout:offset("n_threads_batch"), o.n_threads_batch)
    elseif o.n_threads ~= nil then
        buffer.writei32(params, layout:offset("n_threads_batch"), o.n_threads)
    end

    local fa_name: string = o.flash_attn or "on"
    local fa_val: number? = FLASH_ATTN_MAP[fa_name]
    if fa_val == nil then
        error(`Invalid flash_attn value: {fa_name}`)
    end
    buffer.writei32(params, layout:offset("flash_attn_type"), fa_val)

    if o.type_k ~= nil then
        local tk: number? = KV_TYPE_MAP[o.type_k]
        if tk == nil then
            error(`Invalid type_k value: {o.type_k}`)
        end
        buffer.writei32(params, layout:offset("type_k"), tk)
    end
    if o.type_v ~= nil then
        local tv: number? = KV_TYPE_MAP[o.type_v]
        if tv == nil then
            error(`Invalid type_v value: {o.type_v}`)
        end
        buffer.writei32(params, layout:offset("type_v"), tv)
    end

    if o.offload_kqv ~= nil then
        buffer.writeu8(params, layout:offset("offload_kqv"), if o.offload_kqv then 1 else 0)
    end
    if o.op_offload ~= nil then
        buffer.writeu8(params, layout:offset("op_offload"), if o.op_offload then 1 else 0)
    end
    if o.no_perf ~= nil then
        buffer.writeu8(params, layout:offset("no_perf"), if o.no_perf then 1 else 0)
    else
        buffer.writeu8(params, layout:offset("no_perf"), 0)
    end
    if o.embeddings ~= nil then
        buffer.writeu8(params, layout:offset("embeddings"), if o.embeddings then 1 else 0)
    end

    local ptr: CPointer = raw.llama_init_from_model(model._ptr, params)
    if native.isNull(ptr) then
        error("llama_init_from_model failed (returned NULL)")
    end

    local batch: CPointer = raw.llama_batch_ext_init(ptr)
    if native.isNull(batch) then
        raw.llama_free(ptr)
        error("llama_batch_ext_init failed (returned NULL)")
    end

    return setmetatable({
        _raw = raw,
        _model = model,
        _ptr = ptr,
        _batch = batch,
        _pos_buf = buffer.create(4),
        _seq_pos = {},
        _n_batch = n_batch,
        _freed = false,
    }, Context)
end

function Context.model(self: Context): any
    assert(not self._freed, "Context has been freed")
    return self._model
end

function Context.nCtx(self: Context): number
    assert(not self._freed, "Context has been freed")
    return self._raw.llama_n_ctx(self._ptr)
end

function Context.position(self: Context, seq_id: number?): number
    assert(not self._freed, "Context has been freed")
    return self._seq_pos[seq_id or 0] or 0
end

function Context.clearMemory(self: Context, data: boolean?): ()
    assert(not self._freed, "Context has been freed")
    local mem: CPointer = self._raw.llama_get_memory(self._ptr)
    if not native.isNull(mem) then
        self._raw.llama_memory_clear(mem, if data == nil then true else data)
    end
    table.clear(self._seq_pos)
end

function Context.synchronize(self: Context): ()
    assert(not self._freed, "Context has been freed")
    self._raw.llama_synchronize(self._ptr)
end

function Context.decode(self: Context, tokens: { number }, seq_id: number?): number
    assert(not self._freed, "Context has been freed")
    local raw = self._raw
    local total: number = #tokens
    if total == 0 then
        return 0
    end

    local sid: number = seq_id or 0
    local pos: number = self._seq_pos[sid] or 0
    -- Slice large prefills into <= 256-token chunks with cooperative yields
    local batch_size: number = if total > 256 then math.min(self._n_batch, 256) else self._n_batch
    local pos_buf: buffer = self._pos_buf
    local at: number = 1

    while at <= total do
        local chunk_end: number = math.min(at + batch_size - 1, total)
        raw.llama_batch_ext_clear(self._batch)

        local last_idx: number = -1
        for i = at, chunk_end do
            local idx: number = raw.llama_batch_ext_add_token(self._batch, sid, tokens[i])
            if idx < 0 then
                return -2
            end
            buffer.writei32(pos_buf, 0, pos)
            raw.llama_batch_ext_set_pos(self._batch, idx, pos_buf)
            pos += 1
            last_idx = idx
        end

        if chunk_end == total and last_idx >= 0 then
            raw.llama_batch_ext_set_output_logits(self._batch, last_idx, true)
        end

        local rc: number = raw.llama_process(self._ptr, native.ProcessType.DECODE, self._batch)
        if rc ~= 0 then
            return rc
        end

        self._seq_pos[sid] = pos
        at = chunk_end + 1
        if at <= total then
            task.wait(0.005)
        end
    end

    return 0
end

function Context.createSampler(self: Context, opts: SamplerOptions?): Sampler
    assert(not self._freed, "Context has been freed")
    return SamplerMod.new(self._raw, opts)
end

function Context.perf(self: Context): PerfData
    assert(not self._freed, "Context has been freed")
    local raw = self._raw
    local layout = raw.PerfContextData
    local buf: buffer = raw.llama_perf_context(self._ptr)

    local t_start_ms: number = buffer.readf64(buf, layout:offset("t_start_ms"))
    local t_load_ms: number = buffer.readf64(buf, layout:offset("t_load_ms"))
    local t_prompt_eval_ms: number = buffer.readf64(buf, layout:offset("t_p_eval_ms"))
    local t_eval_ms: number = buffer.readf64(buf, layout:offset("t_eval_ms"))
    local n_prompt_eval: number = buffer.readi32(buf, layout:offset("n_p_eval"))
    local n_eval: number = buffer.readi32(buf, layout:offset("n_eval"))
    local n_reused: number = buffer.readi32(buf, layout:offset("n_reused"))

    return {
        t_start_ms = t_start_ms,
        t_load_ms = t_load_ms,
        t_prompt_eval_ms = t_prompt_eval_ms,
        t_eval_ms = t_eval_ms,
        n_prompt_eval = n_prompt_eval,
        n_eval = n_eval,
        n_reused = n_reused,
        prompt_tps = if t_prompt_eval_ms > 0 then (n_prompt_eval / (t_prompt_eval_ms / 1000)) else 0,
        eval_tps = if t_eval_ms > 0 then (n_eval / (t_eval_ms / 1000)) else 0,
    }
end

function Context.resetPerf(self: Context): ()
    assert(not self._freed, "Context has been freed")
    self._raw.llama_perf_context_reset(self._ptr)
end

function Context.generate(self: Context, prompt: string, opts: GenerateOptions?): GenerateResult
    assert(not self._freed, "Context has been freed")
    local o: GenerateOptions = opts or {}
    local max_tokens: number = o.max_tokens or 256
    local add_special: boolean = if o.add_special == nil then true else o.add_special
    local parse_special: boolean = if o.parse_special == nil then true else o.parse_special
    local render_special: boolean = if o.render_special == nil then false else o.render_special
    local stop_strings: { string }? = o.stop_strings
    local on_token = o.on_token

    local prompt_toks: { number } = if #prompt > 0 or add_special
        then self._model:tokenize(prompt, add_special, parse_special)
        else {}
    local n_prompt: number = #prompt_toks
    if n_prompt == 0 and self:position(0) <= 0 then
        error("Prompt tokenized to 0 tokens")
    end

    local n_ctx: number = self:nCtx()
    if n_prompt == 0 and (n_ctx - self:position(0) - 2) <= 0 then
        return {
            text = "",
            tokens = {},
            prompt_tokens = 0,
            generated_tokens = 0,
            prompt_ms = 0,
            eval_ms = 0,
            prompt_tps = 0,
            eval_tps = 0,
            stopped_by = "max_tokens",
        }
    end

    local sampler: Sampler = self:createSampler(o.sampler)
    local t_prompt = time.instant.now()
    if n_prompt > 0 then
        if self:position(0) + n_prompt >= n_ctx then
            sampler:free()
            error(
                `KV capacity exceeded on prompt prefill (pos={self:position(0)} + prompt={n_prompt} >= n_ctx={n_ctx})`
            )
        end
        local rc: number = self:decode(prompt_toks, 0)
        if rc ~= 0 then
            sampler:free()
            error(`llama_process (prompt prefill) failed with code {rc}`)
        end
    end
    local prompt_ms: number = time.instant.diff(time.instant.now(), t_prompt) * 1000

    -- Hard KV headroom clamp so decode never overflows slot n_ctx
    local kv_room: number = math.max(0, n_ctx - self:position(0) - 2)
    local limit: number = math.min(max_tokens, kv_room)

    local gen_tokens: { number } = table.create(math.min(limit, 4096)) :: { number }
    local pieces: { string } = table.create(math.min(limit, 4096)) :: { string }
    local acc: string = ""
    local stopped_by: "eog" | "max_tokens" | "stop_string" | "callback" = "max_tokens"

    local t_eval = time.instant.now()
    local t_yield = t_eval
    local single: { number } = { 0 }

    for step = 1, limit do
        local token_id: number = sampler:sample(self, -1)
        if self._model:isEog(token_id) then
            stopped_by = "eog"
            break
        end

        sampler:accept(token_id)
        table.insert(gen_tokens, token_id)

        local piece: string = self._model:tokenToPiece(token_id, 0, render_special)
        table.insert(pieces, piece)

        if stop_strings ~= nil and #stop_strings > 0 then
            acc ..= piece
            local hit: boolean = false
            for _, s in stop_strings do
                local idx = string.find(acc, s, 1, true)
                if idx ~= nil then
                    acc = string.sub(acc, 1, idx - 1)
                    hit = true
                    break
                end
            end
            if hit then
                stopped_by = "stop_string"
                break
            end
        end

        if on_token ~= nil then
            if on_token(piece, token_id) == false then
                stopped_by = "callback"
                break
            end
        end

        if self:position(0) >= n_ctx - 1 then
            stopped_by = "max_tokens"
            break
        end

        single[1] = token_id
        local rc: number = self:decode(single, 0)
        if rc ~= 0 then
            sampler:free()
            error(`llama_process (decode step {step}) failed with code {rc}`)
        end

        local now = time.instant.now()
        if time.instant.diff(now, t_yield) >= 0.04 then
            task.wait(0.005)
            t_yield = time.instant.now()
        end
    end

    local eval_ms: number = time.instant.diff(time.instant.now(), t_eval) * 1000
    sampler:free()

    local n_gen: number = #gen_tokens
    local text: string = if stop_strings ~= nil and #stop_strings > 0 then acc else table.concat(pieces)

    return {
        text = text,
        tokens = gen_tokens,
        prompt_tokens = n_prompt,
        generated_tokens = n_gen,
        prompt_ms = prompt_ms,
        eval_ms = eval_ms,
        prompt_tps = if prompt_ms > 0 then (n_prompt / (prompt_ms / 1000)) else 0,
        eval_tps = if eval_ms > 0 then (n_gen / (eval_ms / 1000)) else 0,
        stopped_by = stopped_by,
    }
end

function Context.isFreed(self: Context): boolean
    return self._freed
end

function Context.rawPtr(self: Context): CPointer
    assert(not self._freed, "Context has been freed")
    return self._ptr
end

function Context.free(self: Context): ()
    if not self._freed then
        self._freed = true
        self._raw.llama_batch_ext_free(self._batch)
        self._raw.llama_free(self._ptr)
    end
end

return Context

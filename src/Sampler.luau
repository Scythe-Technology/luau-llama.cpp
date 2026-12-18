--!strict
--!optimize 2

local native = require("./native")

export type CPointer = native.CPointer

export type SamplerOptions = {
    temperature: number?,
    top_k: number?,
    top_p: number?,
    min_p: number?,
    repeat_penalty: number?,
    frequency_penalty: number?,
    presence_penalty: number?,
    penalty_last_n: number?,
    seed: number?,
    greedy: boolean?,
}

type SamplerImpl = {
    __index: SamplerImpl,
    __tostring: (self: Sampler) -> string,
    new: (raw: native.RawBindings, opts: SamplerOptions?) -> Sampler,
    sample: (self: Sampler, ctx: any, idx: number?) -> number,
    accept: (self: Sampler, token: number) -> (),
    reset: (self: Sampler) -> (),
    isFreed: (self: Sampler) -> boolean,
    rawPtr: (self: Sampler) -> CPointer,
    free: (self: Sampler) -> (),
}

export type Sampler = setmetatable<{
    _raw: native.RawBindings,
    _ptr: CPointer,
    _freed: boolean,
}, SamplerImpl>

local Sampler = {} :: SamplerImpl
Sampler.__index = Sampler

function Sampler.__tostring(self: Sampler): string
    return if self._freed then "Sampler<freed>" else "Sampler<active>"
end

function Sampler.new(raw: native.RawBindings, opts: SamplerOptions?): Sampler
    local o: SamplerOptions = opts or {}

    local chain_params: buffer = raw.llama_sampler_chain_default_params()
    local chain: CPointer = raw.llama_sampler_chain_init(chain_params)
    if native.isNull(chain) then
        error("llama_sampler_chain_init returned NULL")
    end

    if o.repeat_penalty ~= nil or o.frequency_penalty ~= nil or o.presence_penalty ~= nil then
        raw.llama_sampler_chain_add(
            chain,
            raw.llama_sampler_init_penalties(
                o.penalty_last_n or 64,
                o.repeat_penalty or 1.0,
                o.frequency_penalty or 0.0,
                o.presence_penalty or 0.0
            )
        )
    end

    local is_greedy: boolean = o.greedy == true or (o.temperature ~= nil and o.temperature <= 0)
    if is_greedy then
        raw.llama_sampler_chain_add(chain, raw.llama_sampler_init_greedy())
    else
        if o.top_k ~= nil and o.top_k > 0 then
            raw.llama_sampler_chain_add(chain, raw.llama_sampler_init_top_k(o.top_k))
        end
        if o.top_p ~= nil and o.top_p < 1.0 then
            raw.llama_sampler_chain_add(chain, raw.llama_sampler_init_top_p(o.top_p, 1))
        end
        if o.min_p ~= nil and o.min_p > 0.0 then
            raw.llama_sampler_chain_add(chain, raw.llama_sampler_init_min_p(o.min_p, 1))
        end
        if o.temperature ~= nil then
            raw.llama_sampler_chain_add(chain, raw.llama_sampler_init_temp(o.temperature))
        end
        raw.llama_sampler_chain_add(chain, raw.llama_sampler_init_dist(o.seed or 0xFFFFFFFF))
    end

    return setmetatable({
        _raw = raw,
        _ptr = chain,
        _freed = false,
    }, Sampler)
end

function Sampler.sample(self: Sampler, ctx: any, idx: number?): number
    assert(not self._freed, "Sampler has been freed")
    assert(not ctx._freed, "Context has been freed")
    return self._raw.llama_sampler_sample(self._ptr, ctx._ptr, idx or -1)
end

function Sampler.accept(self: Sampler, token: number): ()
    assert(not self._freed, "Sampler has been freed")
    self._raw.llama_sampler_accept(self._ptr, token)
end

function Sampler.reset(self: Sampler): ()
    assert(not self._freed, "Sampler has been freed")
    self._raw.llama_sampler_reset(self._ptr)
end

function Sampler.isFreed(self: Sampler): boolean
    return self._freed
end

function Sampler.rawPtr(self: Sampler): CPointer
    assert(not self._freed, "Sampler has been freed")
    return self._ptr
end

function Sampler.free(self: Sampler): ()
    if not self._freed then
        self._freed = true
        self._raw.llama_sampler_free(self._ptr)
    end
end

return Sampler

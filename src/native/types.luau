--!strict
--!optimize 2

local c = zune.c

-- Verified C ABI layouts for llama.cpp (b13385 / libllama 1.2.0)
local ModelTensorBuftOverride = c.struct({
    { pattern = c.types.pointer },
    { buft = c.types.pointer },
})

local ModelParams = c.struct({
    { devices = c.types.pointer }, -- off 0
    { tensor_buft_overrides = c.types.pointer }, -- off 8
    { n_gpu_layers = c.types.int32 }, -- off 16
    { split_mode = c.types.int32 }, -- off 20
    { load_mode = c.types.int32 }, -- off 24
    { lazy_mode = c.types.int32 }, -- off 28
    { main_gpu = c.types.int32 }, -- off 32
    { tensor_split = c.types.pointer }, -- off 40
    { progress_callback = c.types.pointer }, -- off 48
    { progress_callback_user_data = c.types.pointer }, -- off 56
    { kv_overrides = c.types.pointer }, -- off 64
    { vocab_only = c.types.bool }, -- off 72
    { check_tensors = c.types.bool }, -- off 73
    { use_extra_bufts = c.types.bool }, -- off 74
    { no_host = c.types.bool }, -- off 75
    { no_alloc = c.types.bool }, -- off 76
    { load_mtp = c.types.bool }, -- off 77
}) -- size 80

local ContextParams = c.struct({
    { n_ctx = c.types.uint32 }, -- off 0
    { n_batch = c.types.uint32 }, -- off 4
    { n_ubatch = c.types.uint32 }, -- off 8
    { n_seq_max = c.types.uint32 }, -- off 12
    { n_rs_seq = c.types.uint32 }, -- off 16
    { n_outputs_max = c.types.uint32 }, -- off 20
    { n_outputs_max_per_seq = c.types.uint32 }, -- off 24
    { n_threads = c.types.int32 }, -- off 28
    { n_threads_batch = c.types.int32 }, -- off 32
    { ctx_type = c.types.int32 }, -- off 36
    { rope_scaling_type = c.types.int32 }, -- off 40
    { pooling_type = c.types.int32 }, -- off 44
    { attention_type = c.types.int32 }, -- off 48
    { flash_attn_type = c.types.int32 }, -- off 52
    { rope_freq_base = c.types.float }, -- off 56
    { rope_freq_scale = c.types.float }, -- off 60
    { yarn_ext_factor = c.types.float }, -- off 64
    { yarn_attn_factor = c.types.float }, -- off 68
    { yarn_beta_fast = c.types.float }, -- off 72
    { yarn_beta_slow = c.types.float }, -- off 76
    { yarn_orig_ctx = c.types.uint32 }, -- off 80
    { cb_eval = c.types.pointer }, -- off 88
    { cb_eval_user_data = c.types.pointer }, -- off 96
    { type_k = c.types.int32 }, -- off 104
    { type_v = c.types.int32 }, -- off 108
    { moe_cache_size = c.types.usize }, -- off 112
    { moe_cache_cpu_share = c.types.float }, -- off 120
    { abort_callback = c.types.pointer }, -- off 128
    { abort_callback_data = c.types.pointer }, -- off 136
    { embeddings = c.types.bool }, -- off 144
    { offload_kqv = c.types.bool }, -- off 145
    { no_perf = c.types.bool }, -- off 146
    { op_offload = c.types.bool }, -- off 147
    { swa_full = c.types.bool }, -- off 148
    { kv_unified = c.types.bool }, -- off 149
    { samplers = c.types.pointer }, -- off 152
    { n_samplers = c.types.usize }, -- off 160
    { ctx_other = c.types.pointer }, -- off 168
}) -- size 176

local SamplerChainParams = c.struct({
    { no_perf = c.types.bool },
}) -- size 1

local ChatMessage = c.struct({
    { role = c.types.pointer },
    { content = c.types.pointer },
}) -- size 16

local PerfContextData = c.struct({
    { t_start_ms = c.types.double }, -- off 0
    { t_load_ms = c.types.double }, -- off 8
    { t_p_eval_ms = c.types.double }, -- off 16
    { t_eval_ms = c.types.double }, -- off 24
    { n_p_eval = c.types.int32 }, -- off 32
    { n_eval = c.types.int32 }, -- off 36
    { n_reused = c.types.int32 }, -- off 40
    { n_reallocs_same = c.types.int32 }, -- off 44
    { n_reallocs_diff = c.types.int32 }, -- off 48
}) -- size 56

return {
    structs = {
        ModelTensorBuftOverride = ModelTensorBuftOverride,
        ModelParams = ModelParams,
        ContextParams = ContextParams,
        SamplerChainParams = SamplerChainParams,
        ChatMessage = ChatMessage,
        PerfContextData = PerfContextData,
    },

    SplitMode = {
        NONE = 0,
        LAYER = 1,
        ROW = 2,
        TENSOR = 3,
    },

    LoadMode = {
        AUTO = -1,
        NONE = 0,
        MMAP = 1,
        MLOCK = 2,
        MMAP_MLOCK = 3,
        DIRECT_IO = 4,
    },

    LazyMode = {
        OFF = 0,
        AUTO = 1,
        ON = 2,
    },

    ContextType = {
        DEFAULT = 0,
        MTP = 1,
    },

    RopeScalingType = {
        UNSPECIFIED = -1,
        NONE = 0,
        LINEAR = 1,
        YARN = 2,
        LONGROPE = 3,
    },

    PoolingType = {
        UNSPECIFIED = -1,
        NONE = 0,
        MEAN = 1,
        CLS = 2,
        LAST = 3,
        RANK = 4,
    },

    AttentionType = {
        UNSPECIFIED = -1,
        CAUSAL = 0,
        NON_CAUSAL = 1,
    },

    FlashAttnType = {
        AUTO = -1,
        DISABLED = 0,
        ENABLED = 1,
    },

    ProcessType = {
        ENCODE = 0,
        DECODE = 1,
    },

    GgmlType = {
        F32 = 0,
        F16 = 1,
        Q4_0 = 2,
        Q4_1 = 3,
        Q5_0 = 6,
        Q5_1 = 7,
        Q8_0 = 8,
        Q8_1 = 9,
        IQ4_NL = 20,
        BF16 = 30,
        MXFP4 = 39,
        NVFP4 = 40,
        F8_E4M3 = 43,
    },

    LogLevel = {
        NONE = 0,
        DEBUG = 1,
        INFO = 2,
        WARN = 3,
        ERROR = 4,
        CONT = 5,
    },
}

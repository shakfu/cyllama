import platform

import cyllama.llama.llama_cpp as cy

PLATFORM = platform.system()


def test_context(model_path):
    # need to wrap in a thread here.
    cy.llama_backend_init()
    model = cy.LlamaModel(model_path)
    ctx = cy.LlamaContext(model)
    assert ctx.model is model
    assert ctx.n_ctx == 512
    assert ctx.n_batch == 512
    assert ctx.n_ubatch == 512
    assert ctx.n_seq_max == 1
    # State size for an empty context (no tokens evaluated yet)
    assert ctx.get_state_size() == 17
    perf = ctx.get_perf_data()
    assert perf["n_reallocs_same"] == 0 and perf["n_reallocs_diff"] == 0  # nothing decoded yet
    # context params
    cy.llama_backend_free()


def test_context_params():
    params = cy.LlamaContextParams()
    assert params.n_threads == 4
    assert params.n_batch == 2048
    assert params.n_ctx == 512


def test_context_params_set():
    params = cy.LlamaContextParams()
    params.n_threads = 8
    params.n_batch = 1024
    params.n_ctx = 1024
    params.moe_cache_size = 1 << 30
    params.moe_cache_cpu_share = 0.25
    params.moe_cache_host_size = 1 << 31
    params.type_act = 30  # GGML_TYPE_BF16
    params.kv_offload_dir = "/tmp/kv"
    assert params.n_threads == 8
    assert params.n_batch == 1024
    assert params.n_ctx == 1024
    assert params.moe_cache_size == 1 << 30
    assert params.moe_cache_cpu_share == 0.25
    assert params.moe_cache_host_size == 1 << 31
    assert params.type_act == 30
    assert params.kv_offload_dir == "/tmp/kv"
    params.kv_offload_dir = None
    assert params.kv_offload_dir is None

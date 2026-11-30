"""CLI sampler flags, interactive chat passthrough, and llama-server sampling defaults."""

import gc
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import types
from unittest.mock import MagicMock, patch

import pytest
from conftest import DEFAULT_MODEL

import cyllama.llama.cli as cli_mod
import cyllama.llama.llama_cpp as cy
import cyllama.llama.server.python as srv
from cyllama.llama.cli import LlamaCLI, build_sampler
from cyllama.llama.generation import decode_prompt, sample_tokens
from cyllama.llama.server.embedded import EmbeddedServer
from cyllama.llama.server.python import (
    ChatMessage,
    ChatRequest,
    PythonServer,
    RequestError,
    ServerConfig,
    ServerSlot,
    parse_chat_request,
)


@pytest.fixture(scope="module")
def model(model_path):
    m = cy.LlamaModel(model_path, verbose=False)
    yield m
    del m
    gc.collect()


def _cli_args(*extra):
    with patch.object(sys, "argv", ["llama-cli", "-m", "m.gguf", *extra]):
        return LlamaCLI()._parse_args()


def _names(sampler):
    # "?" marks a link without a backend-sampling implementation
    return [sampler.chain_get(i).name().lstrip("?") for i in range(len(sampler))]


# -- 1. cyllama.llama.cli builds the chain from its flags ---------------------

UPSTREAM_ORDER = ["penalties", "top-k", "typical", "top-p", "min-p", "temp-ext"]


def test_cli_default_chain_follows_upstream_order(model):
    # Was a lone greedy link: --temp/--top-k/--top-p/--min-p/--seed were parsed and dropped.
    assert _names(build_sampler(_cli_args(), model.get_vocab(), 512)) == UPSTREAM_ORDER + ["dist"]


def test_cli_temp_zero_is_greedy(model):
    assert _names(build_sampler(_cli_args("--temp", "0"), model.get_vocab(), 512)) == UPSTREAM_ORDER + ["greedy"]


def test_cli_mirostat_replaces_truncation(model):
    vocab = model.get_vocab()
    assert _names(build_sampler(_cli_args("--mirostat", "1"), vocab, 512)) == ["temp", "mirostat"]
    assert _names(build_sampler(_cli_args("--mirostat", "2"), vocab, 512)) == ["temp", "mirostat-v2"]


def test_cli_logit_bias_goes_first(model):
    args = _cli_args("-l", "15043+1", "--logit-bias", "5-2.5")
    assert args.logit_bias == [(15043, 1.0), (5, -2.5)]
    assert _names(build_sampler(args, model.get_vocab(), 512))[0] == "logit-bias"


@pytest.mark.parametrize("bad", ["15043", "x+1", "15043*1", "15043+abc"])
def test_cli_logit_bias_rejects_bad_format(bad, capsys):
    with pytest.raises(SystemExit):
        _cli_args("-l", bad)
    assert "invalid logit bias" in capsys.readouterr().err


def test_cli_repeat_penalty_default_is_upstream():
    assert _cli_args().repeat_penalty == 1.0


def test_cli_seed_reaches_dist(model):
    vocab = model.get_vocab()
    assert build_sampler(_cli_args("--seed", "42"), vocab, 512).get_seed() == 42
    assert build_sampler(_cli_args("--seed", "-1"), vocab, 512).get_seed() != 42  # random, not an error


def _generate(model, args, n=8):
    params = cy.LlamaContextParams()
    params.n_ctx = 256
    params.n_batch = 256
    ctx = cy.LlamaContext(model, params, verbose=False)
    vocab = model.get_vocab()
    tokens = vocab.tokenize("Once upon a time", add_special=True, parse_special=True)
    decode_prompt(ctx, tokens)
    sampler = build_sampler(args, vocab, ctx.n_ctx)
    out = list(sample_tokens(ctx, sampler, vocab, len(tokens), n))
    del sampler, ctx
    gc.collect()
    return out


def test_cli_fixed_seed_reproducible(model):
    args = _cli_args("--seed", "1234", "--temp", "1.5", "--top-k", "0", "--top-p", "1.0", "--min-p", "0")
    assert _generate(model, args) == _generate(model, args)


# -- 2. interactive `cyllama chat` --------------------------------------------


def _make_chat_args(**overrides):
    import argparse

    defaults = dict(
        model="model.gguf",
        prompt=None,
        system=None,
        template=None,
        max_tokens=512,
        temperature=0.8,
        top_k=40,
        top_p=0.95,
        min_p=0.05,
        repeat_penalty=1.1,
        n_gpu_layers=99,
        ctx_size=2048,
        threads=-1,
        threads_batch=-1,
        seed=-1,
        stream=False,
        no_stream=False,
        json=False,
        stats=False,
        verbose=False,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _interactive_argv(**overrides):
    from cyllama.__main__ import cmd_chat

    with patch("cyllama.__main__.sys") as mock_sys, patch("cyllama.llama.chat.main") as chat_main:
        mock_sys.argv = ["cyllama", "chat"]
        assert cmd_chat(_make_chat_args(**overrides)) == 0
    chat_main.assert_called_once()
    return mock_sys.argv


def test_interactive_chat_passes_system_template_verbose():
    argv = _interactive_argv(system="-be terse", template="chatml", verbose=True)
    assert "--system=-be terse" in argv
    assert "--template=chatml" in argv
    assert "--verbose" in argv


def test_interactive_chat_omits_unset_flags():
    argv = _interactive_argv()
    assert not [a for a in argv if a.startswith(("--system", "--template", "--verbose"))]


def test_interactive_chat_json_is_an_error(capsys):
    from cyllama.__main__ import cmd_chat

    with patch("cyllama.llama.chat.main") as chat_main:
        assert cmd_chat(_make_chat_args(json=True)) == 2
    chat_main.assert_not_called()
    assert "--json requires a prompt" in capsys.readouterr().err


def test_chat_main_forwards_to_chat():
    from cyllama.llama import chat as chat_mod

    argv = ["chat", "-m", "m.gguf", "--system=-be terse", "--template=chatml", "--verbose"]
    with (
        patch.object(sys, "argv", argv),
        patch.object(chat_mod, "Chat") as chat_cls,
        patch.object(chat_mod, "disable_logging") as disable,
    ):
        chat_mod.main()
    kwargs = chat_cls.call_args.kwargs
    assert (kwargs["system"], kwargs["template"]) == ("-be terse", "chatml")
    disable.assert_not_called()
    with (
        patch.object(sys, "argv", argv[:3]),
        patch.object(chat_mod, "Chat"),
        patch.object(chat_mod, "disable_logging") as d,
    ):
        chat_mod.main()
    d.assert_called_once()


@pytest.fixture(scope="module")
def chat(model_path):
    from cyllama.llama.chat import Chat

    c = Chat(model_path, ngl=0, n_ctx=512, max_tokens=1, system="Be terse.", template="chatml")
    yield c
    del c
    gc.collect()


def test_chat_system_prompt_survives_clear(chat, monkeypatch):
    assert chat.messages == [{"role": "system", "content": "Be terse."}]
    import cyllama._internal.readline as rl

    monkeypatch.setattr(rl, "setup_history", lambda path: None)  # keep ~/ history untouched
    monkeypatch.setattr(rl, "setup_completer", lambda *a: None)
    chat.messages.append({"role": "user", "content": "hi"})
    inputs = iter(["/clear"])

    def fake_input():
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)
    chat.chat_loop()
    assert chat.messages == [{"role": "system", "content": "Be terse."}]


def test_chat_template_overrides_model_template(chat):
    prompt = chat._apply_template([{"role": "user", "content": "hi"}])
    assert "<|im_start|>user" in prompt  # chatml, not the model's Llama 3 template


# -- 3. server sampling defaults and top_k ------------------------------------

_MSG = {"messages": [{"role": "user", "content": "x"}]}


def test_server_defaults_are_llama_server():
    req = parse_chat_request(dict(_MSG), ServerConfig("m.gguf"))
    assert (req.temperature, req.top_k, req.top_p, req.min_p) == (0.8, 40, 0.95, 0.05)
    assert (ChatRequest(messages=[]).top_k, ChatRequest(messages=[]).top_p) == (40, 0.95)


@pytest.mark.parametrize("top_k", [0, 1, 7])
def test_server_top_k_from_request(top_k):
    assert parse_chat_request({**_MSG, "top_k": top_k}, ServerConfig("m.gguf")).top_k == top_k


@pytest.mark.parametrize("top_k", [-1, 1.5, "5", True])
def test_server_invalid_top_k(top_k):
    with pytest.raises(RequestError, match="top_k"):
        parse_chat_request({**_MSG, "top_k": top_k}, ServerConfig("m.gguf"))


def test_slot_sampler_uses_request_top_k(monkeypatch):
    seen = []
    monkeypatch.setattr(srv, "LlamaContext", lambda *a, **k: MagicMock())
    monkeypatch.setattr(srv, "build_sampler", lambda vocab, config, n_ctx: seen.append((config.top_k, config.top_p)))
    slot = ServerSlot(0, MagicMock(), ServerConfig(model_path="m.gguf"))
    slot.model.get_vocab().tokenize.return_value = []
    list(slot.stream("p", 1, ChatRequest(messages=[ChatMessage("user", "x")], top_k=3, top_p=0.5)))
    assert seen[0] == (40, 0.95)  # construction
    assert seen[-1] == (3, 0.5)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _post(port, payload):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


class _NoModelPython(PythonServer):
    def load_model(self):
        return True


class _NoModelEmbedded(EmbeddedServer):
    def load_model(self):
        return True


def _start(kind, config):
    with_model = config.model_path != "unused.gguf"
    if kind == "python":
        server = PythonServer(config) if with_model else _NoModelPython(config)
        assert server.start()
        return server.stop
    server = EmbeddedServer(config) if with_model else _NoModelEmbedded(config)
    assert server.start()
    loop = threading.Thread(target=server.wait_for_shutdown, daemon=True)
    loop.start()

    def stop():
        server._signal_handler(signal.SIGTERM, None)
        loop.join(timeout=5)
        server.stop()

    return stop


@pytest.fixture
def restore_signals():
    saved = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    yield
    signal.signal(signal.SIGINT, saved[0])
    signal.signal(signal.SIGTERM, saved[1])


@pytest.mark.parametrize("kind", ["python", "embedded"])
def test_server_invalid_top_k_is_400(kind, restore_signals):
    port = _free_port()
    stop = _start(kind, ServerConfig(model_path="unused.gguf", port=port))
    try:
        status, body = _post(port, {**_MSG, "top_k": -1})
    finally:
        stop()
    assert status == 400
    assert "top_k" in body["error"]["message"]


@pytest.mark.parametrize("kind", ["python", "embedded"])
def test_server_top_k_one_ignores_seed(kind, model_path, restore_signals):
    # top_k 1 leaves one candidate, so the seed cannot change the text; ignored top_k let it.
    port = _free_port()
    config = ServerConfig(model_path=model_path, port=port, n_ctx=256, n_batch=256, n_gpu_layers=0)
    stop = _start(kind, config)
    body = {"messages": [{"role": "user", "content": "Write a poem."}], "max_tokens": 12, "temperature": 2.0}
    try:
        texts = {
            _post(port, {**body, "top_k": 1, "seed": seed})[1]["choices"][0]["message"]["content"] for seed in (1, 2, 3)
        }
    finally:
        stop()
        gc.collect()
    assert len(texts) == 1


# -- 4. cyllama.llama.cli: every parsed flag is read ---------------------------
# About 30 flags were parsed and never read. Each is now wired to llama-completion's
# behaviour or removed, so passing a removed flag is a parser error.


REMOVED_FLAGS = [
    ["--chunks", "1"],
    ["--print-freq", "1"],
    ["--threads-batch-infer", "1"],
    ["--tfs", "1"],
    ["-ins"],
    ["--instruct"],
    ["--simple-io"],
    ["--no-cache"],
    ["--timing"],
    ["--log-enable"],
    ["--log-new"],
    ["--log-append"],
    ["--use-jinja"],
]


@pytest.mark.parametrize("flag", REMOVED_FLAGS, ids=lambda f: f[0])
def test_cli_removed_flag_is_rejected(flag, capsys):
    with pytest.raises(SystemExit):
        _cli_args(*flag)
    # argparse reads -ins as -i -n s, so its message is an invalid -n value
    assert "unrecognized arguments" in capsys.readouterr().err or flag == ["-ins"]


def _loaded_params(*flags):
    fake = types.SimpleNamespace(**vars(cy))
    fake.LlamaModel = MagicMock()
    fake.LlamaContext = MagicMock()
    fake.llama_backend_init = fake.ggml_backend_load_all = lambda: None
    with patch.object(cli_mod, "cy", fake), patch.object(cli_mod, "build_sampler"):
        LlamaCLI()._load_model(_cli_args(*flags))
    return fake.LlamaModel.call_args.args[1], fake.LlamaContext.call_args.args[1]


def test_cli_gpu_and_kv_flags_reach_params():
    mp, cp = _loaded_params("-mg", "1", "-sm", "none", "-ts", "3,1", "-nkvo", "--no-flash-attn")
    assert (mp.main_gpu, mp.split_mode, mp.tensor_split[:3]) == (1, 0, [3.0, 1.0, 0.0])
    assert (cp.offload_kqv, cp.flash_attn_type) == (False, 0)


def test_cli_gpu_and_kv_defaults_are_upstream():
    mp, cp = _loaded_params()
    assert (mp.main_gpu, mp.split_mode, mp.tensor_split) == (0, 1, [])
    assert (cp.offload_kqv, cp.flash_attn_type) == (True, -1)
    assert _loaded_params("--split-mode", "tensor")[0].split_mode == 3


@pytest.mark.parametrize("value", ["3,x", ",".join(["1"] * cy.llama_max_devices())])
def test_cli_bad_tensor_split_is_rejected(value):
    with pytest.raises(SystemExit):
        _cli_args("--tensor-split", value)


@pytest.mark.parametrize(
    "flags",
    [
        ["--grp-attn-n", "3"],
        ["--grp-attn-n", "0"],
        ["--prompt-cache-all", "-i"],
        ["--prompt-cache-all", "--interactive-first"],
    ],
)
def test_cli_invalid_combinations_are_rejected(flags):
    with pytest.raises(SystemExit):
        _cli_args(*flags)


def test_cli_flag_aliases():
    a = _cli_args("-sys", "S", "-cnv", "-st", "-r", "A", "-r", "B", "-mli", "-co")
    assert (a.system_prompt, a.conversation, a.single_turn, a.reverse_prompt) == ("S", True, True, ["A", "B"])
    assert (a.multiline_input, a.color) == (True, "on")
    assert _cli_args("--sys", "S").system_prompt == _cli_args("--system-prompt", "S").system_prompt == "S"
    assert _cli_args("-no-cnv").conversation is False and _cli_args().conversation is None
    assert (_cli_args().jinja, _cli_args("--no-jinja").jinja) == (True, False)
    assert (_cli_args("--context-shift").ctx_shift, _cli_args().ctx_shift) == (True, False)


def test_cli_color_resolution(monkeypatch):
    assert cli_mod.color_enabled("on") and not cli_mod.color_enabled("off")
    monkeypatch.setenv("NO_COLOR", "1")
    assert not cli_mod.color_enabled("auto")


# conversation mode and chat templates, on the real model's template


def _chat_cli(model, *flags):
    cli = LlamaCLI()
    cli.model, cli.vocab = model, model.get_vocab()
    return cli, _cli_args(*flags)


def test_cli_conversation_is_auto_with_a_template(model, capsys):
    cli, args = _chat_cli(model, "-sys", "Be terse.")
    prompt, waiting = cli._prepare_prompt(args, "hi")
    assert cli.conversation and not waiting
    assert "enabling conversation mode" in capsys.readouterr().out
    assert "<|start_header_id|>system<|end_header_id|>" in prompt and "Be terse." in prompt
    assert prompt.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
    assert not prompt.startswith("<|begin_of_text|>")  # tokenization adds BOS
    assert [m["role"] for m in cli.chat_msgs] == ["system", "user"]


def test_cli_no_cnv_keeps_raw_prompt(model):
    cli, args = _chat_cli(model, "-no-cnv", "-sys", "ignored")
    assert cli._prepare_prompt(args, "hi") == ("hi", False)
    assert not cli.conversation and cli.chat_msgs == []


def test_cli_conversation_waits_without_prompt(model):
    cli, args = _chat_cli(model)
    assert cli._prepare_prompt(args, "") == ("", True)


def test_cli_in_prefix_disables_template(model):
    cli, args = _chat_cli(model, "--in-prefix", "Q: ")
    assert cli._prepare_prompt(args, "hi") == ("hi", False)
    assert cli.conversation and not cli.enable_chat_template


def test_cli_chat_template_and_jinja(model):
    cli, args = _chat_cli(model, "--chat-template", "chatml")
    assert "<|im_start|>user\nhi<|im_end|>" in cli._prepare_prompt(args, "hi")[0]
    msgs = [{"role": "user", "content": "hi"}]
    jinja_cli, jinja_args = _chat_cli(model)
    c_cli, c_args = _chat_cli(model, "--no-jinja")
    assert "Cutting Knowledge Date" in jinja_cli._chat_apply(jinja_args, msgs, True)  # the GGUF's own template
    assert "Cutting Knowledge Date" not in c_cli._chat_apply(c_args, msgs, True)  # llama.cpp's llama3 formatter


def test_cli_chat_turn_is_the_template_diff(model):
    cli, args = _chat_cli(model)
    cli._chat_add_and_format(args, "user", "hi")
    cli.chat_msgs.append({"role": "assistant", "content": "hello"})
    turn = cli._chat_add_and_format(args, "user", "again")
    assert turn.startswith("<|start_header_id|>user") and "again" in turn and "hello" not in turn
    assert turn.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")


# user input


def _input_cli(conversation=False):
    cli = LlamaCLI()
    cli.vocab = MagicMock()
    cli.vocab.token_bos.return_value = 1
    cli.vocab.token_eot.return_value = 9
    cli.vocab.tokenize.side_effect = lambda text, add_special, parse_special: [len(text)]
    cli.conversation = conversation
    return cli


def _feed_input(monkeypatch, lines):
    it = iter(lines)

    def fake_input():
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)


def test_cli_multiline_input(monkeypatch):
    cli = _input_cli()
    _feed_input(monkeypatch, ["ab\\", "cd"])  # "\" asks for another line
    assert cli._read_input(_cli_args()) == [len("ab\ncd")]
    _feed_input(monkeypatch, ["ab", "cd/"])  # -mli reads until "/"
    assert cli._read_input(_cli_args("-mli")) == [len("ab\ncd")]
    _feed_input(monkeypatch, ["ab", "cd"])
    assert cli._read_input(_cli_args()) == [len("ab")]


def test_cli_in_prefix_bos(monkeypatch):
    cli = _input_cli()
    _feed_input(monkeypatch, ["hi"])
    assert cli._read_input(_cli_args("--in-prefix-bos")) == [1, 2]
    _feed_input(monkeypatch, [""])
    assert cli._read_input(_cli_args("--in-prefix-bos")) == [1]  # empty line returns control


def test_cli_interrupted_reply_gets_eot(monkeypatch):
    cli = _input_cli(conversation=True)
    cli.need_insert_eot = True
    monkeypatch.setattr(cli, "_chat_add_and_format", lambda args, role, text: "formatted")
    _feed_input(monkeypatch, ["hi"])
    assert cli._read_input(_cli_args()) == [9, len("formatted")]
    assert not cli.need_insert_eot


def test_cli_color_marks_user_input(monkeypatch, capsys):
    cli = _input_cli()
    cli.use_color = True
    _feed_input(monkeypatch, ["hi"])
    cli._read_input(_cli_args())
    assert capsys.readouterr().out == "\x1b[1m\x1b[32m\x1b[0m"


def test_cli_eog_in_interactive_mode_injects_reverse_prompt(monkeypatch):
    cli = _input_cli()
    cli.interactive, cli.antiprompts = True, ["User:"]
    cli.vocab.is_eog.return_value = True
    cli.vocab.token_to_piece.return_value = "x"
    cli.ctx = MagicMock(n_ctx=64, n_batch=8)
    cli.sampler = MagicMock()
    cli.sampler.sample.return_value = 2
    monkeypatch.setattr(cli_mod.cy, "llama_batch_get_one", lambda tokens, pos: None)
    cli._generate_text(_cli_args("-n", "4"), [5, 6])
    assert cli.pending == [2, len("User:")]  # EOG and the reverse prompt go in before the next input
    assert cli.chat_msgs == [{"role": "assistant", "content": ""}]


# context shift and self-extend


def _memory_cli(n_ctx, n_past):
    cli = LlamaCLI()
    cli.ctx = MagicMock(n_ctx=n_ctx)
    cli.n_past, cli.history = n_past, list(range(n_past))
    return cli


def test_cli_ctx_shift_keeps_n_keep():
    cli = _memory_cli(16, 15)
    cli.ctx_shift, cli.n_keep = True, 4
    assert cli._make_room(1)
    cli.ctx.memory_seq_rm.assert_called_once_with(0, 4, 9)
    cli.ctx.memory_seq_add.assert_called_once_with(0, 9, 15, -5)
    assert cli.n_past == 10 and cli.history == [0, 1, 2, 3, *range(9, 15)]


def test_cli_full_context_without_shift_stops():
    cli = _memory_cli(16, 15)
    assert not cli._make_room(1) and cli.ctx_full
    cli.ctx.memory_seq_rm.assert_not_called()


def test_cli_self_extend():
    cli = _memory_cli(64, 4)
    cli.ga_n, cli.ga_w = 2, 4
    assert cli._make_room(1)
    cli.ctx.memory_seq_add.assert_any_call(0, 0, 4, 0)
    cli.ctx.memory_seq_div.assert_called_once_with(0, 0, 4, 2)
    cli.ctx.memory_seq_add.assert_any_call(0, 4, 4, -2)
    assert (cli.n_past, cli.ga_i) == (2, 2)


# end to end, with the small default model

needs_model = pytest.mark.skipif(not os.path.exists(DEFAULT_MODEL), reason="Model not found")


def _run_cli(*args, stdin=""):
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "cyllama.llama.cli",
            "-m",
            DEFAULT_MODEL,
            "-ngl",
            "0",
            "-c",
            "256",
            "--temp",
            "0",
            *args,
        ],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert r.returncode == 0, r.stderr
    return r


@needs_model
def test_cli_reverse_prompt_stops_generation():
    out = _run_cli("--log-disable", "-no-cnv", "-p", "Count: 1, 2, 3,", "-n", "40", "-r", " 5").stdout
    assert " 4, 5" in out and " 6" not in out


@needs_model
def test_cli_reverse_prompt_returns_control():
    # -n -1 would otherwise run until the context is full
    out = _run_cli("--log-disable", "-i", "-no-cnv", "-p", "Count: 1, 2, 3,", "-r", " 5").stdout
    assert "EOF by user" in out and " 6" not in out and "context full" not in out


@needs_model
def test_cli_single_turn():
    out = _run_cli("--log-disable", "-st", "-n", "4", stdin="Hi\nAgain\n").stdout
    assert out.count("\n> ") == 1  # one turn, then exit without reading "Again"
    assert _run_cli("--log-disable", "-st", "-n", "4", "-p", "Hi").stdout.count("\n> ") == 0


@pytest.mark.skipif(sys.platform != "linux", reason="ggml and time.monotonic share CLOCK_MONOTONIC only on Linux")
def test_ggml_time_us_is_not_truncated():
    # A 32-bit return type wrapped after ~36 min of uptime and hid the CLI timing line.
    import time

    import cyllama.llama.llama_cpp as cy

    assert abs(cy.ggml_time_us() - time.monotonic_ns() // 1000) < 1_000_000


@needs_model
def test_cli_prompt_cache(tmp_path):
    cache = tmp_path / "prompt.bin"
    base = ("--log-disable", "-no-cnv", "-p", "The capital of France is", "-n", "6", "--prompt-cache", str(cache))
    first = _run_cli(*base).stdout
    assert "saved session" in first and cache.stat().st_size > 0
    data = cache.read_bytes()
    second = _run_cli(*base, "--prompt-cache-ro").stdout
    assert "exact match" in second and "replayed last token" in second

    def text(out):  # the greedy continuation; the timing line after it varies per run
        lines = out.splitlines()
        assert lines[-1].startswith("decoded 6 tokens in ")
        return lines[-2]

    assert text(first).strip() and text(first) == text(second)
    assert cache.read_bytes() == data


@needs_model
def test_cli_prompt_cache_all_resumes(tmp_path):
    cache = tmp_path / "all.bin"
    _run_cli(
        "--log-disable",
        "-no-cnv",
        "-p",
        "The capital of France is",
        "-n",
        "6",
        "--prompt-cache",
        str(cache),
        "--prompt-cache-all",
    )
    out = _run_cli("--log-disable", "-no-cnv", "-n", "4", "--prompt-cache", str(cache)).stdout
    assert "using full prompt from session file" in out


@needs_model
def test_cli_ctx_shift_and_keep():
    base = ("--log-disable", "-no-cnv", "-p", "List of numbers:", "-n", "300")
    assert "context full and context shift is disabled" in _run_cli(*base).stdout
    shifted = _run_cli(*base, "--ctx-shift", "--keep", "-1").stdout
    assert "context full" not in shifted and "n_keep = 5" in shifted
    assert "n_keep = 3" in _run_cli(*base, "--no-jinja", "--keep", "2", "-n", "1").stdout  # +1 for BOS
    assert "n_predict == -2" in _run_cli(*base[:-1], "-2", "--ctx-shift").stdout


@needs_model
def test_cli_logging(tmp_path):
    assert "llama_model_loader" in _run_cli("-no-cnv", "-p", "Hi", "-n", "1").stderr  # upstream logs by default
    assert "llama_model_loader" not in _run_cli("--log-disable", "-no-cnv", "-p", "Hi", "-n", "1").stderr
    log = tmp_path / "llama.log"
    _run_cli("--log-file", str(log), "-no-cnv", "-p", "Hi", "-n", "1")
    assert "llama_model_loader" in log.read_text()


@needs_model
def test_cli_color_on_and_off():
    args = ("--log-disable", "-i", "-no-cnv", "-p", "Hi", "-n", "1")
    assert "\x1b[1m\x1b[32m" in _run_cli(*args, "--color", "on").stdout
    assert "\x1b[" not in _run_cli(*args, "--color", "off").stdout

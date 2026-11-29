#!/usr/bin/env python3
"""
Python CLI implementation of llama.cpp main tool using cyllama wrapper.

This replicates the functionality of build/llama.cpp/tools/completion/completion.cpp
in Python using the cyllama wrapper.
"""

import argparse
import os
import re
import sys
import signal
from typing import Any, Dict, List, Optional, Tuple, cast

from . import llama_cpp as cy
from .token_decoder import TokenDecoder
from ..defaults import LLAMA_DEFAULT_SEED
from ..utils.platform import resolve_n_threads

# llama_split_mode values (llama.h)
SPLIT_MODES = {"none": 0, "layer": 1, "row": 2, "tensor": 3}

# console.cpp's ANSI codes for each display type
_DISPLAY_CODES = {
    "reset": "\x1b[0m",
    "prompt": "\x1b[33m",
    "user_input": "\x1b[1m\x1b[32m",
    "error": "\x1b[1m\x1b[31m",
}


def parse_logit_bias(value: str) -> tuple[int, float]:
    """Parse ``TOKEN_ID(+/-)BIAS``, as llama.cpp's ``--logit-bias``."""
    m = re.fullmatch(r"\s*(\d+)\s*([+-])\s*(\S+)\s*", value)
    try:
        if m is None:
            raise ValueError
        bias = float(m.group(3))
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid logit bias {value!r}, expected TOKEN_ID(+/-)BIAS") from None
    return int(m.group(1)), -bias if m.group(2) == "-" else bias


def parse_tensor_split(value: str) -> List[float]:
    """Parse ``N0,N1,...`` (``,`` or ``/`` separated), as llama.cpp's ``--tensor-split``."""
    parts = re.split(r"[,/]+", value)
    if len(parts) >= cy.llama_max_devices():
        raise argparse.ArgumentTypeError(
            f"got {len(parts)} input configs, but system only has {cy.llama_max_devices()} devices"
        )
    try:
        return [float(p) for p in parts]
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid tensor split {value!r}, expected N0,N1,...") from None


def process_escapes(text: str) -> str:
    """Replace the escape sequences ``-e`` documents."""
    for seq, char in (("\\n", "\n"), ("\\r", "\r"), ("\\t", "\t"), ("\\'", "'"), ('\\"', '"'), ("\\\\", "\\")):
        text = text.replace(seq, char)
    return text


def color_enabled(value: str) -> bool:
    """Resolve ``--color on|off|auto``; auto follows llama.cpp's ``tty_can_use_colors``."""
    if value != "auto":
        return value == "on"
    if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
        return False
    return sys.stdout.isatty() or sys.stderr.isatty()


def read_line(multiline: bool) -> Tuple[str, bool]:
    """Read one line as llama.cpp's ``console::readline_simple``; returns ``(line, read_another)``.

    A trailing ``/`` ends the input; a trailing ``\\`` flips whether another line follows.
    """
    try:
        line = input()
    except EOFError:
        return "", False
    if line:
        if line[-1] == "/":
            return line[:-1] + "\n", False
        if line[-1] == "\\":
            line = line[:-1]
            multiline = not multiline
    return line + "\n", multiline


def build_sampler(args: argparse.Namespace, vocab: cy.LlamaVocab, n_ctx: int) -> cy.LlamaSampler:
    """Build the sampler chain from the CLI flags, in ``common_sampler_init``'s default order.

    Links for samplers this CLI has no flags for (DRY, top-n-sigma, XTC) are omitted.
    """
    params = cy.LlamaSamplerChainParams()
    params.no_perf = args.no_perf
    sampler = cy.LlamaSampler(params)
    seed = args.seed if args.seed >= 0 else LLAMA_DEFAULT_SEED

    if args.logit_bias:
        sampler.add_logit_bias(vocab.n_vocab, args.logit_bias)
    sampler.add_suppress_tokens(vocab)

    if args.mirostat == 0:
        # -1 means the whole context; libllama would clamp it to 0 and disable the link.
        last_n = n_ctx if args.repeat_last_n < 0 else args.repeat_last_n
        sampler.add_penalties(vocab.n_vocab, last_n, args.repeat_penalty, args.frequency_penalty, args.presence_penalty)
        sampler.add_top_k(args.top_k)
        sampler.add_typical(args.typical, 0)
        sampler.add_top_p(args.top_p, 0)
        sampler.add_min_p(args.min_p, 0)
        sampler.add_temp_ext(args.temp, 0.0, 1.0)
        # Upstream switches to greedy only at exactly 0; a negative temp-ext keeps just the top logit.
        if args.temp == 0.0:
            sampler.add_greedy()
        else:
            sampler.add_dist(seed)
    elif args.mirostat == 1:
        sampler.add_temp(args.temp)
        sampler.add_mirostat(vocab.n_vocab, seed, args.mirostat_ent, args.mirostat_lr, 100)
    elif args.mirostat == 2:
        sampler.add_temp(args.temp)
        sampler.add_mirostat_v2(seed, args.mirostat_ent, args.mirostat_lr)
    else:
        raise ValueError(f"unknown mirostat version {args.mirostat}")
    return sampler


class LlamaCLI:
    """Main CLI class that replicates the functionality of llama.cpp main tool."""

    def __init__(self) -> None:
        self.model: Optional[cy.LlamaModel] = None
        self.ctx: Optional[cy.LlamaContext] = None
        self.sampler: Optional[cy.LlamaSampler] = None
        self.vocab: Optional[cy.LlamaVocab] = None
        self.interactive = False
        self.is_interacting = False
        self.need_insert_eot = False
        # Tokens in sequence 0 of the context, and the next position; they
        # differ once group attention (self-extend) compresses positions.
        self.history: List[int] = []
        self.n_past = 0
        # Sampled tokens not yet decoded; decoded before the next input, as upstream.
        self.pending: List[int] = []
        self._first_turn = True
        self.ctx_full = False

        # Settings resolved from the flags in _start; the defaults are upstream's.
        self.n_predict = -1
        self.n_keep = 0
        self.ctx_shift = False
        self.ga_n = 1
        self.ga_w = 512
        self.ga_i = 0
        self.antiprompts: List[str] = []
        self.antiprompt_tokens: List[int] = []
        self.conversation = False
        self.enable_chat_template = True
        self.chat_msgs: List[Dict[str, str]] = []
        self.path_session = ""
        self.session_do_save = False
        self.use_color = False
        self._display = "reset"
        self._log_file: Any = None

        # Performance tracking
        self.t_main_start = 0
        self.n_decode = 0

        # Setup signal handlers
        signal.signal(signal.SIGINT, self._sigint_handler)

    def _sigint_handler(self, signo: int, frame: Any) -> None:
        """Handle SIGINT (Ctrl+C) signals."""
        if signo == signal.SIGINT:
            if not self.is_interacting and hasattr(self, "interactive") and self.interactive:
                self.is_interacting = True
                self.need_insert_eot = True
            else:
                print("\n")
                self._print_performance()
                print("Interrupted by user")
                sys.exit(130)

    def _print_performance(self) -> None:
        """Print performance statistics."""
        if self.t_main_start > 0:
            t_main_end = cy.ggml_time_us()
            elapsed = (t_main_end - self.t_main_start) / 1000000.0
            if elapsed > 0:
                speed = self.n_decode / elapsed
                print(f"decoded {self.n_decode} tokens in {elapsed:.2f} s, speed: {speed:.2f} t/s")

        if self.sampler:
            self.sampler.print_perf_data()
        if self.ctx:
            self.ctx.print_perf_data()

    def _file_exists(self, path: str) -> bool:
        """Check if file exists."""
        return os.path.exists(path)

    def _file_is_empty(self, path: str) -> bool:
        """Check if file is empty."""
        try:
            return os.path.getsize(path) == 0
        except OSError:
            return True

    def _print_usage(self, prog_name: str) -> None:
        """Print usage information."""
        print("\nexample usage:\n")
        print(
            f'\n  text generation:     {prog_name} -m your_model.gguf -p "I believe the meaning of life is" -n 128 -no-cnv\n'
        )
        print(f'\n  chat (conversation): {prog_name} -m your_model.gguf -sys "You are a helpful assistant"\n')
        print()

    def _set_display(self, kind: str) -> None:
        """Switch the output color, as console::set_display; a no-op without --color."""
        if self.use_color and self._display != kind:
            print(_DISPLAY_CODES[kind], end="", flush=True)
            self._display = kind

    def _parse_args(self) -> argparse.Namespace:
        """Parse command line arguments."""
        parser = argparse.ArgumentParser(
            description="Python implementation of llama.cpp main tool",
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )

        # Model parameters
        parser.add_argument("-m", "--model", type=str, required=True, help="model path")
        parser.add_argument(
            "--lora",
            type=str,
            action="append",
            default=[],
            metavar="PATH",
            help="apply a LoRA adapter at scale 1.0 (repeat for multiple adapters)",
        )
        parser.add_argument(
            "--lora-scaled",
            type=str,
            action="append",
            nargs=2,
            default=[],
            metavar=("PATH", "SCALE"),
            help="apply a LoRA adapter with user defined scaling (repeat for multiple adapters)",
        )

        # Context parameters
        parser.add_argument(
            "-c", "--ctx-size", type=int, default=4096, help="size of the prompt context (default: 4096)"
        )
        parser.add_argument(
            "-b", "--batch-size", type=int, default=2048, help="batch size for prompt processing (default: 2048)"
        )
        parser.add_argument(
            "--ubatch", type=int, default=512, help="physical batch size for prompt processing (default: 512)"
        )
        parser.add_argument(
            "--keep",
            type=int,
            default=0,
            help="number of tokens to keep from the initial prompt on a context shift (default: 0, -1 = all)",
        )
        parser.add_argument(
            "-gan", "--grp-attn-n", type=int, default=1, help="group-attention (self-extend) factor (default: 1)"
        )
        parser.add_argument(
            "-gaw",
            "--grp-attn-w",
            type=int,
            default=512,
            help="group-attention (self-extend) width, a multiple of --grp-attn-n (default: 512)",
        )

        # RoPE parameters
        parser.add_argument(
            "--rope-freq-base", type=float, default=0.0, help="RoPE base frequency (default: loaded from model)"
        )
        parser.add_argument(
            "--rope-freq-scale",
            type=float,
            default=0.0,
            help="RoPE frequency scaling factor (default: loaded from model)",
        )
        parser.add_argument(
            "--yarn-ext-factor", type=float, default=-1.0, help="YaRN extrapolation mix factor (default: -1.0)"
        )
        parser.add_argument(
            "--yarn-attn-factor", type=float, default=1.0, help="YaRN magnitude scaling factor (default: 1.0)"
        )
        parser.add_argument(
            "--yarn-beta-fast", type=float, default=32.0, help="YaRN low correction dim (default: 32.0)"
        )
        parser.add_argument("--yarn-beta-slow", type=float, default=1.0, help="YaRN high correction dim (default: 1.0)")
        parser.add_argument("--yarn-orig-ctx", type=int, default=0, help="YaRN original context length (default: 0)")

        # GPU parameters
        parser.add_argument(
            "-ngl", "--n-gpu-layers", type=int, default=-1, help="number of layers to store in VRAM (-1 = use default)"
        )
        parser.add_argument(
            "-mg",
            "--main-gpu",
            type=int,
            default=0,
            help="the GPU to use for the model (with split-mode none), or for intermediate results and KV (with split-mode row) (default: 0)",
        )
        parser.add_argument(
            "-ts",
            "--tensor-split",
            type=parse_tensor_split,
            default=None,
            metavar="N0,N1,...",
            help="fraction of the model to offload to each GPU, comma-separated list of proportions, e.g. 3,1",
        )
        parser.add_argument(
            "-sm",
            "--split-mode",
            type=str,
            default="layer",
            choices=list(SPLIT_MODES),
            help="how to split the model across GPUs (default: layer)",
        )

        # CPU parameters
        parser.add_argument(
            "-t",
            "--threads",
            type=int,
            default=-1,
            help="number of threads to use during computation, -1 = physical cores (default: -1)",
        )
        parser.add_argument(
            "-tb",
            "--threads-batch",
            type=int,
            default=-1,
            help="number of threads to use during batch and prompt processing, -1 = physical cores (default: -1)",
        )
        parser.add_argument(
            "--no-mmap",
            action="store_true",
            help="do not memory-map model (slower load but may reduce pageouts if not using mlock)",
        )
        parser.add_argument(
            "--mlock", action="store_true", help="force system to keep model in RAM rather than swapping or compressing"
        )
        parser.add_argument("--numa", action="store_true", help="attempt optimizations that help on some NUMA systems")

        # Generation parameters
        parser.add_argument(
            "-n",
            "--n-predict",
            type=int,
            default=-1,
            help="number of tokens to predict (default: -1, -1 = infinity, -2 = until context filled)",
        )
        parser.add_argument("--top-k", type=int, default=40, help="top-k sampling (default: 40, 0 = disabled)")
        parser.add_argument("--top-p", type=float, default=0.95, help="top-p sampling (default: 0.95, 1.0 = disabled)")
        parser.add_argument("--min-p", type=float, default=0.05, help="min-p sampling (default: 0.05, 0.0 = disabled)")
        parser.add_argument(
            "--typical",
            type=float,
            default=1.0,
            help="locally typical sampling, parameter p (default: 1.0, 1.0 = disabled)",
        )
        parser.add_argument(
            "--repeat-last-n",
            type=int,
            default=64,
            help="last n tokens to consider for penalize (default: 64, 0 = disabled, -1 = ctx_size)",
        )
        parser.add_argument(
            "--repeat-penalty",
            type=float,
            default=1.0,
            help="penalize repeat sequence of tokens (default: 1.0, 1.0 = disabled)",
        )
        parser.add_argument(
            "--frequency-penalty",
            type=float,
            default=0.0,
            help="repeat alpha frequency penalty (default: 0.0, 0.0 = disabled)",
        )
        parser.add_argument(
            "--presence-penalty",
            type=float,
            default=0.0,
            help="repeat alpha presence penalty (default: 0.0, 0.0 = disabled)",
        )
        parser.add_argument(
            "--mirostat",
            type=int,
            choices=(0, 1, 2),
            default=0,
            help="use Mirostat sampling (default: 0, 0 = disabled, 1 = Mirostat, 2 = Mirostat 2.0)",
        )
        parser.add_argument(
            "--mirostat-lr", type=float, default=0.1, help="Mirostat learning rate, parameter eta (default: 0.1)"
        )
        parser.add_argument(
            "--mirostat-ent", type=float, default=5.0, help="Mirostat target entropy, parameter tau (default: 5.0)"
        )
        parser.add_argument(
            "-l",
            "--logit-bias",
            type=parse_logit_bias,
            action="append",
            default=[],
            help="TOKEN_ID(+/-)BIAS: modifies the likelihood of a token appearing in the completion (repeatable)",
        )
        parser.add_argument("--temp", type=float, default=0.8, help="temperature (default: 0.8)")
        parser.add_argument("--seed", type=int, default=-1, help="random seed (default: -1, use random seed for < 0)")

        # Prompt parameters
        parser.add_argument("-p", "--prompt", type=str, default="", help="prompt")
        parser.add_argument("-f", "--file", type=str, default="", help="prompt file to read from")
        parser.add_argument(
            "-e",
            "--escape",
            action="store_true",
            help="process escapes sequences (\\n, \\r, \\t, \\', \\\", \\\\) in the prompt and user input",
        )
        parser.add_argument(
            "--prompt-cache",
            type=str,
            default="",
            metavar="FNAME",
            help="file to cache prompt state for faster startup (default: none)",
        )
        parser.add_argument(
            "--prompt-cache-all",
            action="store_true",
            help="if specified, saves user input and generations to cache as well (not in interactive mode)",
        )
        parser.add_argument(
            "--prompt-cache-ro", action="store_true", help="if specified, uses the prompt cache but does not update it"
        )
        parser.add_argument("--verbose-prompt", action="store_true", help="print prompt before generation")

        # Interactive parameters
        parser.add_argument("-i", "--interactive", action="store_true", help="run in interactive mode")
        parser.add_argument(
            "--interactive-first", action="store_true", help="run in interactive mode and wait for input right away"
        )
        parser.add_argument(
            "-mli",
            "--multiline-input",
            action="store_true",
            help="allows you to write or paste multiple lines without ending each in '\\'",
        )
        parser.add_argument(
            "-co",
            "--color",
            nargs="?",
            const="on",
            default="auto",
            choices=("on", "off", "auto"),
            help="colorise output to distinguish prompt and user input from generations (default: auto, on for a terminal)",
        )
        parser.add_argument(
            "-r",
            "--reverse-prompt",
            type=str,
            action="append",
            default=[],
            metavar="PROMPT",
            help="halt generation at PROMPT, return control in interactive mode (repeatable)",
        )
        parser.add_argument(
            "--in-prefix",
            type=str,
            default="",
            help="string to prefix user inputs with; disables the chat template (default: empty)",
        )
        parser.add_argument(
            "--in-suffix",
            type=str,
            default="",
            help="string to suffix after user inputs with; disables the chat template (default: empty)",
        )
        parser.add_argument(
            "--in-prefix-bos",
            action="store_true",
            help="prefix BOS to user inputs, preceding the --in-prefix string; disables the chat template",
        )
        parser.add_argument("--display-prompt", action="store_true", help="print the prompt before generation")

        # Chat parameters
        parser.add_argument(
            "--chat-template",
            type=str,
            default="",
            metavar="TEMPLATE",
            help="chat template: a built-in name or, with --jinja, a Jinja template (default: from the model)",
        )
        parser.add_argument(
            "-sys",
            "--sys",
            "--system-prompt",
            dest="system_prompt",
            type=str,
            default="",
            help="system prompt to use with the model in conversation mode",
        )
        parser.add_argument(
            "-cnv",
            "--conversation",
            dest="conversation",
            action="store_const",
            const=True,
            default=None,
            help="run in conversation mode: apply the chat template, enable interactive mode "
            "(default: on if the model has a chat template)",
        )
        parser.add_argument(
            "-no-cnv",
            "--no-cnv",
            "--no-conversation",
            dest="conversation",
            action="store_const",
            const=False,
            help="disable conversation mode",
        )
        parser.add_argument(
            "-st",
            "--single-turn",
            action="store_true",
            help="run conversation for a single turn only, then exit; not interactive if --prompt gives the turn",
        )
        parser.add_argument(
            "--jinja",
            dest="jinja",
            action="store_true",
            default=True,
            help="use the Jinja template engine for chat templates (default)",
        )
        parser.add_argument(
            "--no-jinja",
            dest="jinja",
            action="store_false",
            help="use llama.cpp's built-in chat template formatter instead of Jinja",
        )

        # Other parameters
        parser.add_argument("--embedding", action="store_true", help="run in embedding mode")
        parser.add_argument("--no-display-prompt", action="store_true", help="don't print prompt")
        parser.add_argument(
            "--ctx-shift",
            "--context-shift",
            dest="ctx_shift",
            action="store_true",
            help="when the context is full, discard half of the tokens after --keep and continue",
        )
        parser.add_argument(
            "--no-context-shift", dest="ctx_shift", action="store_false", help="stop when the context is full (default)"
        )
        parser.add_argument(
            "-nkvo", "--no-kv-offload", action="store_true", help="keep the KV cache and KQV ops on the CPU"
        )
        parser.add_argument("--no-flash-attn", action="store_true", help="disable flash attention (default: auto)")
        parser.add_argument("--no-perf", action="store_true", help="disable performance metrics")
        parser.add_argument("--log-disable", action="store_true", help="disable llama.cpp log messages")
        parser.add_argument(
            "--log-file", type=str, default="", metavar="FNAME", help="also write llama.cpp log messages to FNAME"
        )

        args = parser.parse_args()
        if args.grp_attn_n != 1 and (args.grp_attn_n <= 0 or args.grp_attn_w % args.grp_attn_n != 0):
            parser.error("--grp-attn-n must be positive and --grp-attn-w a multiple of it")
        if args.prompt_cache_all and (args.interactive or args.interactive_first):
            parser.error("--prompt-cache-all not supported in interactive mode yet")
        return args

    def _setup_logging(self, args: argparse.Namespace) -> None:
        """Apply --log-disable / --log-file; llama.cpp logs to stderr by default."""
        if args.log_disable:
            cy.disable_logging()
        elif args.log_file:
            # Left open: ggml can log until the process exits.
            log_file = open(args.log_file, "w", encoding="utf-8", buffering=1)
            self._log_file = log_file

            def log(level: int, text: str) -> None:
                sys.stderr.write(text)
                log_file.write(text)

            cy.set_log_callback(log)

    def _load_model(self, args: argparse.Namespace) -> None:
        """Load the model and initialize context."""
        print("llama backend init")

        # Initialize backend
        cy.llama_backend_init()
        if args.numa:
            cy.llama_numa_init(cy.GGML_NUMA_STRATEGY_DISTRIBUTE)

        # Load dynamic backends
        cy.ggml_backend_load_all()

        # Model parameters
        model_params = cy.LlamaModelParams()
        model_params.n_gpu_layers = args.n_gpu_layers
        model_params.main_gpu = args.main_gpu
        model_params.split_mode = SPLIT_MODES[args.split_mode]
        if args.tensor_split:
            model_params.tensor_split = args.tensor_split
        # llama.cpp collapsed the mmap/mlock/direct-io booleans into a single
        # load_mode enum. MLOCK is mlock-without-mmap upstream (LLAMA_LOAD_MODE_MMAP_MLOCK
        # is the combined mode), and --mlock wins over --no-mmap, matching arg.cpp.
        if args.mlock:
            model_params.load_mode = cy.LLAMA_LOAD_MODE_MLOCK
        elif args.no_mmap:
            model_params.load_mode = cy.LLAMA_LOAD_MODE_NONE
        else:
            model_params.load_mode = cy.LLAMA_LOAD_MODE_MMAP

        # Load model
        print("load the model")
        self.model = cy.LlamaModel(args.model, model_params)
        if self.model is None:
            print("error: unable to load model")
            sys.exit(1)

        # Get vocabulary
        self.vocab = self.model.get_vocab()

        # Context parameters
        ctx_params = cy.LlamaContextParams()
        ctx_params.n_ctx = args.ctx_size
        ctx_params.n_batch = args.batch_size
        ctx_params.n_ubatch = args.ubatch
        ctx_params.n_threads = resolve_n_threads(args.threads)
        ctx_params.n_threads_batch = resolve_n_threads(args.threads_batch)
        ctx_params.rope_freq_base = args.rope_freq_base
        ctx_params.rope_freq_scale = args.rope_freq_scale
        ctx_params.yarn_ext_factor = args.yarn_ext_factor
        ctx_params.yarn_attn_factor = args.yarn_attn_factor
        ctx_params.yarn_beta_fast = args.yarn_beta_fast
        ctx_params.yarn_beta_slow = args.yarn_beta_slow
        ctx_params.yarn_orig_ctx = args.yarn_orig_ctx
        ctx_params.no_perf = args.no_perf
        ctx_params.offload_kqv = not args.no_kv_offload
        if args.no_flash_attn:
            ctx_params.flash_attn_type = 0  # LLAMA_FLASH_ATTN_TYPE_DISABLED

        # Create context
        self.ctx = cy.LlamaContext(self.model, ctx_params)

        # Apply LoRA adapters, if any. Adapters attach to the context, not
        # the model weights, so this has to follow context creation.
        adapters = self._load_lora_adapters(args)
        if adapters:
            self.ctx.set_adapters_lora(adapters)
            for adapter, scale in adapters:
                print(f"applied lora adapter at scale {scale}")

        self.sampler = build_sampler(args, self.vocab, self.ctx.n_ctx)

        print(f"sampler seed: {self.sampler.get_seed()}")

    def _load_lora_adapters(self, args: argparse.Namespace) -> List[tuple[Any, float]]:
        """Resolve --lora / --lora-scaled into (adapter, scale) pairs.

        Both flags are repeatable and apply in the order given, --lora
        entries first. Scales are parsed before any adapter file is read so
        a typo fails immediately rather than after a slow load.
        """
        specs = [(path, 1.0) for path in args.lora]
        for path, raw_scale in args.lora_scaled:
            try:
                scale = float(raw_scale)
            except ValueError:
                raise SystemExit(f"error: --lora-scaled scale must be a number, got {raw_scale!r}")
            specs.append((path, scale))

        # Runs after _load_model, which exits if the model failed to load.
        model = cast(Any, self.model)
        return [(model.lora_adapter_init(path), scale) for path, scale in specs]

    def _load_prompt(self, args: argparse.Namespace) -> str:
        """Load prompt from file or use provided prompt."""
        prompt = args.prompt

        if args.file:
            if not self._file_exists(args.file):
                print(f"error: file '{args.file}' does not exist")
                sys.exit(1)

            with open(args.file, "r", encoding="utf-8") as f:
                prompt = f.read()

        if args.escape:
            prompt = process_escapes(prompt)

        return cast(str, prompt)

    def _tokenize_prompt(self, prompt: str) -> List[int]:
        """Tokenize the prompt."""
        if not prompt:
            return []

        assert self.vocab is not None
        return cast(List[int], self.vocab.tokenize(prompt, add_special=True, parse_special=True))

    # -- chat template ---------------------------------------------------------

    def _template_source(self, args: argparse.Namespace) -> str:
        model = cast(Any, self.model)
        return cast(
            str,
            args.chat_template
            or model.get_default_chat_template()
            or model.get_default_chat_template_by_name("tool_use"),
        )

    def _chat_apply(self, args: argparse.Namespace, messages: List[Dict[str, str]], add_ass: bool) -> str:
        """Format ``messages`` with the chat template, as common_chat_templates_apply."""
        model = cast(Any, self.model)
        name = args.chat_template
        src = self._template_source(args)
        if args.jinja and src and name not in cy.chat_builtin_templates():
            from ..api import _apply_jinja_template_standalone, _strip_leading_bos

            try:
                return _strip_leading_bos(model, _apply_jinja_template_standalone(model, src, messages, add_ass))
            except Exception:
                pass  # the vendored jinja2 lacks some of minja's extensions; fall back to the C formatter
        tmpl = (model.get_default_chat_template_by_name(name) or name) if name else src
        msgs = [cy.LlamaChatMessage(role=m["role"], content=m["content"]) for m in messages]
        # llama.cpp formats a model without a template as chatml
        return cast(str, model.chat_apply_template(tmpl or "chatml", msgs, add_ass))

    def _chat_add_and_format(self, args: argparse.Namespace, role: str, content: str) -> str:
        """Append a message and return the text it adds, as common_chat_format_single."""
        add_ass = role == "user"
        past = self.chat_msgs
        new = {"role": role, "content": content}
        fmt_past = self._chat_apply(args, past, False) if past else ""
        fmt_new = self._chat_apply(args, past + [new], add_ass)
        self.chat_msgs.append(new)
        # keep a newline the past messages end with
        lead = "\n" if add_ass and fmt_past.endswith("\n") else ""
        return lead + fmt_new[len(fmt_past) :]

    def _prepare_prompt(self, args: argparse.Namespace, prompt: str) -> Tuple[str, bool]:
        """Resolve conversation mode and format the prompt; returns ``(prompt, waiting_for_first_input)``."""
        has_template = bool(self._template_source(args))
        cnv = has_template if args.conversation is None else args.conversation
        if args.conversation is None and has_template:
            print("chat template is available, enabling conversation mode (disable it with -no-cnv)")
        if cnv and not has_template:
            print(
                "warning: chat template is not available or is not supported. "
                "This may cause the model to output suboptimal responses"
            )
        self.conversation = cnv
        self.enable_chat_template = not (args.in_prefix or args.in_suffix or args.in_prefix_bos)
        if not cnv:
            return prompt, False
        if not self.enable_chat_template:
            print("in-suffix/prefix is specified, chat template will be disabled")
            return prompt, False

        if prompt and not args.system_prompt:
            print(
                "*** User-specified prompt will pre-start conversation, "
                "did you mean to set --system-prompt (-sys) instead?"
            )
        if args.system_prompt:
            self._chat_add_and_format(args, "system", args.system_prompt)
        waiting = not prompt
        if prompt:
            self._chat_add_and_format(args, "user", prompt)
        if self.chat_msgs:
            prompt = self._chat_apply(args, self.chat_msgs, not waiting)
        return prompt, waiting

    # -- prompt cache ----------------------------------------------------------

    def _load_session(self, args: argparse.Namespace) -> List[int]:
        """Load the --prompt-cache state; returns its tokens."""
        path = args.prompt_cache
        if not path:
            return []
        print(f"attempting to load saved session from '{path}'")
        if not self._file_exists(path):
            print("session file does not exist, will create.")
            return []
        if self._file_is_empty(path):
            print("The session file is empty. A new session will be initialized.")
            return []
        ctx = cast(Any, self.ctx)
        try:
            tokens = cast(List[int], ctx.load_state_file(path, ctx.n_ctx))
        except RuntimeError:
            print(f"error: failed to load session file '{path}'")
            sys.exit(1)
        print(f"loaded a session with prompt size of {len(tokens)} tokens")
        return tokens

    def _reuse_session(self, args: argparse.Namespace, session: List[int], tokens: List[int]) -> List[int]:
        """Keep the prefix ``tokens`` shares with the loaded session; returns the tokens left to decode."""
        ctx = cast(Any, self.ctx)
        n_match = 0
        if session:
            for a, b in zip(session, tokens):
                if a != b:
                    break
                n_match += 1
            if not args.prompt and n_match == len(tokens):
                print("using full prompt from session file")
            elif n_match >= len(tokens):
                print("session file has exact match for prompt!")
            elif n_match < len(tokens) // 2:
                print(
                    f"warning: session file has low similarity to prompt ({n_match} / {len(tokens)} tokens); "
                    "will mostly be reevaluated"
                )
            else:
                print(f"session file matches {n_match} / {len(tokens)} tokens of prompt")

            if len(session) > n_match:
                if ctx.memory_seq_rm(-1, max(n_match - 1, 0), -1):
                    session = session[:n_match]
                else:
                    print("warning: unable to reuse common prefix (for example, when the memory is recurrent)")
                    ctx.memory_clear(True)
                    session = []
                    n_match = 0

        self.session_do_save = bool(self.path_session) and n_match < len(tokens) and not args.prompt_cache_ro
        if session and n_match > 0 and n_match == len(session):
            # The state holds the KV of all but the last token and no logits; decode it again.
            ctx.decode(cy.llama_batch_get_one([session[-1]], n_match - 1))
            self.session_do_save = False
            print("replayed last token from session")
        self.history = list(tokens[:n_match])
        self.n_past = n_match
        return tokens[n_match:]

    # -- decoding --------------------------------------------------------------

    def _make_room(self, n: int) -> bool:
        """Shift or self-extend the context before decoding ``n`` tokens; False when it is full."""
        ctx = cast(Any, self.ctx)
        if self.ga_n == 1:
            if self.n_past + n >= ctx.n_ctx:
                if not self.ctx_shift:
                    print("\n\ncontext full and context shift is disabled => stopping")
                    self.ctx_full = True
                    return False
                if self.n_predict == -2:
                    print(f"\n\ncontext full and n_predict == {self.n_predict} => stopping")
                    self.ctx_full = True
                    return False
                n_discard = (self.n_past - self.n_keep) // 2
                ctx.memory_seq_rm(0, self.n_keep, self.n_keep + n_discard)
                ctx.memory_seq_add(0, self.n_keep + n_discard, self.n_past, -n_discard)
                self.n_past -= n_discard
                del self.history[self.n_keep : self.n_keep + n_discard]
                self.path_session = ""  # the state no longer matches the session tokens
        else:
            ga_n, ga_w = self.ga_n, self.ga_w
            while self.n_past >= self.ga_i + ga_w:
                ib = (ga_n * self.ga_i) // ga_w
                bd = (ga_w // ga_n) * (ga_n - 1)
                dd = (ga_w // ga_n) - ib * bd - ga_w
                ctx.memory_seq_add(0, self.ga_i, self.n_past, ib * bd)
                ctx.memory_seq_div(0, self.ga_i + ib * bd, self.ga_i + ib * bd + ga_w, ga_n)
                ctx.memory_seq_add(0, self.ga_i + ib * bd + ga_w, self.n_past + ib * bd, dd)
                self.n_past -= bd
                self.ga_i += ga_w // ga_n
        return True

    def _decode_chunk(self, chunk: List[int]) -> None:
        cast(Any, self.ctx).decode(cy.llama_batch_get_one(chunk, self.n_past))
        self.n_past += len(chunk)
        self.history.extend(chunk)

    def _decode(self, tokens: List[int], save: bool = False) -> bool:
        """Decode ``tokens`` in n_batch chunks; False when the context is full.

        ``save`` writes the prompt cache before the last token, so a reload can replay it for logits.
        """
        n_batch = cast(Any, self.ctx).n_batch
        for i in range(0, len(tokens), n_batch):
            chunk = tokens[i : i + n_batch]
            if not self._make_room(len(chunk)):
                return False
            if save and i + n_batch >= len(tokens) and len(chunk) > 1:
                self._decode_chunk(chunk[:-1])
                cast(Any, self.ctx).save_state_file(self.path_session, self.history + chunk[-1:])
                print(f"saved session before last token to {self.path_session}, n_tokens = {len(self.history) + 1}")
                chunk = chunk[-1:]
            self._decode_chunk(chunk)
        return True

    def _is_antiprompt(self) -> bool:
        """True when the output ends with a reverse prompt, checked as completion.cpp does."""
        if not self.antiprompts:
            return False
        vocab = cast(Any, self.vocab)
        tail = (self.history + self.pending)[-32:]
        last_output = "".join(vocab.token_to_piece(t, special=True) for t in tail)
        # Non-interactive output may tokenize the reverse prompt with a following character.
        pad = 0 if self.interactive else 2
        for antiprompt in self.antiprompts:
            if last_output.find(antiprompt, max(len(last_output) - len(antiprompt) - pad, 0)) != -1:
                return True
        return bool(last_output) and bool(tail) and tail[-1] in self.antiprompt_tokens

    def _feed(self, args: argparse.Namespace, prompt_tokens: List[int]) -> bool:
        """Decode pending tokens and ``prompt_tokens``; False when the context is full."""
        if self._first_turn and not prompt_tokens and not self.history:
            vocab = self.vocab
            assert vocab is not None
            if vocab.get_add_bos():
                prompt_tokens = [vocab.token_bos()]
            else:
                print("input is empty")
                sys.exit(-1)

        ctx = self.ctx
        assert ctx is not None

        # The initial prompt must fit; later input relies on the context shift.
        n_total = len(self.history) + len(prompt_tokens)
        if self._first_turn and n_total > ctx.n_ctx - 4:
            print(f"prompt is too long ({n_total} tokens, max {ctx.n_ctx - 4})")
            sys.exit(1)
        self._first_turn = False

        vocab = self.vocab
        assert vocab is not None

        # Start timing
        self.t_main_start = cy.ggml_time_us()

        tokens = self.pending + prompt_tokens
        self.pending = []
        save, self.session_do_save = self.session_do_save, False
        try:
            if not self._decode(tokens, save=save):
                return False
        except ValueError as e:
            print(f"error: {e}")
            sys.exit(1)

        if args.verbose_prompt:
            print(f"prompt: '{vocab.detokenize(prompt_tokens)}'")
            print(f"number of tokens in prompt = {len(prompt_tokens)}")
            for i, token in enumerate(prompt_tokens):
                piece = vocab.token_to_piece(token, special=False)
                print(f"{token:6d} -> '{piece}'")
            print()

        # Print prompt if requested
        if args.display_prompt and not args.no_display_prompt:
            self._set_display("prompt")
            print(vocab.detokenize(prompt_tokens), end="", flush=True)
            self._set_display("reset")
        return True

    def _generate_text(self, args: argparse.Namespace, prompt_tokens: List[int]) -> str:
        """Decode ``prompt_tokens`` and sample a reply.

        Existing tests construct a ``LlamaCLI`` with only some of
        ``vocab``/``ctx``/``sampler`` populated to exercise the early
        sys.exit paths, so each attribute is narrowed inline at the
        point of first use rather than asserted up front.
        """
        if not self._feed(args, prompt_tokens):
            return ""
        ctx, vocab, sampler = self.ctx, self.vocab, self.sampler
        assert ctx is not None and vocab is not None and sampler is not None

        response: str = ""
        decoder = TokenDecoder(vocab)
        n_remain = args.n_predict  # negative never reaches 0
        # A prompt ending in a reverse prompt hands control back before sampling.
        stop = self._is_antiprompt()
        try:
            while n_remain != 0 and not stop and not self.is_interacting:
                # The last sampled token is decoded here, after its stop checks, as upstream.
                if self.pending:
                    if not self._decode(self.pending):
                        break
                    self.pending = []
                token = sampler.sample(ctx, -1)
                n_remain -= 1
                self.pending = [token]
                if vocab.is_eog(token):
                    if self.interactive:
                        if self.antiprompts:
                            self.pending += vocab.tokenize(self.antiprompts[0], add_special=False, parse_special=True)
                        if self.enable_chat_template:
                            self.chat_msgs.append({"role": "assistant", "content": response})
                    break
                piece = decoder.decode(token)
                response += piece
                print(piece, end="", flush=True)
                self.n_decode += 1
                stop = self._is_antiprompt()
        except ValueError as e:
            print(f"error: {e}")

        tail = decoder.flush()
        response += tail
        print(tail)  # also ends the generation line

        # Print performance
        self._print_performance()

        return response

    def _read_input(self, args: argparse.Namespace) -> Optional[List[int]]:
        """Read one user turn and return its tokens; None at EOF."""
        vocab = cast(Any, self.vocab)
        tokens: List[int] = []
        if self.conversation:
            print("\n> ", end="", flush=True)
        if args.in_prefix_bos:
            tokens.append(vocab.token_bos())
        if args.in_prefix and not self.conversation:
            print(args.in_prefix, end="", flush=True)

        self._set_display("user_input")
        buffer, more = "", True
        while more:
            line, more = read_line(args.multiline_input)
            buffer += line
        self._set_display("reset")

        if not buffer:  # Ctrl+D on an empty line
            print("EOF by user")
            return None
        if buffer.endswith("\n"):
            buffer = buffer[:-1]
        if not buffer:  # Return on an empty line hands control back to the model
            return tokens

        if args.in_suffix and not self.conversation:
            print(args.in_suffix, end="", flush=True)
        if args.escape:
            buffer = process_escapes(buffer)
        format_chat = self.conversation and self.enable_chat_template
        user_inp = self._chat_add_and_format(args, "user", buffer) if format_chat else buffer

        def tok(text: str, parse_special: bool) -> List[int]:
            return cast(List[int], vocab.tokenize(text, add_special=False, parse_special=parse_special)) if text else []

        # Ctrl+C cut the model's reply short; close its turn
        if self.need_insert_eot and format_chat:
            eot = vocab.token_eot()
            tokens.append(eot if eot != -1 else vocab.token_eos())
            self.need_insert_eot = False
        return tokens + tok(args.in_prefix, True) + tok(user_inp, format_chat) + tok(args.in_suffix, True)

    def _interactive_mode(
        self, args: argparse.Namespace, prompt_tokens: Optional[List[int]] = None, wait_first: bool = False
    ) -> None:
        """Run in interactive mode; ``wait_first`` reads input before generating from the prompt."""
        print("== Running in interactive mode. ==")
        print(" - Press Ctrl+C to interject at any time.")
        if args.multiline_input:
            print(" - To return control to the AI, end your input with '\\'.")
            print(" - To return control without starting a new line, end your input with '/'.")
        else:
            print(" - Press Return to return control to the AI.")
            print(" - To return control without starting a new line, end your input with '/'.")
            print(" - If you want to submit another line, end your input with '\\'.")
        if self.conversation and self.enable_chat_template and not args.system_prompt:
            print(" - Not using system message. To change it, set a different value via -sys PROMPT")
        print()

        self.interactive = True
        prompt_tokens = prompt_tokens or []
        if wait_first:
            # The prompt (or BOS) goes in before the first input, unless a chat waits for its first message.
            if prompt_tokens or not (self.conversation and self.enable_chat_template):
                if not self._feed(args, prompt_tokens):
                    return
        else:
            self._generate_text(args, prompt_tokens)

        while not self.ctx_full:
            self.is_interacting = True
            tokens = self._read_input(args)
            if tokens is None:
                break
            self.is_interacting = False
            self._generate_text(args, tokens)
            if self.conversation and args.single_turn:
                break

    def run(self) -> int:
        """Main entry point."""
        args = self._parse_args()

        # Handle embedding mode
        if args.embedding:
            print("************")
            print("please use the 'embedding' tool for embedding calculations")
            print("************")
            return 0

        # Validate context size
        if args.ctx_size != 0 and args.ctx_size < 8:
            print("warning: minimum context size is 8, using minimum size.")
            args.ctx_size = 8

        try:
            self._setup_logging(args)
        except OSError as e:
            print(f"error: cannot open log file: {e}")
            return 1

        # Load model
        self._load_model(args)
        return self._start(args)

    def _start(self, args: argparse.Namespace) -> int:
        """Resolve the prompt, conversation mode and prompt cache, then generate."""
        vocab = cast(Any, self.vocab)
        self.use_color = color_enabled(args.color)
        self.n_predict = args.n_predict
        self.ctx_shift = args.ctx_shift
        self.ga_n, self.ga_w = args.grp_attn_n, args.grp_attn_w
        self.antiprompts = list(args.reverse_prompt)
        for antiprompt in self.antiprompts:
            ids = vocab.tokenize(antiprompt, add_special=False, parse_special=True)
            if len(ids) == 1:
                self.antiprompt_tokens.append(ids[0])

        self.path_session = args.prompt_cache
        session = self._load_session(args)

        raw_prompt = self._load_prompt(args)
        prompt, waiting = self._prepare_prompt(args, raw_prompt)
        if args.interactive_first or prompt or not session:
            tokens = self._tokenize_prompt(prompt)
        else:
            tokens = list(session)
        n_tokens = len(tokens)
        tokens = self._reuse_session(args, session, tokens)

        add_bos = int(vocab.get_add_bos() and not args.jinja)
        self.n_keep = n_tokens if args.keep < 0 or args.keep > n_tokens else args.keep + add_bos

        interactive = args.interactive or args.interactive_first
        if self.conversation:
            interactive = not (args.single_turn and raw_prompt)
            # A chat answers its -p turn first and otherwise waits for one.
            wait_first = waiting or not prompt
        else:
            wait_first = args.interactive_first

        ctx = cast(Any, self.ctx)
        print(
            f"generate: n_ctx = {ctx.n_ctx}, n_batch = {args.batch_size}, n_predict = {args.n_predict}, n_keep = {self.n_keep}"
        )

        if interactive:
            self._interactive_mode(args, tokens, wait_first)
        else:
            self._generate_text(args, tokens)

        if self.path_session and args.prompt_cache_all and not args.prompt_cache_ro:
            print(f"\nsaving final output to session file '{self.path_session}'")
            ctx.save_state_file(self.path_session, self.history + self.pending)
        return 0


def main() -> None:
    """Main entry point for the CLI."""
    cli = LlamaCLI()
    sys.exit(cli.run())


if __name__ == "__main__":
    main()

"""`scripts/manage.py` options attach to subcommands, not to helper methods."""

from test_manage_env_flags import manage


def test_options_only_on_subcommands():
    stray = [n for n, f in vars(manage.Application).items() if hasattr(f, "options") and not n.startswith("do_")]
    assert stray == []


def test_clean_accepts_reset():
    flags = {a for args, _ in manage.Application._argparse_subcmds["clean"]["options"] for a in args}
    assert {"--reset", "--verbose"} <= flags

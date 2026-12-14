"""Compatibility entry point for the canonical GPT-5.5 binding pipeline.

The former standalone Qwen2.5-VL implementation duplicated the binding prompt
and compiler and could diverge from the paper-facing implementation.  Keep the
old command name as an alias, but route every invocation through run_memory.
"""

if __package__:
    from .run_memory import main
else:
    from run_memory import main


if __name__ == "__main__":
    main()

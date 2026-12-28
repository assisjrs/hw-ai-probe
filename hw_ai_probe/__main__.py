"""python -m hw_ai_probe <verb> <resource> ...   (or hw-ai-probe, once installed). get/describe/scan devices and run benchmark."""
import sys

from hw_ai_probe import VERSION, commands
from hw_ai_probe.console import Console
from hw_ai_probe.inventory import collect as default_collect


def console(collect=None):
    con = Console('hw-ai-probe', VERSION, 'AI hardware inventory and benchmark, vendor-agnostic (it measures; the program that uses the library decides)',
                  aliases=('hw',))
    commands.register(con, collect or default_collect)
    commands.register_config(con)
    commands.register_usage(con, collect or default_collect)
    commands.register_sentinel(con)
    commands.register_smoke(con)
    return con


def main(argv=None):
    return console().run(argv)


if __name__ == '__main__': sys.exit(main())

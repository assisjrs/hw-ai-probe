"""python -m hw_ai_probe <verbo> <recurso> ...   (ou hw-ai-probe, instalado). get/describe/scan devices e run benchmark."""
import sys

from hw_ai_probe import VERSAO, commands
from hw_ai_probe.console import Console
from hw_ai_probe.inventory import levantar as levantar_padrao


def console(levantar=None):
    con = Console('hw-ai-probe', VERSAO, 'AI hardware inventory and benchmark, vendor-agnostic (it measures; the program that uses the library decides)',
                  apelidos=('hw',))
    commands.registrar(con, levantar or levantar_padrao)
    commands.registrar_config(con)
    commands.registrar_uso(con)
    commands.registrar_sentinela(con)
    return con


def main(argv=None):
    return console().rodar(argv)


if __name__ == '__main__': sys.exit(main())

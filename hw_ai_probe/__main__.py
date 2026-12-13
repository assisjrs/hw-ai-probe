"""python -m hw_ai_probe <verbo> <recurso> ...   (ou hw-ai-probe, instalado). get/describe/scan devices e run benchmark."""
import sys

from hw_ai_probe import VERSAO, comandos
from hw_ai_probe.console import Console
from hw_ai_probe.inventario import levantar as levantar_padrao


def console(levantar=None):
    con = Console('hw-ai-probe', VERSAO, 'AI hardware inventory and benchmark, vendor-agnostic (it measures; the program that uses the library decides)',
                  apelidos=('hw',))
    comandos.registrar(con, levantar or levantar_padrao)
    comandos.registrar_config(con)
    comandos.registrar_uso(con)
    comandos.registrar_sentinela(con)
    return con


def main(argv=None):
    return console().rodar(argv)


if __name__ == '__main__': sys.exit(main())

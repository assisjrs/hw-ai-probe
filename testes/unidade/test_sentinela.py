"""Sentinela: sensores do tempo gasto na execução que dizem se ela ficou travada, os erros que deram e logs auditáveis por uma IA
(health check). Um módulo isolado da lib: cada execução vira
eventos num log JSONL em inglês (start, heartbeat, end, error), no arquivo que quem chama mandar; a saúde sai da leitura do log."""
import json, subprocess, sys

import pytest

from hw_ai_probe import sentinela as s


class Relogio:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t


@pytest.fixture
def relogio(): return Relogio()


def _eventos(arq): return [json.loads(l) for l in open(arq, encoding='utf-8')]


def test_uma_execucao_que_termina_bem_deixa_inicio_batimento_e_fim(tmp_path, relogio):
    log = tmp_path / 'runs.jsonl'
    with s.Execucao(str(log), 'job-1', task='task-a', device='gpu.0', expected_s=60, relogio=relogio) as ex:
        relogio.t += 10; ex.batimento('frame 10/49')
        relogio.t += 20
    ev = _eventos(log)
    assert [e['event'] for e in ev] == ['start', 'heartbeat', 'end']
    assert ev[0] == {'event_at': ev[0]['event_at'], 'run': 'job-1', 'event': 'start', 'task': 'task-a', 'device': 'gpu.0', 'expected_s': 60, 'pid': ev[0]['pid'],
                     'pid_started_at': ev[0]['pid_started_at']}
    assert ev[1]['message'] == 'frame 10/49' and ev[1]['elapsed_s'] == 10
    assert ev[2]['status'] == 'ok' and ev[2]['elapsed_s'] == 30


def test_erro_classificado_e_relancado(tmp_path, relogio):
    log = tmp_path / 'runs.jsonl'
    with pytest.raises(RuntimeError):
        with s.Execucao(str(log), 'x', relogio=relogio):
            raise RuntimeError('CUDA out of memory. Tried to allocate 2.00 GiB')
    fim = _eventos(log)[-1]
    assert fim['event'] == 'error' and fim['error_class'] == 'out_of_memory' and 'CUDA out of memory' in fim['message']


@pytest.mark.parametrize('texto, classe', [
    ('MemoryError', 'out_of_memory'), ('RuntimeError: CUDA error: out of memory', 'out_of_memory'),
    ('std::bad_alloc', 'out_of_memory'), ('FileNotFoundError: [Errno 2] No such file', 'missing_file'),
    ('device lost (nvlddmkm)', 'device_lost'), ('CUDA error: an illegal memory access', 'device_error'),
    ('TimeoutError: passed 240 s', 'timeout'), ('KeyboardInterrupt', 'interrupted'), ('ValueError: bad', 'unknown')])
def test_classes_de_erro(texto, classe):
    assert s.classificar(texto) == classe


def test_saude_le_o_log_e_diz_o_estado_de_cada_execucao(tmp_path, relogio):
    log = str(tmp_path / 'runs.jsonl')
    with s.Execucao(log, 'ok-1', expected_s=10, relogio=relogio): relogio.t += 5
    try:
        with s.Execucao(log, 'erro-1', relogio=relogio): raise MemoryError()
    except MemoryError: pass
    viva = s.Execucao(log, 'viva-1', expected_s=100, batimento_max_s=30, relogio=relogio); viva.__enter__()
    parada = s.Execucao(log, 'parada-1', expected_s=1000, batimento_max_s=30, relogio=relogio); parada.__enter__()
    lenta = s.Execucao(log, 'lenta-1', expected_s=10, batimento_max_s=600, relogio=relogio); lenta.__enter__()
    relogio.t += 40; viva.batimento()
    saude = {r['run']: r for r in s.saude(log, agora=relogio())}
    assert saude['ok-1']['status'] == 'ok' and saude['ok-1']['elapsed_s'] == 5
    assert saude['erro-1']['status'] == 'error' and saude['erro-1']['error_class'] == 'out_of_memory'
    assert saude['viva-1']['status'] == 'running'
    assert saude['parada-1']['status'] == 'stalled' and 'no heartbeat' in saude['parada-1']['problem']
    assert saude['lenta-1']['status'] == 'stalled' and 'expected' in saude['lenta-1']['problem']   # 40 s com 10 previstos


def test_saude_de_log_que_nao_existe_e_vazia(tmp_path):
    assert s.saude(str(tmp_path / 'nada.jsonl')) == []


def test_linha_quebrada_no_log_nao_derruba_a_leitura(tmp_path, relogio):
    log = tmp_path / 'runs.jsonl'
    with s.Execucao(str(log), 'a', relogio=relogio): pass
    with open(log, 'a', encoding='utf-8') as f: f.write('{quebrada\n')
    assert [r['run'] for r in s.saude(str(log), agora=relogio())] == ['a']


def test_eventos_de_uma_execucao(tmp_path, relogio):
    log = str(tmp_path / 'runs.jsonl')
    with s.Execucao(log, 'a', relogio=relogio): pass
    with s.Execucao(log, 'b', relogio=relogio): pass
    assert [e['run'] for e in s.eventos(log, 'b')] == ['b', 'b']


def test_vigiar_processo_marca_o_batimento_pela_saida_e_o_codigo(tmp_path):
    """um comando de fora: cada linha da saída é um sinal de vida; código diferente de zero vira erro classificado pela saída"""
    log = str(tmp_path / 'runs.jsonl')
    cod = s.vigiar_processo(log, 'proc-ok', [sys.executable, '-c', 'print("um"); print("dois")'], expected_s=30)
    assert cod == 0 and [e['event'] for e in s.eventos(log, 'proc-ok')] == ['start', 'process', 'heartbeat', 'heartbeat', 'end']   # o pid do filho
    cod = s.vigiar_processo(log, 'proc-erro', [sys.executable, '-c', 'import sys; print("CUDA out of memory"); sys.exit(3)'])
    fim = s.eventos(log, 'proc-erro')[-1]
    assert cod == 3 and fim['event'] == 'error' and fim['error_class'] == 'out_of_memory' and fim['exit_code'] == 3


def test_vigiar_processo_encerra_pelo_pid_o_que_passa_do_limite(tmp_path):
    log = str(tmp_path / 'runs.jsonl')
    cod = s.vigiar_processo(log, 'preso', [sys.executable, '-c', 'import time; time.sleep(30)'], timeout_s=1)
    fim = s.eventos(log, 'preso')[-1]
    assert cod == s.CODIGO_TEMPO_ESGOTADO and fim['error_class'] == 'timeout'


def test_sem_estado_nada_e_gravado_fora_do_log(tmp_path, relogio):
    with s.Execucao(str(tmp_path / 'runs.jsonl'), 'a', relogio=relogio): pass
    assert sorted(p.name for p in tmp_path.iterdir()) == ['runs.jsonl']


def test_vigiar_processo_repassa_a_saida_quando_pedem(tmp_path):
    """num comando vigiado, a saída do programa continua aparecendo para quem chamou"""
    vistas = []
    s.vigiar_processo(str(tmp_path / 'runs.jsonl'), 'eco', [sys.executable, '-c', 'print("oi"); print("tchau")'], eco=vistas.append)
    assert vistas == ['oi', 'tchau']


def test_vigiar_processo_com_arquivo_de_saida_separa_o_resultado_do_log(tmp_path):
    """o programa que escreve o RESULTADO no stdout (llama-bench -o json) e o log no stderr: o resultado vai inteiro
    para o arquivo; o log é que serve de sinal de vida (e de eco); o erro é classificado pelo log"""
    log, saida, eco = str(tmp_path / 'runs.jsonl'), tmp_path / 'resultado.json', []
    prog = 'import sys, json; print("carregando", file=sys.stderr); print(json.dumps({"ok": 1})); print("pronto", file=sys.stderr)'
    cod = s.vigiar_processo(log, 'com-arquivo', [sys.executable, '-c', prog], arquivo_saida=str(saida), eco=eco.append)
    assert cod == 0 and json.loads(saida.read_text(encoding='utf-8')) == {'ok': 1} and eco == ['carregando', 'pronto']
    prog = 'import sys; print("{}"); print("CUDA out of memory", file=sys.stderr); sys.exit(2)'
    assert s.vigiar_processo(log, 'com-arquivo-erro', [sys.executable, '-c', prog], arquivo_saida=str(saida)) == 2
    assert s.eventos(log, 'com-arquivo-erro')[-1]['error_class'] == 'out_of_memory'


# ---------------- a execução cujo processo morreu por fora não fica 'running' para sempre ----------------
def test_o_inicio_grava_o_pid_e_o_processo_vigiado_tambem(tmp_path):
    import os
    log = str(tmp_path / 'runs.jsonl')
    with s.Execucao(log, 'aqui'): pass
    assert _eventos(log)[0]['pid'] == os.getpid()
    s.vigiar_processo(log, 'filho', [sys.executable, '-c', 'print(1)'])
    ev = [e for e in _eventos(log) if e['run'] == 'filho']
    assert any(e['event'] == 'process' and e['pid'] != os.getpid() for e in ev)


def test_processo_que_sumiu_sem_fim_vira_lost(tmp_path, relogio):
    log = str(tmp_path / 'runs.jsonl')
    s._gravar(log, {'event_at': '2026-12-11T10:00:00+00:00', 'run': 'sumiu', 'event': 'start', 'pid': 111})
    s._gravar(log, {'event_at': '2026-12-11T10:00:01+00:00', 'run': 'sumiu', 'event': 'process', 'pid': 222})
    s._gravar(log, {'event_at': '2026-12-11T10:00:00+00:00', 'run': 'vivo', 'event': 'start', 'pid': 333})
    s._gravar(log, {'event_at': '2026-12-11T10:00:00+00:00', 'run': 'antigo', 'event': 'start'})                 # log antigo, sem pid
    r = {x['run']: x for x in s.saude(log, agora=s._t('2026-12-11T10:05:00+00:00'), vivo=lambda pid, inicio=None: pid == 333)}
    assert r['sumiu']['status'] == 'lost' and '222' in r['sumiu']['problem']
    assert r['vivo']['status'] == 'running' and r['antigo']['status'] == 'running'

# ADR-0029: O motor de vídeo de cada chip é medido pelo ffmpeg

Data: 2026-12-23

## Status
Aceito

## Contexto
GPUs têm um circuito próprio para comprimir e ler vídeo, que os TOPS não mostram. Cada fabricante tem a sua interface; o ffmpeg fala com
todas e costuma já estar instalado em quem trabalha com vídeo.

## Decisão
- `run benchmark video` usa o ffmpeg encontrado no PATH, como a lib já faz com o `nvidia-smi` e o `vulkaninfo`; sem ele, um erro diz o
  que instalar. Nada é baixado (ADR-0003).
- O clipe é sintético, 1080p, feito na hora e apagado no fim. Ele ocupa cerca de 200 MB e fica na pasta que quem chama indica
  (`--folder`, obrigatória, como no `run benchmark disk`): a lib só grava onde mandam. Todo codificador recebe a mesma taxa de bits, para comparar velocidade com
  o mesmo tamanho.
- O clipe comprimido é comparado com o original (SSIM, mínimo de 90%). Todos os chips leem o mesmo arquivo, e cada quadro lido tem de ser
  igual ao que a CPU lê (MD5).
- O quadro lido tem de sair da memória do chip: assim um decodificador que caiu para a CPU falha, em vez de passar pelo chip.
- Um codec que o chip não tem fica `null`, com a razão no `check`, sem reprovar a medida (a regra da ADR-0017).
- O tempo é o que o próprio ffmpeg conta (`-benchmark`), sem a abertura do programa.
- Onde o motor pegaria a primeira placa que encontra (Quick Sync e VA-API), o ffmpeg recebe no Linux o nó de renderização do endereço
  PCI da placa; sem ele, a placa sai com `problem`, em vez de receber os números de outra. No Windows o número do adaptador não serve:
  ele muda com a ordem em que o processo carregou os drivers (a mesma placa foi 1 num processo e 0 em outro), e o motor não abria. Lá
  o Quick Sync abre sozinho a única placa do seu fabricante; com duas, as duas saem com `problem`.
- O quadro vai da RAM direto para o codificador. Enviar o quadro para o chip num passo separado (`hwupload`) falhou numa placa que
  codifica sem ele (Windows 11, driver 32.0.101.9150, ffmpeg 9.1).
- As marcas ficam em `backends/_video.py`, junto dos plugins (ADR-0004).

## Alternativas
- VMAF em vez de SSIM: mais perto do olho, mas muitas compilações do ffmpeg não o trazem.
- Falar direto com a biblioteca de cada fabricante: uma dependência por fabricante.

## Consequências
- Mede o chip com o ffmpeg instalado: um ffmpeg antigo ou sem um codificador muda o resultado.
- A leitura inclui trazer o quadro para a RAM.
- AMD: os argumentos estão lá (AMF no Windows, VA-API no Linux), mas não foram conferidos numa placa; a leitura pelo AMF não é medida.

## No código
- `hw_ai_probe/video.py`, `hw_ai_probe/inventory/backends/_video.py`, `render_node` em `hw_ai_probe/inventory/linux.py`,
  `given_folder` em `hw_ai_probe/benchmarks.py`
- `tests/unit/test_video.py`, `tests/integration/test_chip_benchmarks_real.py`

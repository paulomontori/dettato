# Revisão do código e melhorias

Revisão de todo o `src/dettato`, dos testes e do workflow, sobre o commit `097b0bd` (2.0.1).

**Como ler:** "reproduzido" = executei o código do projeto e vi o problema (com modelos simulados, sem os pesos reais).
"Por leitura" = concluído pelo código, sem execução. Nada aqui foi medido num Mac nem numa GPU.
Os itens abaixo estão **documentados, não corrigidos**; só a exportação (última seção) foi implementada.

## Prioridade alta

### 1. Memória em Macs (MPS) cresce com a duração da música
*Tamanho dos buffers reproduzido; efeito no Mac por leitura.* `pipeline.py` (`Dettato.pitched`), `transcriber/core.py`

- Os três buffers internos ocupam **9,7 MB por segundo de áudio**: 2,3 GB em 4 min e 3,5 GB em 6 min.
- O desvio para a RAM acima de 250 s só vale para CUDA. No MPS os buffers ficam sempre no dispositivo.
- Somando ao pico de 5,6 GB medido em clipes de 30 s ([issue #3 do original](https://github.com/kobimusic/dettato/issues/3)),
  a estimativa é de ~7,6 GB para 4 min e ~8,8 GB para 6 min. Um Mac de 8 GB tende a não comportar.
- **Só estender o desvio para o MPS não resolve.** Nos Macs a CPU e a GPU dividem a mesma memória: isso contorna o limite de
  alocação do MPS, mas o total usado continua igual.

Correção proposta, em ordem:
1. Usar `batch=1` no MPS. No mesmo teste de 30 s, teve a mesma velocidade e pico de 3,3 GB em vez de 5,6 GB.
2. Chamar `torch.mps.empty_cache()` onde hoje só existe `torch.cuda.empty_cache()`.
3. Não guardar o estado interno da música inteira: acumular só nas posições das notas. `gather_hidden_2pass`
   (`evidence/features.py`) já faz isso para o reparador, ao custo de uma segunda passada; falta o equivalente para o agrupador.
4. Medir o pico com músicas de 4 e 6 min num Mac de 8 GB antes de publicar.

Verificar também a atenção do modelo de bateria (`SongAttention` e `OrchestralExpert`), que cobre a música inteira. Se o MPS
materializar a matriz de atenção, o custo cresce com o quadrado da duração. É uma hipótese, não medi.

### 2. Gravações longas esgotam a RAM em qualquer dispositivo
*Por cálculo, com a taxa medida no item 1.* Uma hora de áudio pede ~35 GB só de buffers, sem aviso.
**Correção:** o passo 3 acima, ou processar em trechos. Até lá, estimar o consumo e avisar antes de começar.

### 3. Arquivos com o mesmo nome se sobrescrevem
*Reproduzido.* `cli.py` (`gather`). `a.mp3` e `a.wav` na mesma pasta geram o mesmo `a.mid`; o segundo apaga o primeiro e o
programa termina com sucesso. **Correção:** detectar a colisão antes de carregar os modelos e manter a extensão no nome.

### 4. Um erro de escrita interrompe o lote inteiro
*Reproduzido.* `cli.py` (`main`). A gravação fica fora do `try`: disco cheio ou arquivo aberto em outro programa derruba os
arquivos seguintes. **Correção:** incluir a gravação no `try` e contar como falha. Vale também para `.kar` e `.musicxml`.

## Prioridade média

### 5. Tímpanos tocam como tom-tons e pratos
*Programa 0 no MIDI reproduzido; efeito sonoro por leitura.* `pipeline.py` (`Transcription.to_midi`). O modelo orquestral escreve
os tímpanos nas teclas 41 a 53, convenção do kit "Orchestra" (programa 48 em GS/GM2). O arquivo sai sempre com o programa 0, o
kit padrão, onde essas teclas são tom-tons, chimbal e pratos. **Correção:** gravar o programa 48 quando `info["drums"]["model"]`
for `orchestral`. O MusicXML herda a mesma limitação.

### 6. Notas perdidas nas bordas das janelas de 8 s
*Reproduzido com um modelo simulado; a frequência real é desconhecida.* `evidence/repair.py` (`edits`). As janelas não se
sobrepõem, e uma nota cuja correção a leve para fora da janela é descartada. Uma nota em 8,002 s corrigida em -5 ms some; uma no
início do áudio também. **Correção:** limitar o início a zero e aceitar uma pequena margem nas bordas, com deduplicação.
Requer medir no benchmark, porque o descarte pode ter sido assumido na avaliação do modelo.

### 7. Mais de 15 instrumentos dividem canais MIDI
*Reproduzido com 18 faixas.* A 16ª faixa reutiliza o canal da 1ª, e as duas disputam o mesmo timbre.
**Correção:** avisar, ou usar múltiplas portas MIDI.

### 8. Pesos sem versão fixa
*Por leitura.* `hub.py`. `fetch` aceita `revision`, mas ninguém passa. Se os pesos mudarem no Hub, a mesma versão do pacote dá
outro resultado, ou deixa de carregar. **Correção:** fixar um commit por modelo.

### 9. Os testes não rodam em CI
*Por leitura.* Só existe `publish.yml`, que publica no PyPI sem rodar `pytest`. **Correção:** workflow em push e PR (Linux,
Windows e macOS; Python 3.10 a 3.13) e publicação dependente dele. Fixar por SHA as actions do job que publica.

### 10. Licença dos dados de treino
O README declara código e pesos em Apache-2.0, mas parte dos dados do agrupador e da bateria tem termos não comerciais, e a
[issue #8 do original](https://github.com/kobimusic/dettato/issues/8) segue sem resposta do autor. Esclarecer antes de uso comercial.

## Prioridade baixa

| # | Onde | Problema | Correção |
|---|---|---|---|
| 11 | `audio.py` | `.aac` é lido pelo ffmpeg, mas ignorado na busca em pastas (reproduzido) | Incluir em `EXTENSIONS` |
| 12 | `cli.py` | Reprocessa tudo a cada execução e não mostra progresso dentro da música | `--skip-existing` e callback de progresso |
| 13 | `drums/infer.py` | Os três modelos orquestrais rodam sempre, mesmo em música com bateria comum | Avaliar um roteador mais leve |
| 14 | `drums/infer.py`, `grouper/core.py` | Validação dos pesos por `assert`, que some com `python -O` | Trocar por exceções |
| 15 | `pipeline.py` | `info["drums"]` é um dict ou um texto, conforme o caso | Sempre dict, com campo `skipped` |
| 16 | `grouper/core.py` | A velocity vem da confiança do modelo, não da intensidade tocada | Documentar, e estimar pela energia do ataque |
| 17 | `grouper/decode.py` | `absorb_small` recebe `on` e `off` e não usa | Remover |
| 18 | `transcriber/model.py`, `grouper/model.py`, `grouper/front.py` | `PitchMix` e o cálculo do HCQT estão duplicados | Extrair para um módulo comum |
| 19 | testes | Sem os pesos, 10 testes são pulados e o fluxo completo não é exercitado | Teste com redes pequenas de pesos aleatórios |

## Sobre a "quantização" da issue #6

O MIDI não é alinhado a uma grade musical. O modelo trabalha em quadros de 20 ms com interpolação, e o reparador corrige inícios em
passos de 5 ms. Diferenças menores que isso podem se perder. É uma explicação plausível, não comprovada. Para testar: medir o erro
de início em pares de notas sintéticas com defasagem conhecida.

## Implementado: exportação `.kar` e MusicXML

```bash
dettato musica.mp3 -o saida/ -f mid,kar,musicxml
dettato musica.mp3 -f kar --lyrics letra.lrc
dettato valsa.mp3 -f musicxml --time-signature 3/4 --bpm 90
```

Código em `src/dettato/export/`, testes em `tests/test_export.py`. Sem `-f`, a saída continua sendo só `.mid` e `.json`.

**`.kar`:** o dettato não reconhece a letra cantada. Ela vem de um `.lrc` com tempos, passado em `--lyrics` ou com o mesmo nome ao
lado do áudio. Sem ele, o arquivo é válido, mas sai sem letra e com aviso.

**MusicXML:** batidas, compassos, tom e figuras são estimados das notas. É um rascunho para revisar num editor.

Limitações e próximos passos da exportação:
- Compasso não é detectado (padrão 4/4) e só aceita N/4 e N/2; falta 6/8 e outros compostos.
- O andamento pode sair pela metade ou pelo dobro; corrige-se com `--bpm`.
- Menor figura: semicolcheia ou tercina de colcheia. No máximo duas vozes por pauta; acima disso, a duração é encurtada, mas nenhuma
  altura é descartada.
- Instrumentos transpositores saem em som real. Sem mudança de tom no meio da música.
- Sem os tempos de cada palavra, a letra é distribuída pela linha por número de caracteres.
- Possível evolução: reconhecer a letra do áudio (ASR com tempos) e incluí-la também na partitura.
- Ainda não testado com uma transcrição real nem aberto em MuseScore, Finale ou player de karaokê. O MusicXML foi lido pelo `music21` e
  o `.kar` pelo `mido`.

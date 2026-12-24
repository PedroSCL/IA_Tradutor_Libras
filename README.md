# Tradutor de Libras

Reconhece 11 sinais de Libras pela webcam, em tempo real, e responde em texto e voz.

**[Testar no navegador](https://pedroscl.github.io/IA_Tradutor_Libras/)**, sem instalar nada. O vídeo é analisado no próprio aparelho e não é enviado.

A primeira versão marcava 99% de acurácia. Investigando os dados, descobri que boa parte desse número vinha de reconhecer a gravação, e não o sinal. Refiz a avaliação, os atributos e o modelo. Em sessões de gravação que o modelo nunca viu:

| | Versão 1 (LSTM) | Versão 2 |
|---|---|---|
| Acurácia em sessão nova | 80,3% | **98,0%** (IC 95%: 96,3 a 99,2) |
| TensorFlow necessário para usar | sim | não |

![Acurácia por forma de avaliar](reports/figures/protocolos.png)

## O problema dos 99%

Cada sinal foi gravado em blocos: dezenas de repetições seguidas, com a mesma cadeira, distância e câmera. Ao sortear as amostras entre treino e teste, repetições do mesmo bloco caem dos dois lados.

Para medir o efeito, treinei um modelo que recebe **só a posição do nariz e dos ombros**, sem nenhuma informação das mãos. Ele não teria como saber o sinal, mas acerta 80,3% na divisão aleatória. Em uma sessão nova, cai para 20,2%.

A versão 1 também usava o conjunto de teste para decidir quando parar o treino, o que infla o resultado.

## O que mudou

**Avaliação por sessão.** Um catálogo ([data/manifest.csv](data/manifest.csv)) registra origem, horário e sessão das 770 sequências. Treino e teste nunca dividem a mesma sessão, exceto nos dois casos descritos em [Limitações](#limitações).

**Atributos relativos ao corpo.** As coordenadas são centralizadas entre os ombros e divididas pela largura deles. Os dedos são medidos a partir do pulso. Sentar mais perto ou mais longe deixa de mudar os números.

**Aumento de dados.** O treino inclui cópias espelhadas, para as duas mãos, e deslocadas no tempo, porque ao vivo o sinal cai em qualquer ponto da janela.

**Quatro diferenças entre o treino e o uso real, corrigidas:**

| Na versão 1, o app | Correção |
|---|---|
| espelhava a imagem antes de analisar, e a coleta não | analisa a imagem original e espelha só a exibição |
| pedia vídeo em 16:9, e a webcam gravava em 4:3 | recorta sempre em 4:3 |
| contava 60 quadros, que duram menos em um computador mais rápido | usa uma janela de 4 segundos |
| só tinha visto sinais no meio da janela | treina também com sinais deslocados |

## Resultados

| Modelo | Aleatória | Sessão nova | Sinal deslocado 1,3 s | Estúdio, outras pessoas |
|---|---|---|---|---|
| Só a cena, sem mãos | 80,3% | 20,2% | 15,7% | 8,5% |
| LSTM da versão 1 | 99,4% | 80,3% | não medido | não medido |
| Extra Trees, coordenadas brutas | 98,3% | 76,0% | 46,7% | 22,5% |
| Extra Trees, normalizado | 99,0% | 93,8% | 66,7% | 85,9% |
| Logística, normalizado e espelhado | 98,2% | 92,7% | 51,5% | 16,9% |
| Random Forest, normalizado e espelhado | 99,0% | 96,9% | 75,0% | 52,1% |
| Extra Trees, normalizado e espelhado | 98,6% | 96,6% | 69,5% | 83,1% |
| **Extra Trees, com deslocamento (final)** | 99,0% | **98,0%** | **96,1%** | **85,9%** |

- **Sessão nova:** 699 sequências de webcam, em dois grupos que se alternam como teste.
- **Estúdio:** treino só com webcam e teste em 71 vídeos da MINDS-Libras. Cobre 4 dos 11 sinais.
- **LSTM:** mesma arquitetura da versão 1, com validação separada do teste.

Nas sessões novas, a média dos 11 sinais é de 97,6% de precisão, 97,9% de recall e 97,7% de F1.

O aplicativo só mostra e fala um sinal com pelo menos 40% de confiança, em três previsões iguais seguidas. A confiança é a parte das 300 árvores que votou naquele sinal, e não a chance de acerto. Com esse corte, 93,0% dos sinais são aceitos e 99,3% dos aceitos estão certos. O sinal com mais erros é abacaxi (90% de acerto).

![Matriz de confusão](reports/figures/matriz_confusao.png)

## Como funciona

```mermaid
flowchart LR
    A[Webcam] --> B[MediaPipe<br>75 pontos por quadro]
    B --> C[Janela de 4 s]
    C --> D[Atributos relativos<br>ao corpo]
    D --> E[Extra Trees]
    E --> F[Filtros: mãos visíveis,<br>confiança e 3 votos iguais]
    F --> G[Texto e voz]
```

## Como usar

Precisa de Python 3.10 a 3.12. O modelo treinado já vem no repositório.

```bash
git clone https://github.com/PedroSCL/IA_Tradutor_Libras.git
cd IA_Tradutor_Libras
python -m venv .venv
.venv\Scripts\activate          # Linux e Mac: source .venv/bin/activate
pip install -e ".[app]"
python -m libras.app
```

Faça um sinal, abaixe as mãos e espere a resposta. Teclas: `F` liga a tela cheia, `R` limpa, `ESPAÇO` repete a voz e `Q` sai.

Sinais: abacaxi, ajuda, amarelo, cachorro, casa, cinco, desculpa, obrigado, precisar, sapo e vacina.

## Como reproduzir os números

Baixe `X.npy` e `y.npy` do [Google Drive](https://drive.google.com/drive/folders/11kP-HvVccio20pZzreGlBPeQHD-F3HJp?usp=sharing) para `data/processed/`. O carregamento confere os arquivos com o catálogo e para se houver divergência.

```bash
python -m libras.evaluate   # reports/metrics.json e figuras
python -m libras.train      # models/sinais.joblib
python -m libras.export_web # modelo e exemplos da demo, em web/
```

A LSTM precisa de `pip install -e ".[lstm]"`. Os comandos estão em [lstm_baseline.py](src/libras/lstm_baseline.py). Para os testes: `pip install -e ".[dev]"` e `pytest`.

| Arquivo em `src/libras` | Papel |
|---|---|
| `collect.py` | grava sequências pela webcam ou a partir de vídeos |
| `dataset.py` | monta o catálogo e valida os dados |
| `features.py` | atributos e aumento de dados |
| `splits.py`, `evaluate.py` | divisão por sessão e avaliação |
| `recognizer.py`, `app.py`, `screen.py` | decisão em tempo real e interface |
| `export_web.py` | converte o modelo para a demo |

Os áudios da demo foram gerados com a voz em português do Windows.

A demo (pasta `web`) repete em JavaScript os atributos e a decisão do Python. Um teste confere se as duas versões dão a mesma resposta.

## Dados

São 770 sequências, 70 por sinal: 699 gravações próprias de webcam e 71 vídeos da [MINDS-Libras](https://doi.org/10.5281/zenodo.2667329). A base pública só contém 4 destes sinais (amarelo, cinco, sapo e vacina).

As sequências da versão 1 não guardavam a origem. Ela foi reconstruída pela duração (os coletores gravavam 60 ou 90 quadros fixos) e pelo horário dos arquivos. Oito minutos sem gravar o mesmo sinal contam como uma nova sessão. A coleta atual já salva essas informações.

## Limitações

- O vocabulário tem 11 sinais isolados. Não traduz frases, e Libras tem gramática própria, com expressões faciais que o modelo não usa.
- As gravações de webcam não registram quem sinalizou. O teste com outras pessoas cobre só 4 sinais.
- Amarelo e precisar foram gravados na webcam em uma única sessão, dividida ao meio no tempo. O resultado deles é otimista.
- Os atributos e o modelo foram escolhidos olhando os mesmos dois grupos de sessões. Uma coleta nova daria uma estimativa mais isenta.
- Não existe a classe "nenhum sinal". Um gesto desconhecido pode ser confundido com um dos 11.

O próximo passo é gravar com mais pessoas, de preferência com a participação da comunidade surda, em dias e lugares diferentes.

## Créditos

Projeto de Pedro Henrique, iniciado na disciplina de Inteligência Artificial da Universidade Católica de Brasília ([enunciado](docs/enunciado.pdf)).

Parte dos dados: Almeida, S. G. M.; Rezende, T. M.; Almeida, G. T. B.; Toffolo, A. C. R.; Guimarães, F. G. *MINDS-Libras Dataset*, 2019. Licença CC BY 4.0. Os vídeos foram convertidos em pontos do corpo.

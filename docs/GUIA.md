# Guia do projeto: o que mudou, onde está nas aulas e como o defender

## 1. Porque é que deu 100 %

Não foi um erro nem fuga de dados (os grupos do UCF101 estão separados e isso é verificado no código). O enunciado obriga a usar o `videomae-base-finetuned-kinetics`, que **já tinha sido treinado em classes quase iguais às nossas**:

| Classe UCF101 | Etiqueta que já existia no Kinetics-400 |
|---|---|
| PlayingGuitar, PlayingViolin, BrushingTeeth, PushUps | playing guitar, playing violin, brushing teeth, push up |
| Typing | using computer |
| WritingOnBoard | writing |
| ApplyEyeMakeup | applying cream, filling eyebrows |
| CuttingInKitchen | cutting pineapple, peeling apples… |
| ApplyLipstick | nenhuma exata (a mais próxima será applying cream) |
| JumpingJack | nenhuma |

No primeiro notebook, a verificação inicial (8 vídeos, 6 classes) já respondia "playing guitar", "using computer" ou "writing" **antes de treinarmos**. A camada nova só traduz esses conceitos para os nossos nomes. Consequência: com as três estratégias a 100 %, a pergunta do projeto (qual o efeito de k?) ficava sem resposta.

## 2. O que se fez

| | Antes | Agora |
|---|---|---|
| Técnicas das aulas | nenhuma | pipeline completo, de raiz (`classic.py`) |
| VideoMAE k=0,1,2 | treino e comparação | mantém-se (é obrigatório), com melhor critério de paragem e aumento de dados |
| O que a rede já sabia | não medido | `zeroshot.py` |
| Comparação entre k | todos a 100 % | também em vídeos degradados com operações das aulas (`robustness.py`) |
| Erros para analisar | nenhum | matriz de confusão e galeria de erros do pipeline clássico |

O VideoMAE **não** foi trocado pelo pipeline clássico: o enunciado (secções 3 a 6) exige-o e avalia-o. O slide M7 s.2 mostra três tipos de sistema; o projeto agora tem o (b), características manuais + aprendizagem, e o (c), características aprendidas, nos mesmos vídeos.

**Isto não é piorar o modelo de propósito.** O resultado em vídeos limpos é sempre apresentado primeiro. A degradação é uma avaliação extra, com níveis fixados antes de ver resultados.

## 3. Mapa slide → código

| Passo | Slides | Código |
|---|---|---|
| Cinzento, Y = 0,299R + 0,587G + 0,114B | M4 s.11 | `segmentation.to_gray` |
| Filtro Gaussiano 5x5 | M2 s.54-56 | `segmentation.to_gray` |
| Modelo de fundo e subtração | M5 s.69-75 | `segmentation.difference_images` |
| Limiar de Otsu escrito à mão | M5 s.50 e `segmentation_threshold.py` | `segmentation.otsu_threshold` |
| Abertura, fecho | M3 s.27-35 | `segmentation.clean_mask` |
| Preenchimento de buracos | M3 s.54-56 | `segmentation.fill_holes` |
| Componentes conexas | M3 s.57 | `segmentation.clean_mask` |
| HOG | M6 s.51-53 | `descriptors.hog` |
| LBP | M6 s.50 | `descriptors.lbp_image` |
| HSV, saturação como máscara | M4 s.32-33, 82 | `descriptors.hsv_histogram` |
| Canny com dois limiares, T2 = 2·T1 | M5 s.24-33 e PDF do Canny | `descriptors.edge_map` |
| Área, perímetro, compacidade | M6 s.23-24 | `descriptors.shape_descriptors` |
| Número de Euler, E = C − H | M6 s.25-26 | `descriptors.shape_descriptors` |
| Momentos de Hu | M6 s.29-35 | `descriptors.shape_descriptors` |
| Orientação por PCA | M6 s.38-39 | `descriptors.shape_descriptors` |
| DFT 1D e teorema da amostragem | MA s.7-12 | `descriptors.temporal_spectrum` |
| SVM, Random Forest, ANN, k-NN | M6 s.42, M7 s.3-12 | `classic.classifiers` |
| Aumento de dados: crop, flip, cor | M7 s.15 | `data.build_transform` |
| Fine-tuning | M7 s.16-17 | `model.apply_strategy` |
| Ruído, gama, contraste, desfoque | M2 s.9-13, 22-24, 54-57 | `degrade.py` |
| Mediana, equalização de V, Laplaciano | M2 s.57, 60-62; M4 s.75 | `degrade.py` |

Não usados, por não servirem este problema: calibração de câmara e stereo (MB, MC; há uma só câmara, desconhecida), Hough, watershed e deteção com caixas (o UCF101-10 só tem uma etiqueta por vídeo, sem caixas).

## 4. O que falta correr: avaliação final no teste

Só no PC que tem as pastas `runs/` e `runs_seed1/` (os pesos não estão no GitHub):

```bash
python evaluate_test.py --runs runs runs_seed1 --rehearsal   # ensaio, só com validação
python evaluate_test.py --runs runs runs_seed1               # a sério -> results/test/
```

1. **Correr o ensaio primeiro.** Faz tudo igual, mas com a validação. Os números têm de coincidir com os que já temos.
2. **Fazer commit do código antes da avaliação a sério**, para o histórico mostrar que o protocolo foi fixado antes.
3. **Correr a sério uma vez** e não mudar mais nada. O script recusa uma segunda avaliação com outros pesos.
4. **Fazer commit de `results/`** (inclui `results/test/`) e de `results_seed1/`.

### 4.1 Correr num PC Linux (NVIDIA, Intel Arc ou só CPU)

O mesmo código corre no Colab e em PCs Linux com uma NVIDIA (testada: GTX 1650 Super) ou uma Intel Arc (testada: B580). Escolhe-se **um** backend do PyTorch na instalação; todos usam o torch 2.16.0, por isso as máquinas só diferem no hardware.

```bash
mise trust && mise install     # Python 3.12 + uv
mise run setup <backend>       # cuda | xpu | cpu   (= uv sync --locked --extra <backend>)
mise run check                 # python check_env.py: tem de acabar em "OK  <backend> | <GPU> | <precisão>"
mise run data                  # python scripts/get_ucf101.py data (≈6,5 GB, retoma se cair)
python scripts/run_all.py      # tudo; teste rápido: --runs runs_smoke --out results_smoke debug_per_class=4 epochs=2
```

| Máquina | Backend | O que é preciso (Arch Linux) | Precisão |
|---|---|---|---|
| Colab | já instalado | nada; o notebook corre `check_env.py` | fp16 na T4, bf16 na L4/A100 |
| NVIDIA GTX 1650 Super | `cuda` | `nvidia-open` (driver ≥ 580) | fp16 + GradScaler (Turing não tem bf16) |
| Intel Arc B580 | `xpu` | `intel-compute-runtime` e `level-zero-loader`, driver `xe` | bf16 |
| Só CPU (ex.: portátil com UHD 620) | `cpu` | nada; serve para testes e para o pipeline das aulas | fp32 |

- `device: auto` (em `configs/base.yaml`) escolhe CUDA, depois XPU, depois CPU. Para forçar: `--set device=xpu`. Se a GPU pedida não estiver disponível, o programa pára com uma mensagem; nunca passa para o CPU sem avisar.
- Cada máquina escreve em `runs/<nome da GPU>/` (por exemplo `runs/intel-arc-b580/`), e cada `metrics.json` guarda o backend, a GPU, a precisão e o driver.
- **Comparar k=0, 1, 2 só na mesma GPU.** A GTX 1650 Super treina em fp16 e a B580 em bf16: misturá-las confundiria o efeito de k com o do hardware. O `report.py` recusa runs de GPUs ou precisões diferentes (`--allow-mixed` gera as tabelas na mesma, com aviso).
- `num_workers` (2, por causa do Colab) pode subir num PC para descodificar mais depressa, mas muda a sequência aleatória do aumento de dados: usar o mesmo valor nas três estratégias.

## 5. O que os resultados dizem

Validação, 199 vídeos, seed 42 / seed 1, em %:

| Modelo | Vídeos limpos | Média nos degradados |
|---|---|---|
| Pipeline das aulas | 66,3 / 69,3 | 33,3 / 34,1 |
| VideoMAE sem treino | 91,5 | não medido |
| k=0 | 99,5 / 99,5 | 93,2 / 93,5 |
| k=1 | 100 / 99,5 | 94,0 / 93,7 |
| k=2 | 100 / 100 | 94,4 / 93,7 |

- **Podemos afirmar:** o modelo já vinha a acertar 91,5 % antes do treino; k=2 custa cerca de 45 % mais tempo por passo e o dobro da memória de k=0; não encontrámos ganho claro de accuracy.
- **Não podemos afirmar:** que k=2 é mais robusto. A vantagem na seed 42 com muito sal e pimenta (70,4 contra 63,8) inverteu-se na seed 1 (58,3 contra 61,3).
- **91,5 % nas duas execuções não é confirmação:** o teste sem treino não usa números aleatórios, por isso dá sempre o mesmo.

Ficheiros de `results/test/`, depois da avaliação final:

- **`comparison.md`**: a tabela pedida no enunciado e as diferenças entre k, com a coluna "Supported?".
- **`train_val_test.md`**: treino, validação e teste lado a lado, para discutir overfitting.
- **`videomae_errors.md`**: vídeos em que o VideoMAE falha. Se falham em todas as execuções, a causa está no vídeo; se falham só numa, é mais provável ser acaso do treino.
- **`per_class.md`**, `confusion_*.png`, `errors_*.png`: métricas por classe, matrizes e exemplos.

## 6. Perguntas prováveis na defesa

**Porquê mediana e não a média dos primeiros K frames?** No UCF101 a pessoa aparece desde o primeiro frame, por isso a média deixa um "fantasma". A mediana ignora o que ocupa o píxel menos de metade do tempo. Os três métodos estão implementados e comparados.

**Porquê max(15, Otsu)?** O Otsu divide sempre o histograma em dois, mesmo que nada se mexa. O mínimo de 15, valor do slide M5 s.75, evita segmentar ruído.

**O vosso Otsu dá o mesmo que o do professor?** Dá sempre uma unidade abaixo nos testes que fizemos, e igual ao do OpenCV. É convenção: o nosso valor é o último nível da classe escura; no exemplo da aula, é o primeiro da classe clara.

**Como é o bit do LBP?** Como no slide: 1 quando o centro é maior do que o vizinho (o exemplo dá 0x2E = 46). Muitas bibliotecas usam o contrário. Para um histograma, a informação é praticamente a mesma.

**Porquê validação cruzada por grupos?** Clips do mesmo grupo têm a mesma pessoa e cenário. Um k-fold aleatório punha-os em treino e validação ao mesmo tempo, ou seja, fuga de dados.

**Porquê ajustar o peso das famílias?** O HOG tem 1764 valores e a forma 36. Sem ajuste, o HOG dominava qualquer distância.

**Que frequências se conseguem medir?** Com 1 frame em cada 4 a 25 fps, a amostragem é de 6,25 Hz, logo até cerca de 3,1 Hz (MA s.12). Acima disso há aliasing.

**Porque não equalizar R, G e B em separado?** Altera as cores (M4 s.75). Equaliza-se só o V.

**Porque mudaram o critério de paragem?** Com a accuracy a 100 % desde a primeira época, só o acaso na loss decidia quantas épocas corriam (7, 13 e 17). Agora usa-se a loss de validação e ignoram-se descidas inferiores a 0,01.

**Porquê um intervalo de confiança por grupos?** Os 371 vídeos de teste vêm de 70 grupos (7 por classe), e os clips de um grupo têm a mesma pessoa e cenário. Contá-los como 371 observações independentes daria um intervalo demasiado estreito.

**Como garantem que não usaram o teste para escolher?** O protocolo e a regra para aceitar uma diferença estão no README antes da avaliação, e o `protocol.json` guarda a data, o commit e o hash dos pesos.

**Se todos os k dão quase o mesmo, o que concluíram?** Que nestas 10 classes k=0 chega: a representação do Kinetics já as separa, e descongelar blocos só aumentou o custo de forma clara. Não prova que k seja irrelevante noutros dados.

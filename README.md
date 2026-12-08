# Monitor Postural

Sistema de monitoramento postural por visão computacional. Usa a webcam e o MediaPipe Pose Landmarker para acompanhar orelhas e ombros, compara com uma postura de referência calibrada pelo usuário e emite alertas visuais e sonoros quando o desvio persiste.

Disciplina: Visão Computacional e Realidade Misturada — PUC Minas Poços de Caldas.

## Como rodar

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python monitor_postural.py
```

Na primeira execução o modelo `pose_landmarker_lite.task` é baixado automaticamente.

## Uso

1. Posicione a câmera de frente, com cabeça e ombros visíveis.
2. Sente-se na postura correta e aperte `c` para calibrar (3 s).
3. O sistema passa a monitorar e alerta quando o desvio dura mais que o tempo configurado.

| Tecla | Ação |
|---|---|
| `c` | calibrar |
| `+` / `-` | aumentar / diminuir o tempo até o alerta |
| `m` | ligar / desligar o som |
| `q` | sair |

## Registro da sessão

Cada execução gera um arquivo em `sessoes/sessao_AAAA-MM-DD_HH-MM-SS.txt` com o horário de início, cada mudança de estado (postura OK, má postura, alerta, correção, usuário ausente) com os desvios medidos naquele momento, e um resumo no fim: duração, tempo em cada estado e número de alertas.

## Métricas

| Métrica | Descrição | Tolerância |
|---|---|---|
| Inclinação dos ombros | ângulo da linha entre os ombros | ±5° |
| Inclinação da cabeça | ângulo da linha entre as orelhas | ±8° |
| Altura da cabeça | distância vertical orelhas–ombros ÷ largura dos ombros | queda de até 15% |

O sistema é indicativo e não substitui avaliação profissional. Nenhuma imagem é armazenada.

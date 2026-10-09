# Guia de Interrupcao e Deteccao de Turno

Este guia descreve a superficie atual do runtime Pipecat para detectar fala do
usuario, encerrar turnos e lidar com silencio. Notas antigas sobre mutar o
usuario durante chamadas de ferramenta ou trocar implementacoes de VAD nao
representam o comportamento atual.

## Configuracao atual

Configure estes valores no `.env` ou no perfil de demo selecionado:

```bash
VAD_SILERO_THRESHOLD=0.5
VAD_SILERO_MIN_SILENCE_MS=300
VAD_SILERO_MIN_VOLUME=0.005
USER_IDLE_TIMEOUT_SECONDS=15.0
USER_IDLE_WARNING_SECONDS=8.0
USER_IDLE_MAX_WARNINGS=2
TWILIO_MEDIA_SAMPLE_RATE_HZ=8000
RECORDING_SAMPLE_RATE=16000
```

`TWILIO_MEDIA_SAMPLE_RATE_HZ` declara o formato de 8000 Hz exigido pelo caminho
Twilio; outro valor e rejeitado para evitar divergencia com o VAD e o transporte.
`RECORDING_SAMPLE_RATE` e independente e
continua em 16000 Hz para a gravacao WAV local.

As variaveis antigas abaixo podem existir em ambientes antigos, mas nao devem
ser usadas como controles de estabilidade ou interrupcao:

```bash
# MUTE_DURING_FUNCTION_CALL=false
# MUTE_FUNCTION_CALL_DURATION=3.0
# MUTE_UNTIL_FIRST_BOT_SPEECH=false
```

## Como ajustar

- Diminua `VAD_SILERO_THRESHOLD` se fala real estiver passando despercebida.
- Aumente `VAD_SILERO_THRESHOLD` se ruido estiver iniciando turnos falsos.
- Diminua `VAD_SILERO_MIN_SILENCE_MS` se o agente demorar para responder apos o
  usuario terminar de falar.
- Aumente `VAD_SILERO_MIN_SILENCE_MS` se o agente cortar pausas naturais.
- Ajuste `VAD_SILERO_MIN_VOLUME` quando o volume minimo estiver aceitando ruido
  baixo demais ou descartando fala baixa demais.

## Verificacao

```bash
PYTHONPATH=src .venv/bin/python - <<'PY'
from pathlib import Path
from scripts.manual_call_config import load_project_env

load_project_env(Path.cwd())
from voice_agent.config import SETTINGS

print('Silero threshold:', SETTINGS.vad_threshold)
print('Silence ms:', SETTINGS.vad_min_silence_ms)
print('Min volume:', SETTINGS.vad_min_volume)
print('Twilio media sample rate:', SETTINGS.twilio_sample_rate)
print('Recording sample rate:', SETTINGS.recording_sample_rate)
print('Idle warning seconds:', SETTINGS.user_idle_warning_seconds)
print('Idle max warnings:', SETTINGS.user_idle_max_warnings)
PY
```

Para comportamento real, inicie o agente e faca uma chamada de teste pelo
caminho Twilio configurado. Correlacione logs, transcricao, eventos de VAD e a
gravacao local para confirmar que o agente para de falar quando detecta fala do
usuario e que o proximo turno nao fica duplicado.

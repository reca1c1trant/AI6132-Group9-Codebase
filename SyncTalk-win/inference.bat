@echo off
cd SyncTalk
SET PATH=..\venv\ffmpeg;%PATH%
rem   ..\venv\python.exe main.py data/May --workspace model/trial_may -O --test --asr_model ave

rem ..\venv\python.exe main.py data/May --workspace model/trial_may -O --test --asr_model ave --portrait

..\venv\python.exe main.py data/May --workspace model/trial_may -O --test --test_train --asr_model ave --portrait --aud ./demo/obama11.wav
pause
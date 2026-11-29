"""語音輸入：端點偵測（講完停多久送出）、辨識結果清理、「停」的判斷；加 --e2e 再用 macOS say 合成的中文
實際跑一次 Whisper（需要模型已下載）。

執行：uv run python -m robot.test.test_voice [--e2e]
"""
import os
import sys
import tempfile

import numpy as np

from robot.agent import is_stop
from robot.voice import FRAME, FRAME_MS, Endpointer, clean

SPEECH = np.full(FRAME, 3000, dtype=np.int16)
QUIET = np.zeros(FRAME, dtype=np.int16)


def run(pattern, **kw):
    """pattern：[(講話?, 秒數), ...] → 每句送出時是第幾秒、那句多長"""
    ep, out, t = Endpointer(**kw), [], 0.0
    for speaking, secs in pattern:
        for _ in range(round(secs * 1000 / FRAME_MS)):
            t += FRAME_MS / 1000
            u = ep.feed(SPEECH if speaking else QUIET, speaking)
            if u is not None:
                out.append((round(t, 2), round(u.speech_s, 2)))
    return out


# 講 1 秒、停 1 秒 → 停了 0.8 s 時送出
r = run([(False, 0.5), (True, 1.0), (False, 1.0)])
assert len(r) == 1 and abs(r[0][0] - 2.3) < 0.05 and abs(r[0][1] - 1.0) < 0.05, r
# 句子中間停 0.5 s 不算講完（同一句）
r = run([(True, 0.6), (False, 0.5), (True, 0.6), (False, 1.0)])
assert len(r) == 1 and r[0][1] == 1.2, r
# 兩句中間停 1.2 s → 兩句
assert len(run([(True, 0.6), (False, 1.2), (True, 0.6), (False, 1.0)])) == 2
# 太短的聲音（咳嗽）不送
assert run([(True, 0.15), (False, 1.0)]) == []
# 一直講也會在 max_utterance_s 切
assert len(run([(True, 5.0)], max_utterance_s=2.0)) == 2
# 送出的聲音含講話前 0.3 s（第一個字不被切）
ep = Endpointer()
for _ in range(20):
    ep.feed(QUIET, False)
ep.feed(SPEECH, True)
for _ in range(40):
    u = ep.feed(SPEECH, True)
for _ in range(30):
    u = ep.feed(QUIET, False) or u
assert u is not None and abs(len(u.audio) / 16000 - (0.3 + 1.23 + 0.81)) < 0.05, len(u.audio) / 16000
print("  ✅ 端點偵測：停 0.8 s 才送出；句中短停頓不切；雜音不送；太長會切；保留開頭")

assert clean("跟著一號。") == "跟著1號"
assert clean("跟着两号") == "跟着2号"
assert clean("去前側走道，再回home。") == "去前側走道，再回home"
for bad in ["謝謝觀看", "字幕由Amara.org社群提供", "。", "", "以下是繁體中文的機器人指令。",
            "去前側走道，去前側走道，去前側走道，去前側走道"]:
    assert clean(bad) == "", bad
print("  ✅ 辨識結果清理：一號→1號、去掉結尾標點、濾掉 Whisper 幻覺和重複")

for s in ["停", "停。", "停！停！", "停下來", "停下来", "Stop.", "别跟了"]:
    assert is_stop(s), s
for s in ["停在門口", "去前側走道", ""]:
    assert not is_stop(s), s
print("  ✅ 「停」的判斷：語音常帶的標點、重複、簡體都算")

if "--e2e" in sys.argv:
    import subprocess
    import wave

    from robot.voice import RATE, load_audio, transcribe_file
    with tempfile.TemporaryDirectory() as d:
        parts = [np.zeros(RATE // 2, dtype=np.int16)]
        for i, text in enumerate(["跟著一號", "停"]):
            f = os.path.join(d, f"{i}.aiff")
            subprocess.run(["say", "-v", "Meijia", "-o", f, text], check=True)
            parts += [load_audio(f), np.zeros(int(RATE * 1.5), dtype=np.int16)]
        wav = os.path.join(d, "seq.wav")
        with wave.open(wav, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
            w.writeframes(np.concatenate(parts).tobytes())
        got = transcribe_file(wav)
    assert got == ["跟著1號", "停"], got
    print(f"  ✅ 實際辨識（macOS say 合成語音）：{got}")
print("全部通過")

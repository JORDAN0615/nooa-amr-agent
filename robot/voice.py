"""語音輸入：對 Mac 的麥克風講話，停頓一段時間就自動把辨識出的文字當成一句指令送給 agent。

    uv run python -m robot.agent --voice            # 互動模式＋語音（鍵盤照樣可以打字）
    uv run python -m robot.voice                    # 只測語音辨識：講一句印一句，不連車
    uv run python -m robot.voice --file x.wav       # 用錄好的檔案測（16 kHz 以外會自動重取樣）

做法跟市面上的語音 agent 一樣（OpenAI Realtime 的 server_vad、LiveKit、Pipecat / NVIDIA NeMo Voice Agent）：
  1. VAD（語音活動偵測）每 30 ms 判斷一次「有沒有人在講話」（webrtcvad）
  2. 端點偵測（Endpointer）：講話開始後，連續安靜 silence_s 秒 → 這句講完了
     （OpenAI 預設 500 ms；我們的指令常有「去…，再…」的停頓，預設 0.8 s）
  3. 把這段聲音交給 Whisper 轉文字（mlx-whisper，在 Mac 的 GPU 上跑，聲音不會送到外部服務）
  4. 濾掉 Whisper 在雜音上常見的幻覺（「謝謝觀看」「字幕…」）和太短的結果，剩下的就送出

設定在 perceptor.yaml 的 voice: 段（沒有就用下面的 DEFAULTS）。
"""
from __future__ import annotations

import asyncio
import queue
import re
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

RATE = 16000
FRAME_MS = 30
FRAME = RATE * FRAME_MS // 1000          # 480 samples

DEFAULTS = {
    "model": "mlx-community/whisper-large-v3-turbo",   # 第一次用會從 Hugging Face 下載（約 1.6 GB）
    "language": "zh",
    "silence_s": 0.8,          # 講完後安靜多久就送出
    "min_speech_s": 0.3,       # 講話少於這個長度視為雜音（咳嗽、碰到桌子）
    "max_utterance_s": 20.0,   # 一句最長多久（一直有聲音也會切）
    "pre_roll_s": 0.3,         # 保留講話前一小段，避免第一個字被切掉
    "vad_mode": 2,             # webrtcvad 0~3，越大越嚴格（越不容易把雜音當講話）
    "min_rms": 300,            # 音量門檻（int16）；太小聲的「講話」不算
    "no_speech_prob": 0.6,     # Whisper 判斷「這段沒有人講話」的機率高於這個就丟掉
    # 給 Whisper 的提示：讓輸出用繁體。不要放指令範例：實測 Whisper 會把範例句子「接」在辨識結果後面，
    # 甚至一直重複（「跟著1號，去前側走道，去前側走道…」）
    "prompt": "以下是繁體中文的機器人指令。",
}

# Whisper 在沒人講話或雜音上常見的幻覺（從 YouTube 字幕學來的）
_HALLUCINATIONS = re.compile(r"謝謝(大家|您|你)?(的)?(收看|觀看|观看|收听|收聽)|字幕|订阅|訂閱|點贊|点赞|"
                             r"請不吝|请不吝|Amara|小編|小编|優優獨播|优优独播")


@dataclass
class Utterance:
    audio: np.ndarray       # float32, 16 kHz, -1~1
    speech_s: float         # 其中被判為講話的長度
    seconds: float


class Endpointer:
    """端點偵測（純邏輯，方便測試）：一幀一幀餵「這幀有沒有講話」，一句講完就回傳那句的聲音。"""

    def __init__(self, silence_s=0.8, min_speech_s=0.3, max_utterance_s=20.0, pre_roll_s=0.3):
        self.silence_frames = round(silence_s * 1000 / FRAME_MS)
        self.min_speech = round(min_speech_s * 1000 / FRAME_MS)
        self.max_frames = round(max_utterance_s * 1000 / FRAME_MS)
        self.pre = deque(maxlen=max(1, round(pre_roll_s * 1000 / FRAME_MS)))
        self.reset()

    def reset(self):
        self.frames: list[np.ndarray] = []
        self.speech = 0
        self.quiet = 0
        self.active = False

    def feed(self, frame: np.ndarray, is_speech: bool) -> Utterance | None:
        if not self.active:
            self.pre.append(frame)
            if is_speech:                       # 開始講話：把前面那一小段也算進來
                self.active, self.frames, self.speech, self.quiet = True, list(self.pre), 1, 0
                self.pre.clear()
            return None
        self.frames.append(frame)
        if is_speech:
            self.speech += 1
            self.quiet = 0
        else:
            self.quiet += 1
        if self.quiet >= self.silence_frames or len(self.frames) >= self.max_frames:
            frames, speech = self.frames, self.speech
            self.reset()
            if speech < self.min_speech:
                return None                     # 太短：雜音
            audio = np.concatenate(frames).astype(np.float32) / 32768.0
            return Utterance(audio, speech * FRAME_MS / 1000, len(frames) * FRAME_MS / 1000)
        return None


class Transcriber:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def warm_up(self):
        """先載入模型（第一次會下載），避免第一句話等很久。"""
        self(np.zeros(RATE, dtype=np.float32))

    def __call__(self, audio: np.ndarray) -> str:
        import mlx_whisper
        c = self.cfg
        r = mlx_whisper.transcribe(audio, path_or_hf_repo=c["model"], language=c["language"],
                                   initial_prompt=c["prompt"], condition_on_previous_text=False,
                                   temperature=0.0, verbose=None)
        parts = [s["text"].strip() for s in r.get("segments", [])
                 if s.get("no_speech_prob", 0) < c["no_speech_prob"]]
        return clean("".join(parts))


_NUM = {"一": 1, "二": 2, "兩": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _repeats(t: str) -> bool:
    """同一段話重複 3 次以上（Whisper 卡住的典型樣子）。"""
    return re.search(r"(.{2,}?)\1{2,}", re.sub(r"[，,、。\s]", "", t)) is not None


def clean(text: str) -> str:
    """去掉幻覺和多餘標點；結果是空字串就代表「不要送」。「一號」→「1號」（跟畫面上的編號一致）。"""
    t = text.strip()
    if not t or _HALLUCINATIONS.search(t) or _repeats(t):
        return ""
    if DEFAULTS["prompt"].rstrip("。") in t:                # 把提示詞原樣吐回來
        return ""
    t = re.sub(r"([一二兩两三四五六七八九十])\s*(號|号)", lambda m: f"{_NUM[m[1]]}{m[2]}", t)
    t = re.sub(r"[，,、。.!！\s]+$", "", t)
    return t if re.search(r"[\w一-鿿]", t) else ""


class VoiceInput:
    """麥克風 → VAD → 端點偵測 → Whisper，在背景執行緒跑；每辨識出一句就呼叫 on_text(文字)。"""

    def __init__(self, cfg: dict | None = None, on_text=print, log=print):
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.on_text, self.log = on_text, log
        self.frames: queue.Queue = queue.Queue()
        self.stop_evt = threading.Event()
        self.transcribe = Transcriber(self.cfg)
        self.thread: threading.Thread | None = None
        self.stream = None

    def start(self):
        import sounddevice as sd
        import webrtcvad
        self.vad = webrtcvad.Vad(self.cfg["vad_mode"])
        self.log(f"[voice] 載入語音辨識模型 {self.cfg['model']}（第一次會下載）…")
        self.transcribe.warm_up()
        self.stream = sd.InputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=FRAME,
                                     callback=lambda d, n, t, s: self.frames.put(d[:, 0].copy()))
        self.stream.start()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.log(f"[voice] 🎤 開始聽（{sd.query_devices(kind='input')['name']}）；"
                 f"講完停 {self.cfg['silence_s']} 秒就會送出")

    def stop(self):
        self.stop_evt.set()
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()

    def is_speech(self, frame: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
        return rms >= self.cfg["min_rms"] and self.vad.is_speech(frame.tobytes(), RATE)

    def _run(self):
        c = self.cfg
        ep = Endpointer(c["silence_s"], c["min_speech_s"], c["max_utterance_s"], c["pre_roll_s"])
        while not self.stop_evt.is_set():
            try:
                frame = self.frames.get(timeout=0.2)
            except queue.Empty:
                continue
            if len(frame) != FRAME:
                continue
            u = ep.feed(frame, self.is_speech(frame))
            if u is None:
                continue
            t0 = time.monotonic()
            try:
                text = self.transcribe(u.audio)
            except Exception as e:                   # 辨識失敗不要讓整個 agent 掛掉
                self.log(f"[voice] 辨識失敗：{e}")
                continue
            if text:
                self.log(f"[voice] 🎤 「{text}」（講 {u.speech_s:.1f} s，辨識 {time.monotonic() - t0:.1f} s）")
                self.on_text(text)


def attach(loop: asyncio.AbstractEventLoop, q: asyncio.Queue, cfg: dict | None = None, log=print) -> VoiceInput:
    """給 agent 用：辨識出的每一句放進互動模式讀指令的同一個 queue（跟鍵盤打字一樣處理）。"""
    v = VoiceInput(cfg, on_text=lambda t: loop.call_soon_threadsafe(q.put_nowait, t), log=log)
    v.start()
    return v


def transcribe_file(path: str, cfg: dict | None = None) -> list[str]:
    """把檔案當成麥克風：一樣切句、一樣辨識（測試用）。"""
    import webrtcvad
    c = {**DEFAULTS, **(cfg or {})}
    audio = load_audio(path)
    v = VoiceInput(c)
    v.vad = webrtcvad.Vad(c["vad_mode"])
    ep = Endpointer(c["silence_s"], c["min_speech_s"], c["max_utterance_s"], c["pre_roll_s"])
    pad = np.zeros(int(RATE * (c["silence_s"] + 0.5)), dtype=np.int16)    # 檔案結尾補安靜，最後一句才會結束
    audio = np.concatenate([audio, pad])
    out = []
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        f = audio[i:i + FRAME]
        u = ep.feed(f, v.is_speech(f))
        if u is not None and (t := v.transcribe(u.audio)):
            out.append(t)
    return out


def load_audio(path: str) -> np.ndarray:
    """讀成 16 kHz、單聲道、int16（用 macOS 內建的 afconvert，不另外裝 ffmpeg）。"""
    import os
    import subprocess
    import tempfile
    import wave
    with tempfile.TemporaryDirectory() as d:
        wav = os.path.join(d, "a.wav")
        subprocess.run(["afconvert", "-f", "WAVE", "-d", f"LEI16@{RATE}", "-c", "1", path, wav],
                       check=True, capture_output=True)
        with wave.open(wav) as w:
            return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).copy()


def _cfg() -> dict:
    try:
        import yaml
        with open("robot/perceptor.yaml") as f:
            return yaml.safe_load(f).get("voice") or {}
    except OSError:
        return {}


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--file"]:
        for t in transcribe_file(args[1], _cfg()):
            print(t)
        sys.exit(0)
    v = VoiceInput(_cfg())
    v.start()
    print("講話試試看（Ctrl-C 結束）")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        v.stop()

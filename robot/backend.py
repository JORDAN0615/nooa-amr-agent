"""共用的錯誤型別。機器人做不到某件事（定位壞、路被擋、偵測不到…）時丟 RobotError，
訊息會原樣給 agent 看，所以要寫清楚原因和下一步。
"""


class RobotError(RuntimeError):
    """Raised when a command is refused or fails. The message says why and how to fix it."""

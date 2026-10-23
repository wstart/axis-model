"""模型管理的行为测试：下载、识别、加载与切换模型，以及 splash 子进程的生命周期。

splash 的模型检查、准备与子进程用假的顶替（fake_engine），GGUF 文件头用标准库现写。
"""

from __future__ import annotations

import base64
import json
import os
import socket
import struct
import subprocess
import threading
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

import backend
import hfgrab
import hub
import server
import splash_backend
from conftest import request
from splash_backend import SplashError


# ---------- 其他 ----------

def test_config_has_no_repetition_settings():
    """splash 不支持重复惩罚，面板上的这两项设了也不生效，删掉。"""
    assert not any(k.startswith("repetition") for k in backend.Config().as_dict())

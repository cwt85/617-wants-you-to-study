"""人臉自動歸人（第二階段，尚未實作）。

規劃（規格 2.3）：
- 拍到臉時抽特徵向量，與資料庫裡已知的代號比對；夠像就歸到同一代號（如 P07），
  否則建新代號。看得越多越穩定。
- 代號寫進 Person.name 與事件的 person_name 欄位，網頁可改名或刪除。
- 鏡頭俯拍多半只拍到頭頂，準確度要等實際影像上線後再評估。

目前提供一個什麼都不做的介面，讓主程式先串好呼叫點，之後換成真的實作即可。
"""

from __future__ import annotations

import numpy as np

from ..types import Person


class FaceIdentifier:
    enabled = False

    def identify(self, image: np.ndarray, people: list[Person]) -> None:
        """幫畫面中的人填上 Person.name；第一版不做任何事。"""
        return None
